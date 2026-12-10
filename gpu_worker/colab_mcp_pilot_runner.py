"""Pure-HTTPS Google Colab MCP Launcher for Swarm Hunt Real GPU Pilots (PEBP1 + GRM8 + GRM4 + SLC6A4 Gate-0).

Safety guarantees:
  - Enforces Colab Pro+ compute balance > 500.0 CU before provisioning and checks after completion.
  - Provisions ONLY our own dedicated GPU runtime (probing A100 -> L4 -> T4) and NEVER touches
    any pre-existing runtimes belonging to other projects.
  - Uses 100% pure HTTPS Colab MCP (`https://colaboratory.googleapis.com/mcp`) + Jupyter Contents API.
  - Guarantees `delete_runtime(ONLY_OUR_RUNTIME_NAME)` in `finally:`.
"""

from __future__ import annotations

import base64
import json
import re
import subprocess
import sys
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests
from colab_cli.auth import get_credentials
from colab_cli.common import state

MCP_ENDPOINT = "https://colaboratory.googleapis.com/mcp"
QUOTA_PROJECT = "gen-lang-client-0356825843"
COLAB_EXE = r"C:\Users\steph\.colab-cli-venv\Scripts\colab.exe"
CU_FLOOR = 500.0

REPO_ROOT = Path(__file__).resolve().parents[1]
ARENA_DIR = REPO_ROOT / "arenas" / "ptsd_2024"
OUT_DIR = ARENA_DIR / "pilot_results"


class ColabMCP:
    def __init__(self) -> None:
        self._sess = get_credentials(state.client_oauth_config, provider=state.auth_provider)
        self._id = 0

    def _refresh(self) -> None:
        from google.auth.transport.requests import Request

        creds = getattr(self._sess, "credentials", None)
        if creds is not None and (not creds.valid or creds.expired):
            creds.refresh(Request())

    def call(self, name: str, arguments: dict[str, Any] | None = None, *, timeout: int = 180, retries: int = 3) -> dict[str, Any]:
        for attempt in range(retries):
            self._refresh()
            self._id += 1
            resp = self._sess.post(
                MCP_ENDPOINT,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                    "X-Goog-User-Project": QUOTA_PROJECT,
                },
                json={"jsonrpc": "2.0", "id": self._id, "method": "tools/call", "params": {"name": name, "arguments": arguments or {}}},
                timeout=timeout,
            )
            body = (resp.text or "").strip()
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/event-stream" in ctype or body.startswith(("event:", "data:", ":")):
                data = None
                for ln in body.splitlines():
                    ln = ln.strip()
                    if ln.startswith("data:"):
                        p = ln[5:].strip()
                        if p and p != "[DONE]":
                            try:
                                data = json.loads(p)
                            except Exception:
                                pass
                if data is None:
                    raise RuntimeError(f"Unparseable SSE on {name}: {body[:300]}")
            else:
                data = resp.json()
            if "error" in data:
                raise RuntimeError(f"MCP error on {name}: {data['error']}")
            result = data.get("result", {})
            if result.get("isError"):
                txt = " ".join(c.get("text", "") for c in result.get("content", []) if isinstance(c, dict))
                if attempt + 1 < retries and any(
                    k in txt.upper()
                    for k in ("DEADLINE", "UNAVAILABLE", "INTERNAL", "RATE_LIMIT", "QUOTA EXCEEDED", "RESOURCE_EXHAUSTED", "429")
                ):
                    wait_s = 35 * (attempt + 1) if ("QUOTA" in txt.upper() or "429" in txt or "RATE" in txt.upper()) else 6 * (attempt + 1)
                    print(f"  [MCP retry {attempt+1}/{retries} on {name}] sleeping {wait_s}s: {txt[:160]}", flush=True)
                    time.sleep(wait_s)
                    continue
                raise RuntimeError(f"MCP tool {name} failed: {txt}")
            if isinstance(result.get("structuredContent"), dict):
                return result["structuredContent"]
            joined = "\n".join(c.get("text", "") for c in result.get("content", []) if isinstance(c, dict)).strip()
            return json.loads(joined) if joined.startswith("{") else {"text": joined}
        raise RuntimeError(f"Exhausted retries on {name}")


def check_cu_balance(stage: str) -> float:
    out = subprocess.check_output([COLAB_EXE, "usage"], text=True, stderr=subprocess.STDOUT)
    m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", out)
    if not m:
        raise RuntimeError(f"Could not parse Colab CU balance:\n{out}")
    bal = float(m.group(1))
    print(f"[{stage}] Colab Pro+ balance: {bal:.2f} CU (floor: {CU_FLOOR:.1f} CU)", flush=True)
    if bal <= CU_FLOOR:
        raise RuntimeError(f"HARD STOP: balance {bal:.2f} CU <= {CU_FLOOR:.1f} CU")
    return bal


def contents_put(conn_url: str, token: str, remote_path: str, raw_bytes: bytes, *, retries: int = 4) -> None:
    quoted = quote(remote_path.strip("/"), safe="/")
    url = f"{conn_url.rstrip('/')}/api/contents/{quoted}"
    for attempt in range(retries):
        try:
            resp = requests.put(
                url,
                params={"authuser": "0", "colab-runtime-proxy-token": token},
                headers={"X-Colab-Client-Agent": "colab-cli", "X-Colab-Runtime-Proxy-Token": token},
                json={
                    "name": remote_path.split("/")[-1],
                    "path": remote_path.lstrip("/"),
                    "type": "file",
                    "format": "base64",
                    "content": base64.b64encode(raw_bytes).decode("ascii"),
                    "chunk": 1,
                },
                timeout=(30, 180),
            )
            resp.raise_for_status()
            return
        except requests.RequestException as exc:
            if attempt + 1 >= retries:
                raise
            print(f"  [contents_put retry {attempt+1}/{retries} for {remote_path}] {exc}", flush=True)
            time.sleep(5 * (attempt + 1))


def contents_get(conn_url: str, token: str, remote_path: str, *, retries: int = 3) -> bytes:
    quoted = quote(remote_path.strip("/"), safe="/")
    url = f"{conn_url.rstrip('/')}/api/contents/{quoted}"
    for attempt in range(retries):
        try:
            resp = requests.get(
                url,
                params={"content": "1", "authuser": "0", "colab-runtime-proxy-token": token},
                headers={"X-Colab-Client-Agent": "colab-cli", "X-Colab-Runtime-Proxy-Token": token},
                timeout=(30, 180),
            )
            resp.raise_for_status()
            d = resp.json()
            if d.get("format") == "base64":
                return base64.b64decode(d["content"])
            return str(d.get("content", "")).encode("utf-8")
        except requests.RequestException as exc:
            if attempt + 1 >= retries:
                raise
            time.sleep(4 * (attempt + 1))
    raise RuntimeError(f"contents_get failed for {remote_path}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Swarm Hunt Pure-HTTPS Colab MCP GPU Pilot Runner")
    parser.add_argument("--attach-runtime", default=None, help="Attach to an already-allocated dedicated Colab runtime name")
    parser.add_argument("--adopt-running", action="store_true", help="Keep live gnina shards running while replacing only the Python controller")
    parser.add_argument("--max-seconds", type=int, default=28800, help="Maximum wall-clock seconds before timeout (default 28800s / 8h)")
    args = parser.parse_args()

    check_cu_balance("PRE-FLIGHT")
    mcp = ColabMCP()
    runtime_name: str | None = args.attach_runtime

    try:
        if runtime_name:
            print(f"Attaching to existing dedicated Colab runtime: {runtime_name}...", flush=True)
            sess_info = mcp.call("list_sessions", {"parent": runtime_name}, timeout=60)
            sessions = sess_info.get("sessions") or []
            if sessions:
                session_name = sessions[0]["name"]
                print(f"Reusing existing session: {session_name}", flush=True)
            else:
                sess = mcp.call("create_session", {"parent": runtime_name, "sessionId": "swarm-hunt-pilot"}, timeout=90)
                session_name = sess["name"]
                print(f"Created session: {session_name}", flush=True)
        else:
            # Prefer fastest high-vCPU/high-RAM GPUs (never 2-vCPU T4 SHAPE_STANDARD which thrashes GNINA & risks Boltz-2 OOM)
            probe_order = [
                ("H100", "SHAPE_STANDARD"),
                ("A100", "SHAPE_HIGHMEM"),
                ("G4", "SHAPE_STANDARD"),
                ("L4", "SHAPE_STANDARD"),
                ("A100", "SHAPE_STANDARD"),
                ("T4", "SHAPE_HIGHMEM"),
            ]
            rt: dict[str, Any] | None = None
            for accel, shape in probe_order:
                try:
                    print(f"Provisioning dedicated Colab GPU runtime: {accel} ({shape})...", flush=True)
                    rt = mcp.call(
                        "create_runtime",
                        {
                            "requestId": str(uuid.uuid4()),
                            "runtime": {"runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": accel, "shape": shape}},
                        },
                        timeout=240,
                        retries=2,
                    )
                    runtime_name = rt["name"]
                    print(f"Allocated runtime: {runtime_name} ({accel} / {shape})", flush=True)
                    break
                except Exception as exc:
                    print(f"  {accel}/{shape} unavailable: {exc}", flush=True)
            if not rt or not runtime_name:
                raise RuntimeError("No Colab GPU runtime could be provisioned")

            sess = mcp.call("create_session", {"parent": runtime_name, "sessionId": "swarm-hunt-pilot"}, timeout=90)
            session_name = sess["name"]
            print(f"Created session: {session_name}", flush=True)

        # Combine directory prep + background launch into ONE single execute_code call (zero RPM waste!)
        ci = mcp.call("get_runtime", {"name": runtime_name})["connectionInfo"]
        conn_url, token = ci["url"], ci["token"]
        # Create directories via Jupyter Contents API (directory type PUT — zero execute_code quota!)
        for dpath in ("/content/swarm_gpu", "/content/out"):
            quoted = quote(dpath.strip("/"), safe="/")
            for attempt in range(4):
                try:
                    requests.put(
                        f"{conn_url.rstrip('/')}/api/contents/{quoted}",
                        params={"authuser": "0", "colab-runtime-proxy-token": token},
                        headers={"X-Colab-Client-Agent": "colab-cli", "X-Colab-Runtime-Proxy-Token": token},
                        json={"type": "directory"},
                        timeout=(30, 90),
                    )
                    break
                except requests.RequestException as exc:
                    if attempt + 1 >= 4:
                        raise
                    print(f"  [mkdir retry {attempt+1}/4 for {dpath}] {exc}", flush=True)
                    time.sleep(5 * (attempt + 1))

        uploads = [
            (ARENA_DIR / "cns_repurposing_library_v1.smi", "/content/swarm_gpu/cns_repurposing_library_v1.smi"),
            (ARENA_DIR / "cns_repurposing_library_v1_full.json", "/content/swarm_gpu/cns_repurposing_library_v1_full.json"),
            (REPO_ROOT / "gpu_worker" / "colab_remote_screen.py", "/content/swarm_gpu/colab_remote_screen.py"),
        ]
        for local_p, remote_p in uploads:
            raw = local_p.read_bytes()
            print(f"Uploading {local_p.name} ({len(raw)/1024:.1f} KB) -> {remote_p}", flush=True)
            contents_put(conn_url, token, remote_p, raw)

        # Single execute_code call to cleanly stop any prior worker and start the background worker (NEVER poll via execute_code!)
        kill_children = (
            ""
            if args.adopt_running
            else "subprocess.run(['pkill', '-9', '-x', 'gnina'], check=False)\nsubprocess.run(['pkill', '-9', '-f', 'boltz'], check=False)\n"
        )
        launch_code = (
            "import json, subprocess, sys, time\n"
            "from datetime import datetime, timezone\n"
            "from pathlib import Path\n"
            "Path('/content/out').mkdir(parents=True, exist_ok=True)\n"
            + kill_children
            + "subprocess.run(['pkill', '-9', '-f', 'colab_remote_screen.py'], check=False)\n"
            "time.sleep(1.0)\n"
            "Path('/content/out/status.json').write_text(json.dumps({'state':'RUNNING','detail':'Launching worker','updated_at_utc':datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}))\n"
            "log_fh = open('/content/out/screen.log', 'w', buffering=1)\n"
            "p = subprocess.Popen([sys.executable, '-u', '/content/swarm_gpu/colab_remote_screen.py'], stdout=log_fh, stderr=subprocess.STDOUT)\n"
            "open('/content/out/screen.pid', 'w').write(str(p.pid))\n"
            "print(f'LAUNCHED pid={p.pid}')\n"
        )
        res = mcp.call("execute_code", {"session": session_name, "executionId": str(uuid.uuid4()), "code": launch_code}, retries=5)
        print(f"Remote launch response: {json.dumps(res)[:300]}", flush=True)

        # Poll /content/out/screen.log and /content/out/status.json directly via Jupyter Contents API (0 execute_code RPM!),
        # plus send a lightweight 1-line execute_code kernel keepalive every 480s (8 min) so high-demand GPUs (A100/H100/L4)
        # never get reaped as idle kernels (~0.125 RPM).
        last_line_count = 0
        t0 = time.perf_counter()
        last_tok_refresh = t0
        last_keepalive = t0
        while True:
            time.sleep(20)
            now = time.perf_counter()
            if now - last_tok_refresh > 480:
                try:
                    ci = mcp.call("get_runtime", {"name": runtime_name})["connectionInfo"]
                    conn_url, token = ci["url"], ci["token"]
                    last_tok_refresh = now
                except Exception as exc:
                    if "not found" in str(exc).lower():
                        raise RuntimeError(f"Colab runtime {runtime_name} was reclaimed/terminated externally: {exc}") from exc
                    print(f"  [poll {int(now-t0)}s] token refresh transient error ({exc}); retrying next cycle", flush=True)

            if now - last_keepalive > 480:
                try:
                    mcp.call(
                        "execute_code",
                        {"session": session_name, "executionId": str(uuid.uuid4()), "code": "import time; print('keepalive', int(time.time()))"},
                        timeout=60,
                        retries=2,
                    )
                    last_keepalive = now
                except Exception as exc:
                    if "not found" in str(exc).lower():
                        raise RuntimeError(f"Colab session/runtime {runtime_name} disappeared during keepalive: {exc}") from exc
                    print(f"  [poll {int(now-t0)}s] keepalive transient error ({exc}); retrying next cycle", flush=True)

            try:
                log_txt = contents_get(conn_url, token, "/content/out/screen.log", retries=2).decode("utf-8", errors="replace")
                lines = log_txt.splitlines()
                for nl in lines[last_line_count:]:
                    print(f"  [COLAB] {nl}", flush=True)
                last_line_count = len(lines)
            except Exception as exc:
                print(f"  [poll {int(now-t0)}s] log not ready yet ({exc})", flush=True)

            try:
                st_raw = contents_get(conn_url, token, "/content/out/status.json", retries=2).decode("utf-8", errors="replace")
                st = json.loads(st_raw)
                if st.get("state") == "DONE":
                    print(f"Remote Colab GPU pilot DONE at {int(now-t0)}s: {st.get('detail')}", flush=True)
                    break
                if st.get("state") == "ERROR":
                    raise RuntimeError(f"Remote Colab script failed: {st.get('detail')}")
            except (requests.RequestException, json.JSONDecodeError) as exc:
                print(f"  [poll {int(now-t0)}s] status transient error ({exc}); continuing", flush=True)

            if now - t0 > args.max_seconds:
                raise TimeoutError(f"Colab GPU pilot exceeded {args.max_seconds}s ceiling")

        # Download pilot_gpu_results.zip cleanly via refreshed proxy token
        ci = mcp.call("get_runtime", {"name": runtime_name})["connectionInfo"]
        zip_bytes = contents_get(ci["url"], ci["token"], "/content/out/pilot_gpu_results.zip", retries=5)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        local_zip = OUT_DIR / "pilot_gpu_results.zip"
        local_zip.write_bytes(zip_bytes)
        with zipfile.ZipFile(local_zip, "r") as zf:
            zf.extractall(OUT_DIR)
        print(f"Downloaded & unpacked {len(zip_bytes)/1024:.1f} KB -> {OUT_DIR}", flush=True)
    finally:
        if runtime_name:
            print(f"Tearing down ONLY our dedicated runtime: {runtime_name}...", flush=True)
            try:
                mcp.call("delete_runtime", {"name": runtime_name, "allowMissing": True}, timeout=60)
                print(f"Deleted {runtime_name} cleanly.", flush=True)
            except Exception as exc:
                print(f"WARNING: delete_runtime error: {exc}", flush=True)
        check_cu_balance("POST-RUN")


if __name__ == "__main__":
    main()
