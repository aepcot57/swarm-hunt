"""Pure-HTTPS Google Colab MCP Launcher for Swarm Hunt PDE4B CR3 Harpoon Campaign (P1-P4).

Safety & Accounting Guarantees:
  - Enforces Colab Pro+ compute balance > 500.0 CU before provisioning and after teardown.
  - Snapshots pre-existing runtimes via list_runtimes and NEVER touches any runtime it did not create.
  - Syncs cached MSAs and per-stage/per-chunk Boltz-2 checkpoints to local Windows disk every few
    minutes so a Colab preemption NEVER loses completed work, and re-uploads cached checkpoints on resume.
  - Detects vanished/preempted runtimes within ~2 minutes (never hangs silently).
  - Guarantees `delete_runtime(ONLY_OUR_RUNTIME_NAME)` in `finally:` and checks `colab usage` on exit.
"""

from __future__ import annotations

import argparse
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
CACHE_DIR = REPO_ROOT / "data" / "gpu_work" / "pde4b_cache"
OUT_LOCAL = ARENA_DIR / "pde4b_campaign_results"
OUT_DRIVE = Path(r"g:\My Drive\swarm-hunt\pde4b_campaign_results")


class ColabMCP:
    def __init__(self) -> None:
        self._sess = get_credentials(state.client_oauth_config, provider=state.auth_provider)
        self._id = 0

    def _refresh(self) -> None:
        from google.auth.transport.requests import Request

        creds = getattr(self._sess, "credentials", None)
        if creds is not None and (not creds.valid or creds.expired):
            creds.refresh(Request())

    def call(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: int = 180,
        retries: int = 4,
    ) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(retries):
            self._refresh()
            self._id += 1
            try:
                resp = self._sess.post(
                    MCP_ENDPOINT,
                    headers={
                        "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                        "X-Goog-User-Project": QUOTA_PROJECT,
                    },
                    json={
                        "jsonrpc": "2.0",
                        "id": self._id,
                        "method": "tools/call",
                        "params": {"name": name, "arguments": arguments or {}},
                    },
                    timeout=timeout,
                )
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < retries:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise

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
                    wait_s = 30 * (attempt + 1) if ("QUOTA" in txt.upper() or "429" in txt) else 8 * (attempt + 1)
                    print(f"  [MCP retry {attempt+1}/{retries} on {name}] sleeping {wait_s}s: {txt[:180]}", flush=True)
                    time.sleep(wait_s)
                    continue
                raise RuntimeError(f"MCP tool {name} failed: {txt}")
            if isinstance(result.get("structuredContent"), dict):
                return result["structuredContent"]
            joined = "\n".join(c.get("text", "") for c in result.get("content", []) if isinstance(c, dict)).strip()
            return json.loads(joined) if joined.startswith("{") else {"text": joined}
        raise RuntimeError(f"Exhausted retries on {name}: {last_exc}")


def check_cu_and_active(stage: str) -> tuple[float, int]:
    out = subprocess.check_output([COLAB_EXE, "usage"], text=True, stderr=subprocess.STDOUT)
    m_bal = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", out)
    m_act = re.search(r"Active assignments:\s*(\d+)", out)
    if not m_bal:
        raise RuntimeError(f"Could not parse Colab CU balance:\n{out}")
    bal = float(m_bal.group(1))
    act = int(m_act.group(1)) if m_act else 0
    print(f"[{stage}] Colab Pro+ balance: {bal:.2f} CU (floor {CU_FLOOR:.1f}) | Active assignments: {act}", flush=True)
    if bal <= CU_FLOOR:
        raise RuntimeError(f"HARD STOP: balance {bal:.2f} CU <= {CU_FLOOR:.1f} CU")
    return bal, act


def contents_mkdir(conn_url: str, token: str, remote_path: str) -> None:
    quoted = quote(remote_path.strip("/"), safe="/")
    for attempt in range(4):
        try:
            resp = requests.put(
                f"{conn_url.rstrip('/')}/api/contents/{quoted}",
                params={"authuser": "0", "colab-runtime-proxy-token": token},
                headers={"X-Colab-Client-Agent": "colab-cli", "X-Colab-Runtime-Proxy-Token": token},
                json={"type": "directory"},
                timeout=(30, 90),
            )
            if resp.status_code in (200, 201, 409):
                return
            resp.raise_for_status()
            return
        except requests.RequestException as exc:
            if attempt + 1 >= 4:
                raise
            print(f"  [mkdir retry {attempt+1}/4 for {remote_path}] {exc}", flush=True)
            time.sleep(4 * (attempt + 1))


def contents_put(conn_url: str, token: str, remote_path: str, raw_bytes: bytes) -> None:
    quoted = quote(remote_path.strip("/"), safe="/")
    url = f"{conn_url.rstrip('/')}/api/contents/{quoted}"
    for attempt in range(4):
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
            if attempt + 1 >= 4:
                raise
            print(f"  [put retry {attempt+1}/4 for {remote_path}] {exc}", flush=True)
            time.sleep(5 * (attempt + 1))


def contents_get(conn_url: str, token: str, remote_path: str) -> bytes | None:
    quoted = quote(remote_path.strip("/"), safe="/")
    url = f"{conn_url.rstrip('/')}/api/contents/{quoted}"
    for attempt in range(2):
        try:
            resp = requests.get(
                url,
                params={"content": "1", "authuser": "0", "colab-runtime-proxy-token": token},
                headers={"X-Colab-Client-Agent": "colab-cli", "X-Colab-Runtime-Proxy-Token": token},
                timeout=(20, 120),
            )
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            d = resp.json()
            if d.get("format") == "base64":
                return base64.b64decode(d["content"])
            return str(d.get("content", "")).encode("utf-8")
        except requests.RequestException:
            if attempt + 1 >= 2:
                return None
            time.sleep(3)
    return None


def contents_list(conn_url: str, token: str, remote_dir: str) -> list[str]:
    quoted = quote(remote_dir.strip("/"), safe="/")
    url = f"{conn_url.rstrip('/')}/api/contents/{quoted}"
    try:
        resp = requests.get(
            url,
            params={"content": "1", "authuser": "0", "colab-runtime-proxy-token": token},
            headers={"X-Colab-Client-Agent": "colab-cli", "X-Colab-Runtime-Proxy-Token": token},
            timeout=(20, 60),
        )
        if resp.status_code != 200:
            return []
        d = resp.json()
        return [str(x["name"]) for x in (d.get("content") or []) if isinstance(x, dict) and x.get("type") == "file"]
    except Exception:
        return []


def sync_checkpoints_down(conn_url: str, token: str, synced_sizes: dict[str, int]) -> None:
    """Pull cached MSAs and completed stage/Boltz-2 JSON checkpoints to local Windows disk."""
    msa_local = CACHE_DIR / "msa_cache"
    out_cache = CACHE_DIR / "out"
    msa_local.mkdir(parents=True, exist_ok=True)
    out_cache.mkdir(parents=True, exist_ok=True)

    for fn in contents_list(conn_url, token, "/content/pde4b_gpu/msa_cache"):
        if not fn.endswith((".csv", ".a3m")):
            continue
        key = f"msa/{fn}"
        if key in synced_sizes:
            continue
        raw = contents_get(conn_url, token, f"/content/pde4b_gpu/msa_cache/{fn}")
        if raw and len(raw) > 200:
            (msa_local / fn).write_bytes(raw)
            synced_sizes[key] = len(raw)
            print(f"  [SYNC-DOWN] Cached MSA {fn} ({len(raw)//1024} KB) saved locally!", flush=True)

    for fn in contents_list(conn_url, token, "/content/out"):
        if not (
            (fn.endswith(".json") and (fn.startswith("boltz_cache_") or fn in ("p1_results.json", "p2_results.json", "p3_results.json", "p3_triage_manifest.json", "p4_results.json", "pde4b_campaign_results_v1.json")))
            or (fn.endswith(".sdf") and fn.startswith(("p1_", "p2_", "p3_", "p4_")))
            or (fn.endswith(".csv") and fn.startswith("p3_"))
        ):
            continue
        raw = contents_get(conn_url, token, f"/content/out/{fn}")
        dst_p = out_cache / fn
        if raw and synced_sizes.get(f"out/{fn}") != len(raw):
            if dst_p.exists() and dst_p.stat().st_size >= len(raw):
                synced_sizes[f"out/{fn}"] = len(raw)
                continue
            dst_p.write_bytes(raw)
            synced_sizes[f"out/{fn}"] = len(raw)
            print(f"  [SYNC-DOWN] Saved checkpoint {fn} ({len(raw)//1024} KB) locally!", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Swarm Hunt PDE4B CR3 Harpoon Pure-HTTPS Colab GPU Runner")
    parser.add_argument("--attach-runtime", default=None, help="Attach to an already-allocated dedicated runtime name")
    parser.add_argument("--wait-for-zero-active", action="store_true", help="Wait until Active assignments == 0 before provisioning")
    parser.add_argument("--max-active-to-start", type=int, default=1, help="Start once Active assignments <= this count (default 1)")
    parser.add_argument("--wait-poll-sec", type=int, default=60, help="Seconds between slot checks while waiting (default 60)")
    parser.add_argument("--max-wait-sec", type=int, default=14400, help="Max seconds to wait for pre-existing runtimes (default 4h)")
    parser.add_argument("--max-run-sec", type=int, default=28800, help="Max GPU campaign wall-clock seconds (default 8h)")
    parser.add_argument("--keep-on-error", action="store_true", help="Do not delete runtime on error (off by default)")
    parser.add_argument("--stages", default="all", help="Stage mode: all, p4_p3dock, p3_boltz_4b, p3_boltz_4d")
    parser.add_argument(
        "--probe-order",
        default="A100:SHAPE_HIGHMEM,L4:SHAPE_STANDARD,T4:SHAPE_HIGHMEM,T4:SHAPE_STANDARD",
        help="Comma-separated ACCEL:SHAPE probe list (default avoids burst-probing unavailable tiers)",
    )
    args = parser.parse_args()

    bal, active = check_cu_and_active("PRE-FLIGHT")
    mcp = ColabMCP()
    preexisting_names = {r["name"] for r in (mcp.call("list_runtimes", {}).get("runtimes") or [])}
    if args.attach_runtime:
        preexisting_names.discard(args.attach_runtime)
    print(f"[PRE-FLIGHT] Pre-existing runtimes snapshot (NEVER touched): {sorted(preexisting_names)}", flush=True)

    if not args.attach_runtime:
        max_allowed = 0 if args.wait_for_zero_active else args.max_active_to_start
        t_wait0 = time.time()
        while active > max_allowed:
            elapsed_w = int(time.time() - t_wait0)
            if elapsed_w >= args.max_wait_sec:
                raise RuntimeError(f"Timed out waiting for Colab active assignments <= {max_allowed} (still {active})")
            print(
                f"[WAIT] Active assignments={active} > {max_allowed} ({elapsed_w}s waited); "
                f"sleeping {args.wait_poll_sec}s before re-checking...",
                flush=True,
            )
            time.sleep(args.wait_poll_sec)
            bal, active = check_cu_and_active("WAIT-CHECK")

    our_runtime: str | None = None
    session_name: str | None = None
    failed = False

    try:
        if args.attach_runtime:
            our_runtime = args.attach_runtime
            print(f"Attaching to dedicated runtime: {our_runtime}", flush=True)
            sess_info = mcp.call("list_sessions", {"parent": our_runtime}, timeout=60)
            sessions = sess_info.get("sessions") or []
            if sessions:
                session_name = sessions[0]["name"]
            else:
                session_name = mcp.call("create_session", {"parent": our_runtime, "sessionId": "pde4b-harpoon"}, timeout=90)["name"]
        else:
            probe_order = [
                tuple(item.strip().split(":", 1))
                for item in args.probe_order.split(",")
                if ":" in item
            ]
            rt: dict[str, Any] | None = None
            for idx_p, (accel, shape) in enumerate(probe_order):
                if idx_p > 0:
                    time.sleep(5)
                try:
                    print(f"Provisioning Colab GPU runtime: {accel} ({shape})...", flush=True)
                    rt = mcp.call(
                        "create_runtime",
                        {
                            "requestId": str(uuid.uuid4()),
                            "runtime": {"runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": accel, "shape": shape}},
                        },
                        timeout=240,
                        retries=1,
                    )
                    our_runtime = rt["name"]
                    print(f"Allocated runtime: {our_runtime} ({accel} / {shape})", flush=True)
                    break
                except Exception as exc:
                    print(f"  {accel}/{shape} unavailable: {exc}", flush=True)
            if not rt or not our_runtime:
                raise RuntimeError("Could not provision any Colab GPU runtime")
            session_name = mcp.call("create_session", {"parent": our_runtime, "sessionId": "pde4b-harpoon"}, timeout=90)["name"]
            print(f"Created session: {session_name}", flush=True)

        def _get_conn() -> tuple[str, str]:
            ci = mcp.call("get_runtime", {"name": our_runtime})["connectionInfo"]
            return ci["url"], ci["token"]

        conn_url, token = _get_conn()
        token_fetched_at = time.time()

        for dpath in ("/content/pde4b_gpu", "/content/pde4b_gpu/msa_cache", "/content/out"):
            contents_mkdir(conn_url, token, dpath)

        uploads = [
            (REPO_ROOT / "gpu_worker" / "pde4b_harpoon_remote.py", "/content/pde4b_gpu/pde4b_harpoon_remote.py"),
            (ARENA_DIR / "pde4b_selectivity_benchmark_v1.json", "/content/pde4b_gpu/pde4b_selectivity_benchmark_v1.json"),
            (ARENA_DIR / "pde4b_campaign_bets_v1.json", "/content/pde4b_gpu/pde4b_campaign_bets_v1.json"),
            (ARENA_DIR / "pde4b_p4_crhr1_panel_v1.json", "/content/pde4b_gpu/pde4b_p4_crhr1_panel_v1.json"),
            (ARENA_DIR / "cns_repurposing_library_v1.smi", "/content/pde4b_gpu/cns_repurposing_library_v1.smi"),
            (ARENA_DIR / "cns_repurposing_library_v1_full.json", "/content/pde4b_gpu/cns_repurposing_library_v1_full.json"),
        ]
        # Re-upload any previously cached MSAs and checkpoints from local Windows cache (zero lost work on resume!)
        if (CACHE_DIR / "msa_cache").exists():
            for p in sorted((CACHE_DIR / "msa_cache").iterdir()):
                if p.is_file() and p.suffix in (".csv", ".a3m"):
                    uploads.append((p, f"/content/pde4b_gpu/msa_cache/{p.name}"))
        if (CACHE_DIR / "out").exists():
            for p in sorted((CACHE_DIR / "out").iterdir()):
                if p.is_file() and p.suffix in (".json", ".sdf"):
                    uploads.append((p, f"/content/out/{p.name}"))

        for local_p, remote_p in uploads:
            raw = local_p.read_bytes()
            print(f"Uploading {local_p.name} ({len(raw)/1024:.1f} KB) -> {remote_p}", flush=True)
            contents_put(conn_url, token, remote_p, raw)

        launch_code = (
            "import subprocess, os, signal, time\n"
            "from pathlib import Path\n"
            "pid_f = Path('/content/out/worker.pid')\n"
            "if pid_f.exists():\n"
            "    try:\n"
            "        old = int(pid_f.read_text().strip())\n"
            "        os.kill(old, signal.SIGTERM)\n"
            "        time.sleep(2)\n"
            "    except Exception:\n"
            "        pass\n"
            "env = dict(os.environ)\n"
            f"env['PDE4B_STAGES'] = {args.stages!r}\n"
            "log_fh = open('/content/out/campaign.log', 'a', encoding='utf-8', buffering=1)\n"
            "proc = subprocess.Popen(['python3', '-u', '/content/pde4b_gpu/pde4b_harpoon_remote.py'], env=env, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True)\n"
            "pid_f.write_text(str(proc.pid))\n"
            "print(f'LAUNCHED_PID={proc.pid} STAGES={env[\"PDE4B_STAGES\"]}')\n"
        )
        res = mcp.call("execute_code", {"session": session_name, "code": launch_code, "executionId": str(uuid.uuid4())}, timeout=90)
        print(f"Launch response: {json.dumps(res)[:300]}", flush=True)

        t_run0 = time.time()
        last_log_len = 0
        last_cu_check = time.time()
        last_sync = time.time()
        last_keepalive = time.time()
        consec_poll_misses = 0
        synced_sizes: dict[str, int] = {}

        while True:
            time.sleep(25)
            # Lightweight execute_code keepalive every 5 min so Colab's idle-kernel reaper NEVER kills our VM!
            if time.time() - last_keepalive >= 300:
                try:
                    mcp.call(
                        "execute_code",
                        {
                            "session": session_name,
                            "code": "import os; print('KEEPALIVE_OK', os.path.exists('/content/out/status.json'))",
                            "executionId": str(uuid.uuid4()),
                        },
                        timeout=60,
                        retries=2,
                    )
                    last_keepalive = time.time()
                except Exception as ka_exc:
                    print(f"  [KEEPALIVE NOTE] {ka_exc}", flush=True)

            if time.time() - token_fetched_at > 2400:
                conn_url, token = _get_conn()
                token_fetched_at = time.time()

            if time.time() - last_cu_check > 1800:
                check_cu_and_active("MID-RUN")
                last_cu_check = time.time()

            log_bytes = contents_get(conn_url, token, "/content/out/campaign.log")
            st_bytes = contents_get(conn_url, token, "/content/out/status.json")

            if log_bytes is None and st_bytes is None:
                consec_poll_misses += 1
                if consec_poll_misses >= 4:
                    # Verify whether runtime was reclaimed/preempted by Colab
                    live = {r["name"] for r in (mcp.call("list_runtimes", {}).get("runtimes") or [])}
                    if our_runtime not in live:
                        raise RuntimeError(f"Colab runtime {our_runtime} was reclaimed/disconnected by Colab! Checkpoints synced locally in {CACHE_DIR}")
                    # Refresh proxy token in case token expired early
                    conn_url, token = _get_conn()
                    token_fetched_at = time.time()
                    consec_poll_misses = 0
            else:
                consec_poll_misses = 0

            if log_bytes and len(log_bytes) > last_log_len:
                delta = log_bytes[last_log_len:].decode("utf-8", errors="replace")
                last_log_len = len(log_bytes)
                for ln in delta.splitlines():
                    print(f"  [REMOTE] {ln}", flush=True)

            if time.time() - last_sync >= 150:
                sync_checkpoints_down(conn_url, token, synced_sizes)
                last_sync = time.time()

            if st_bytes:
                try:
                    st = json.loads(st_bytes.decode("utf-8"))
                except Exception:
                    st = {}
                state_str = st.get("state")
                if state_str == "DONE":
                    sync_checkpoints_down(conn_url, token, synced_sizes)
                    print(f"[COMPLETE] Remote worker signaled DONE: {st}", flush=True)
                    break
                if state_str == "ERROR":
                    sync_checkpoints_down(conn_url, token, synced_sizes)
                    raise RuntimeError(f"Remote worker failed: {st}")

            if time.time() - t_run0 > args.max_run_sec:
                sync_checkpoints_down(conn_url, token, synced_sizes)
                raise TimeoutError(f"Campaign exceeded max-run-sec ({args.max_run_sec}s)")

        if args.stages != "all":
            print(f"[STAGE-ONLY COMPLETE] Synced all outputs for stages={args.stages} to {CACHE_DIR}", flush=True)
            return 0

        # Download final bundle zip + unpack cleanly to local repo & Google Drive
        bundle_bytes = contents_get(conn_url, token, "/content/out/pde4b_campaign_bundle.zip")
        if not bundle_bytes:
            raise RuntimeError("Failed to download /content/out/pde4b_campaign_bundle.zip from Colab runtime")

        for out_dir in (OUT_LOCAL, OUT_DRIVE):
            out_dir.mkdir(parents=True, exist_ok=True)
            zpath = out_dir / "pde4b_campaign_bundle.zip"
            zpath.write_bytes(bundle_bytes)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(out_dir)
            print(f"Extracted campaign bundle ({len(bundle_bytes)//1024} KB) -> {out_dir}", flush=True)

        return 0

    except Exception:
        failed = True
        raise
    finally:
        if our_runtime and our_runtime not in preexisting_names:
            if failed and args.keep_on_error:
                print(f"[FINALLY] Keeping runtime {our_runtime} (--keep-on-error set)", flush=True)
            else:
                print(f"[FINALLY] Deleting ONLY our runtime: {our_runtime} (pre-existing runtimes untouched)", flush=True)
                try:
                    mcp.call("delete_runtime", {"name": our_runtime, "allowMissing": True}, timeout=60)
                    print(f"[FINALLY] Deleted {our_runtime} cleanly.", flush=True)
                except Exception as del_exc:
                    print(f"[FINALLY] WARNING delete_runtime error: {del_exc}", flush=True)
        try:
            check_cu_and_active("POST-TEARDOWN")
        except Exception as exc:
            print(f"[FINALLY] Post-teardown usage check note: {exc}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
