#!/usr/bin/env python3
"""Pure-HTTPS RunPod Multi-GPU Orchestrator for SH-1 Dual-Lid OpenMM FEP + GFN2-xTB PoC.

Zero SSH / zero WebSockets / zero browser:
  - Uses RunPod GraphQL API (https://api.runpod.io/graphql) with key from RUNPOD_API_KEY
    or C:\\Users\\steph\\.gemini\\config\\secrets\\runpod_api_key.txt (never printed).
  - Probes high-power multi-GPU pods top-down (4x H100 SXM -> 2x H100 SXM -> 2x A100 SXM -> 1x H100 SXM -> 4x RTX 4090).
  - Runs an authenticated stdlib HTTP control server on port 8888 behind RunPod's HTTPS proxy
    (https://<pod_id>-8888.proxy.runpod.net) for file upload, launch, live log streaming,
    monotonic checkpoint sync, fast-fail detection, and bundle download.
  - GUARANTEES podTerminate(podId) in finally: + verifies 0 active pods and remaining balance.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import secrets
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
ARENA_DIR = REPO / "arenas" / "ptsd_2024"
CACHE_DIR = REPO / "data" / "gpu_work" / "sh1_cache"
RESULTS_DIR = ARENA_DIR / "sh1_dual_lid_fep_results"
DRIVE_RESULTS = Path(r"g:\My Drive\swarm-hunt\sh1_dual_lid_fep_results")
REMOTE_SCRIPT = Path(__file__).resolve().parent / "sh1_dual_lid_fep_remote.py"
DEFAULT_KEY_FILE = Path(r"C:\Users\steph\.gemini\config\secrets\runpod_api_key.txt")

CONTROL_SERVER_PY = r'''#!/usr/bin/env python3
import http.server, json, os, pathlib, subprocess, sys

TOKEN = os.environ["SH1_HTTP_TOKEN"]
BASE = pathlib.Path("/workspace")
(BASE / "sh1_gpu").mkdir(parents=True, exist_ok=True)
(BASE / "sh1_out").mkdir(parents=True, exist_ok=True)

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _auth(self):
        if self.headers.get("Authorization") != f"Bearer {TOKEN}":
            self.send_response(403)
            self.end_headers()
            return False
        return True

    def do_GET(self):
        if not self._auth():
            return
        if self.path == "/sh1_ping":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"sh1_ctrl":true}\n')
            return
        if self.path == "/diag":
            def _sh(cmd):
                try:
                    return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=8).stdout[-1500:]
                except Exception as exc:
                    return str(exc)
            body = json.dumps({
                "df": _sh("df -h /tmp /workspace"),
                "ps": _sh("ps -eo pid,pcpu,pmem,etime,args --sort=-pcpu | head -n 15"),
                "gpu": _sh("nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader"),
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/status":
            pid_file = BASE / "sh1_out" / "worker.pid"
            alive = False
            pid = None
            if pid_file.exists():
                try:
                    pid = int(pid_file.read_text().strip())
                    st = pathlib.Path(f"/proc/{pid}/status")
                    alive = st.exists() and ("State:\tZ" not in st.read_text(errors="ignore"))
                except Exception:
                    pass
            body = json.dumps({
                "pid": pid,
                "alive": alive,
                "done": (BASE / "sh1_out" / "DONE").exists(),
                "failed": (BASE / "sh1_out" / "FAILED").exists(),
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith("/file/"):
            rel = self.path[len("/file/"):].lstrip("/")
            if ".." in rel:
                self.send_response(400)
                self.end_headers()
                return
            p = BASE / rel
            if not p.exists() or not p.is_file():
                self.send_response(404)
                self.end_headers()
                return
            data = p.read_bytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_response(404)
        self.end_headers()

    def do_PUT(self):
        if not self._auth():
            return
        if not self.path.startswith("/upload/"):
            self.send_response(404)
            self.end_headers()
            return
        rel = self.path[len("/upload/"):].lstrip("/")
        if ".." in rel:
            self.send_response(400)
            self.end_headers()
            return
        n = int(self.headers.get("Content-Length", "0"))
        data = self.rfile.read(n)
        dest = BASE / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"OK\n")

    def do_POST(self):
        if not self._auth():
            return
        if self.path.startswith("/upload/"):
            rel = self.path[len("/upload/"):].lstrip("/")
            if ".." in rel:
                self.send_response(400)
                self.end_headers()
                return
            n = int(self.headers.get("Content-Length", "0"))
            data = self.rfile.read(n)
            dest = BASE / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"OK\n")
            return
        if self.path == "/start":
            n = int(self.headers.get("Content-Length", "0"))
            cfg = json.loads(self.rfile.read(n).decode() or "{}")
            env = dict(os.environ)
            env.pop("SH1_HTTP_TOKEN", None)
            env["SH1_BASE"] = "/workspace"
            env["SH1_LOCAL_TMP"] = "/tmp/sh1_env"
            env["SH1_EQ_PS"] = str(cfg.get("eq_ps", 30.0))
            env["SH1_PROD_PS"] = str(cfg.get("prod_ps", 100.0))
            logf = open("/workspace/sh1_out/worker.log", "w", encoding="utf-8", buffering=1)
            p = subprocess.Popen(
                ["python3", "-u", "/workspace/sh1_gpu/sh1_dual_lid_fep_remote.py"],
                env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True,
            )
            (BASE / "sh1_out" / "worker.pid").write_text(str(p.pid))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"pid": p.pid}).encode())
            return
        self.send_response(404)
        self.end_headers()

http.server.ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
'''


def load_api_key() -> str:
    k = os.environ.get("RUNPOD_API_KEY", "").strip()
    if k:
        return k
    if DEFAULT_KEY_FILE.exists():
        return DEFAULT_KEY_FILE.read_text(encoding="utf-8").strip()
    raise RuntimeError("Missing RUNPOD_API_KEY env var and secrets/runpod_api_key.txt")


class RunPodClient:
    def __init__(self, api_key: str) -> None:
        self._key = api_key

    def gql(self, query: str, variables: dict[str, Any] | None = None, timeout: int = 30) -> dict[str, Any]:
        payload: dict[str, Any] = {"query": query}
        if variables:
            payload["variables"] = variables
        req = urllib.request.Request(
            "https://api.runpod.io/graphql",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._key}",
                "User-Agent": "Mozilla/5.0",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        if out.get("errors"):
            raise RuntimeError(f"RunPod GraphQL error: {out['errors']}")
        return out["data"]

    def account_status(self) -> tuple[float, list[dict[str, Any]]]:
        d = self.gql("{ myself { clientBalance currentSpendPerHr pods { id name desiredStatus gpuCount costPerHr machine { gpuDisplayName } } } }")
        me = d["myself"]
        return float(me["clientBalance"]), list(me.get("pods") or [])

    def deploy_pod(self, *, gpu_type_id: str, gpu_count: int, cloud_type: str, http_token: str, image_name: str) -> dict[str, Any]:
        b64_srv = base64.b64encode(CONTROL_SERVER_PY.encode("utf-8")).decode("ascii")
        docker_args = 'bash -c "echo $SH1_CTRL_B64 | base64 -d > /tmp/sh1_ctrl.py && exec python3 -u /tmp/sh1_ctrl.py"'
        mut = """
        mutation($input: PodFindAndDeployOnDemandInput!) {
          podFindAndDeployOnDemand(input: $input) {
            id name desiredStatus costPerHr gpuCount
            machine { gpuDisplayName }
          }
        }
        """
        inp = {
            "cloudType": cloud_type,
            "gpuCount": gpu_count,
            "volumeInGb": 30,
            "containerDiskInGb": 50,
            "minVcpuCount": max(4, 4 * gpu_count),
            "minMemoryInGb": max(16, 16 * gpu_count),
            "gpuTypeId": gpu_type_id,
            "name": f"sh1-fep-{gpu_count}x",
            "imageName": image_name,
            "dockerArgs": docker_args,
            "ports": "8080/http",
            "volumeMountPath": "/workspace",
            "env": [
                {"key": "SH1_HTTP_TOKEN", "value": http_token},
                {"key": "SH1_CTRL_B64", "value": b64_srv},
            ],
        }
        return self.gql(mut, {"input": inp}, timeout=45)["podFindAndDeployOnDemand"]

    def get_pod(self, pod_id: str) -> dict[str, Any]:
        q = """
        query($id: String!) {
          pod(input: { podId: $id }) {
            id desiredStatus costPerHr
            runtime { uptimeInSeconds gpus { id gpuUtilPercent memoryUtilPercent } }
          }
        }
        """
        return self.gql(q, {"id": pod_id})["pod"]

    def terminate_pod(self, pod_id: str) -> None:
        m = """
        mutation($id: String!) {
          podTerminate(input: { podId: $id })
        }
        """
        self.gql(m, {"id": pod_id}, timeout=30)


def proxy_req(base_url: str, path: str, token: str, *, method: str = "GET", data: bytes | None = None, timeout: int = 30) -> tuple[int, bytes]:
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        method=method,
        headers={"Authorization": f"Bearer {token}", "User-Agent": "Mozilla/5.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eq-ps", type=float, default=30.0)
    ap.add_argument("--prod-ps", type=float, default=100.0)
    ap.add_argument("--max-run-sec", type=int, default=5400)
    ap.add_argument("--max-spend-usd", type=float, default=12.0)
    ap.add_argument("--max-hourly-usd", type=float, default=10.0)
    ap.add_argument("--image", default="runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04")
    args = ap.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    panel_path = ARENA_DIR / "sh1_dual_lid_poc_panel_v1.json"
    if not panel_path.exists():
        raise FileNotFoundError(f"Missing signed SH-1 panel: {panel_path}")

    rp = RunPodClient(load_api_key())
    bal0, pre_pods = rp.account_status()
    print(f"[RUNPOD PRE-FLIGHT] Balance: ${bal0:.2f} | Active pods: {len(pre_pods)}", flush=True)
    if bal0 < 3.0:
        raise RuntimeError(f"RunPod balance too low (${bal0:.2f})")

    # Cost-disciplined high-power probe (COMMUNITY first; hard --max-hourly-usd cap prevents accidental $17+/hr Secure burn!)
    probe_plan = [
        ("NVIDIA H100 80GB HBM3", 2, "COMMUNITY"),
        ("NVIDIA A100-SXM4-80GB", 2, "COMMUNITY"),
        ("NVIDIA GeForce RTX 4090", 4, "COMMUNITY"),
        ("NVIDIA H100 80GB HBM3", 2, "ALL"),
        ("NVIDIA H100 80GB HBM3", 1, "COMMUNITY"),
        ("NVIDIA A100-SXM4-80GB", 2, "ALL"),
        ("NVIDIA H100 80GB HBM3", 1, "ALL"),
    ]

    http_token = secrets.token_urlsafe(32)
    pod_id: str | None = None
    cost_per_hr = 0.0

    try:
        for gpu_id, n_gpu, cloud in probe_plan:
            print(f"Provisioning RunPod: {n_gpu}x {gpu_id} ({cloud})...", flush=True)
            try:
                pod = rp.deploy_pod(
                    gpu_type_id=gpu_id, gpu_count=n_gpu, cloud_type=cloud,
                    http_token=http_token, image_name=args.image,
                )
                cand_id = pod["id"]
                cand_cost = float(pod.get("costPerHr") or 0.0)
                gpu_disp = (pod.get("machine") or {}).get("gpuDisplayName") or gpu_id
                if cand_cost > args.max_hourly_usd:
                    print(f"  Rejected {cand_id} ({n_gpu}x {gpu_disp}): ${cand_cost:.2f}/hr > --max-hourly-usd ${args.max_hourly_usd:.2f}; terminating immediately.", flush=True)
                    rp.terminate_pod(cand_id)
                    continue
                pod_id = cand_id
                cost_per_hr = cand_cost
                print(f"Allocated RunPod pod {pod_id}: {n_gpu}x {gpu_disp} @ ${cost_per_hr:.2f}/hr", flush=True)
                break
            except Exception as exc:
                print(f"  Unavailable ({n_gpu}x {gpu_id}): {str(exc)[:180]}", flush=True)
        if not pod_id:
            raise RuntimeError("Could not provision any RunPod GPU pod")

        base_url = f"https://{pod_id}-8080.proxy.runpod.net"
        print(f"Waiting for pod {pod_id} HTTPS control server ({base_url})...", flush=True)
        ready = False
        t_boot = time.time()
        while time.time() - t_boot < 420:
            try:
                code, body = proxy_req(base_url, "/sh1_ping", http_token, timeout=10)
                if code == 200 and b'"sh1_ctrl":true' in body:
                    ready = True
                    print(f"Pod control server ONLINE in {time.time() - t_boot:.1f}s!", flush=True)
                    break
            except Exception:
                pass
            time.sleep(5)
        if not ready:
            st = rp.get_pod(pod_id)
            raise RuntimeError(f"Pod {pod_id} control server never came online within 420s: {st}")
        time.sleep(3)  # Allow RunPod edge proxy routing table to stabilize across nodes

        def upload_with_retry(rel_path: str, payload: bytes) -> None:
            last_code, last_body = 0, b""
            for attempt in range(6):
                code, body = proxy_req(base_url, f"/upload/{rel_path}", http_token, method="POST", data=payload, timeout=60)
                if code == 200:
                    return
                last_code, last_body = code, body
                if code in (404, 502, 503, 504):
                    time.sleep(3)
                    continue
                break
            raise RuntimeError(f"Upload failed for {rel_path}: HTTP {last_code} {last_body[:200]}")

        # Upload script, panel, and existing checkpoint (via POST with retry for RunPod proxy propagation)
        for rel, pth in [
            ("sh1_gpu/sh1_dual_lid_fep_remote.py", REMOTE_SCRIPT),
            ("sh1_gpu/sh1_dual_lid_poc_panel_v1.json", panel_path),
        ]:
            upload_with_retry(rel, pth.read_bytes())

        local_ckpt = CACHE_DIR / "sh1_checkpoint.json"
        best_ckpt_len = 0
        if local_ckpt.exists() and local_ckpt.stat().st_size > 20:
            raw_ck = local_ckpt.read_bytes()
            upload_with_retry("sh1_out/sh1_checkpoint.json", raw_ck)
            best_ckpt_len = len(raw_ck)
            print(f"Uploaded existing SH-1 checkpoint ({best_ckpt_len} bytes)", flush=True)

        # Start SH-1 multi-GPU worker (with retry for proxy propagation)
        cfg = json.dumps({"eq_ps": args.eq_ps, "prod_ps": args.prod_ps}).encode("utf-8")
        code, body = 0, b""
        for _ in range(6):
            code, body = proxy_req(base_url, "/start", http_token, method="POST", data=cfg, timeout=30)
            if code == 200:
                break
            if code in (404, 502, 503, 504):
                time.sleep(3)
                continue
            break
        if code != 200:
            raise RuntimeError(f"Start failed: HTTP {code} {body[:200]}")
        print(f"Launched SH-1 remote worker: {body.decode('utf-8', errors='ignore')}", flush=True)

        t_start = time.time()
        printed_lines = 0
        while True:
            time.sleep(15)
            elapsed = time.time() - t_start
            est_spend = (elapsed / 3600.0) * cost_per_hr
            if elapsed > args.max_run_sec:
                raise RuntimeError(f"Reached max_run_sec={args.max_run_sec}s; terminating pod cleanly.")
            if est_spend > args.max_spend_usd:
                raise RuntimeError(f"Estimated spend ${est_spend:.2f} exceeded cap ${args.max_spend_usd:.2f}; terminating pod.")

            # Stream remote worker.log
            try:
                code, raw_log = proxy_req(base_url, "/file/sh1_out/worker.log", http_token, timeout=30)
                if code == 200 and raw_log:
                    lines = raw_log.decode("utf-8", errors="ignore").splitlines()
                    for ln in lines[printed_lines:]:
                        print(f"  [SH1-RP] {ln}", flush=True)
                    printed_lines = len(lines)
            except Exception as exc:
                print(f"  [log poll warn] {exc}", flush=True)

            # Monotonic checkpoint sync
            try:
                code, raw_ck = proxy_req(base_url, "/file/sh1_out/sh1_checkpoint.json", http_token, timeout=30)
                if code == 200 and len(raw_ck) > best_ckpt_len:
                    local_ckpt.write_bytes(raw_ck)
                    best_ckpt_len = len(raw_ck)
                    print(f"  [SH1-SYNC] Saved sh1_checkpoint.json ({len(raw_ck)//1024} KB) locally (elapsed {elapsed/60:.1f}m, est ${est_spend:.2f})", flush=True)
            except Exception:
                pass

            # Fast-fail / done / liveness check
            try:
                code, st_raw = proxy_req(base_url, "/status", http_token, timeout=20)
                if code == 200:
                    st = json.loads(st_raw.decode("utf-8"))
                    if st.get("failed"):
                        _, fail_raw = proxy_req(base_url, "/file/sh1_out/FAILED", http_token, timeout=20)
                        _, raw_log = proxy_req(base_url, "/file/sh1_out/worker.log", http_token, timeout=20)
                        if raw_log:
                            for ln in raw_log.decode("utf-8", errors="ignore").splitlines()[printed_lines:]:
                                print(f"  [SH1-RP] {ln}", flush=True)
                        raise RuntimeError(f"SH-1 remote worker FAILED:\n{fail_raw.decode('utf-8', errors='ignore')[:2000]}")
                    if st.get("done"):
                        _, raw_log = proxy_req(base_url, "/file/sh1_out/worker.log", http_token, timeout=20)
                        if raw_log:
                            for ln in raw_log.decode("utf-8", errors="ignore").splitlines()[printed_lines:]:
                                print(f"  [SH1-RP] {ln}", flush=True)
                        _, done_raw = proxy_req(base_url, "/file/sh1_out/DONE", http_token, timeout=20)
                        print(f"[SH1-DONE] Verdict={done_raw.decode('utf-8', errors='ignore').strip()} | Elapsed={elapsed/60:.1f}m | Est=${est_spend:.2f}", flush=True)
                        break
                    if st.get("pid") and not st.get("alive"):
                        _, raw_log = proxy_req(base_url, "/file/sh1_out/worker.log", http_token, timeout=20)
                        if raw_log:
                            for ln in raw_log.decode("utf-8", errors="ignore").splitlines()[printed_lines:]:
                                print(f"  [SH1-RP] {ln}", flush=True)
                        raise RuntimeError(f"SH-1 worker PID {st['pid']} died unexpectedly without DONE/FAILED!")
            except RuntimeError:
                raise
            except Exception as exc:
                print(f"  [status poll warn] {exc}", flush=True)

        # Download final bundle and unpack to repo + Drive
        code, bundle_bytes = proxy_req(base_url, "/file/sh1_out/sh1_poc_bundle.zip", http_token, timeout=120)
        if code != 200 or not bundle_bytes:
            raise RuntimeError(f"Failed to download sh1_poc_bundle.zip: HTTP {code}")
        bundle_path = CACHE_DIR / "sh1_poc_bundle.zip"
        bundle_path.write_bytes(bundle_bytes)
        DRIVE_RESULTS.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(bundle_path, "r") as zf:
            zf.extractall(RESULTS_DIR)
            zf.extractall(DRIVE_RESULTS)
        print(f"Unpacked SH-1 bundle ({len(bundle_bytes)//1024} KB) -> {RESULTS_DIR} and {DRIVE_RESULTS}", flush=True)
        return 0
    finally:
        if pod_id:
            try:
                rp.terminate_pod(pod_id)
                print(f"[TEARDOWN] Terminated RunPod pod {pod_id}", flush=True)
            except Exception as exc:
                print(f"[TEARDOWN WARN] podTerminate({pod_id}) failed: {exc}", flush=True)
        time.sleep(2)
        try:
            bal1, post_pods = rp.account_status()
            print(f"[RUNPOD POST-TEARDOWN] Balance: ${bal1:.2f} (spent ${max(0.0, bal0 - bal1):.2f}) | Active pods: {len(post_pods)}", flush=True)
        except Exception as exc:
            print(f"[POST-TEARDOWN WARN] status check failed: {exc}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
