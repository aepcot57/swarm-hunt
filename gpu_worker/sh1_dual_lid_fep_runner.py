#!/usr/bin/env python3
"""Pure-HTTPS Colab MCP Orchestrator for SH-1 Dual-Lid Protein-Side Alchemical FEP PoC.

Zero browser / zero reCAPTCHA / zero WebSockets.
Reuses ColabMCP + 5-min execute_code keepalive heartbeat + monotonic checkpoint sync
to data/gpu_work/sh1_cache/ + guaranteed delete_runtime(ONLY_OUR_RUNTIME) in finally:.
Run STRICTLY AFTER P2-P4 finishes and Active assignments == 0.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

# Reuse proven ColabMCP & Jupyter Contents helpers from pde4b_harpoon_colab_runner.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pde4b_harpoon_colab_runner as base  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
ARENA_DIR = REPO / "arenas" / "ptsd_2024"
CACHE_DIR = REPO / "data" / "gpu_work" / "sh1_cache"
RESULTS_DIR = ARENA_DIR / "sh1_dual_lid_fep_results"
DRIVE_RESULTS = Path(r"g:\My Drive\swarm-hunt\sh1_dual_lid_fep_results")
REMOTE_SCRIPT = Path(__file__).resolve().parent / "sh1_dual_lid_fep_remote.py"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-order", default="A100:SHAPE_STANDARD,L4:SHAPE_STANDARD,T4:SHAPE_HIGHMEM,T4:SHAPE_STANDARD")
    ap.add_argument("--max-active-to-start", type=int, default=0)
    ap.add_argument("--max-run-sec", type=int, default=21600)
    ap.add_argument("--eq-ps", type=float, default=40.0)
    ap.add_argument("--prod-ps", type=float, default=200.0)
    args = ap.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    panel_path = ARENA_DIR / "sh1_dual_lid_poc_panel_v1.json"
    if not panel_path.exists():
        raise FileNotFoundError(f"Missing signed SH-1 panel: {panel_path}")

    cu, active = base.check_colab_usage()
    print(f"[SH1 PRE-FLIGHT] Colab Pro+ balance: {cu:.2f} CU (floor 500.0) | Active assignments: {active}", flush=True)
    if cu < 500.0:
        raise RuntimeError(f"Refusing to run below 500 CU floor (current={cu:.2f})")
    if active > args.max_active_to_start:
        raise RuntimeError(f"Refusing to start while Active assignments ({active}) > {args.max_active_to_start}")

    mcp = base.ColabMCP()
    pre_existing = {rt.get("name") for rt in (mcp.call("list_runtimes").get("runtimes") or []) if isinstance(rt, dict)}
    print(f"[SH1 PRE-FLIGHT] Pre-existing runtimes snapshot (NEVER touched): {sorted(pre_existing)}", flush=True)

    our_runtime: str | None = None
    try:
        # Provision GPU runtime from probe order
        conn_url = token = None
        for spec in [s.strip() for s in args.probe_order.split(",") if s.strip()]:
            acc, shape = spec.split(":", 1)
            print(f"Provisioning Colab GPU runtime: {acc} ({shape})...", flush=True)
            try:
                resp = mcp.call("create_runtime", {
                    "runtime": {"runtimeSpecKey": {"variant": "VARIANT_GPU", "accelerator": acc, "shape": shape}}
                })
                our_runtime = resp["name"]
                conn_url = resp["connectionInfo"]["url"]
                token = resp["connectionInfo"]["token"]
                print(f"Allocated {our_runtime} ({acc} / {shape})", flush=True)
                break
            except Exception as exc:
                print(f"  {acc}/{shape} unavailable: {exc}", flush=True)
                time.sleep(5)
        if not our_runtime or not conn_url or not token:
            raise RuntimeError("Could not provision any Colab GPU runtime for SH-1")

        sess = mcp.call("create_session", {"parent": our_runtime, "sessionId": "sh1-fep"})
        sess_name = sess["name"]
        print(f"Created session: {sess_name}", flush=True)

        # Upload script, signed panel, and any existing checkpoint
        base.contents_mkdir(conn_url, token, "/content/sh1_gpu")
        base.contents_mkdir(conn_url, token, "/content/sh1_out")
        base.contents_put(conn_url, token, "/content/sh1_gpu/sh1_dual_lid_fep_remote.py", REMOTE_SCRIPT.read_bytes())
        base.contents_put(conn_url, token, "/content/sh1_gpu/sh1_dual_lid_poc_panel_v1.json", panel_path.read_bytes())

        local_ckpt = CACHE_DIR / "sh1_checkpoint.json"
        if local_ckpt.exists() and local_ckpt.stat().st_size > 20:
            base.contents_put(conn_url, token, "/content/sh1_out/sh1_checkpoint.json", local_ckpt.read_bytes())
            print(f"Uploaded existing SH-1 checkpoint ({local_ckpt.stat().st_size} bytes)", flush=True)

        # Launch remote worker cleanly in background
        launch_code = (
            "import os, subprocess\n"
            "env = os.environ.copy()\n"
            f"env['SH1_EQ_PS'] = '{args.eq_ps}'\n"
            f"env['SH1_PROD_PS'] = '{args.prod_ps}'\n"
            "logf = open('/content/sh1_out/worker.log', 'w')\n"
            "p = subprocess.Popen(['python3', '-u', '/content/sh1_gpu/sh1_dual_lid_fep_remote.py'], "
            "env=env, stdout=logf, stderr=subprocess.STDOUT)\n"
            "open('/content/sh1_out/worker.pid', 'w').write(str(p.pid))\n"
            "print(f'LAUNCHED_SH1_PID={p.pid}')\n"
        )
        lres = mcp.call("execute_code", {"name": sess_name, "code": launch_code})
        print(f"Launch response: {json.dumps(lres)}", flush=True)

        # Stream logs, sync monotonic checkpoint, and keep Colab kernel alive with 5-min heartbeat
        t_start = time.time()
        last_hb = t_start
        printed_lines = 0
        best_ckpt_len = local_ckpt.stat().st_size if local_ckpt.exists() else 0

        while True:
            time.sleep(25)
            elapsed = time.time() - t_start
            if elapsed > args.max_run_sec:
                print(f"[TIMEOUT] Reached max_run_sec={args.max_run_sec}s; checkpoints synced locally.", flush=True)
                break

            # 5-min execute_code keepalive heartbeat
            if time.time() - last_hb >= 300:
                try:
                    hb = mcp.call("execute_code", {"name": sess_name, "code": "import os; print('HB_OK', os.path.exists('/content/sh1_out/DONE'))"})
                    last_hb = time.time()
                except Exception as exc:
                    print(f"  [HB warn] {exc}", flush=True)

            # Stream remote worker.log
            raw_log = base.contents_get(conn_url, token, "/content/sh1_out/worker.log")
            if raw_log:
                lines = raw_log.decode("utf-8", errors="ignore").splitlines()
                for ln in lines[printed_lines:]:
                    print(f"  [SH1-REMOTE] {ln}", flush=True)
                printed_lines = len(lines)

            # Monotonic checkpoint sync down
            raw_ck = base.contents_get(conn_url, token, "/content/sh1_out/sh1_checkpoint.json")
            if raw_ck and len(raw_ck) > best_ckpt_len:
                local_ckpt.write_bytes(raw_ck)
                best_ckpt_len = len(raw_ck)

            # Check DONE marker
            done_raw = base.contents_get(conn_url, token, "/content/sh1_out/DONE")
            if done_raw is not None:
                print(f"[SH1-DONE] Remote worker finished: {done_raw.decode('utf-8', errors='ignore').strip()}", flush=True)
                break

            # Check dead VM / exited PID
            pid_check = mcp.call("execute_code", {
                "name": sess_name,
                "code": (
                    "import os, pathlib\n"
                    "pid = int(pathlib.Path('/content/sh1_out/worker.pid').read_text().strip())\n"
                    "alive = os.path.exists(f'/proc/{pid}')\n"
                    "print('ALIVE' if alive else 'DEAD')\n"
                ),
            })
            if "DEAD" in str(pid_check) and base.contents_get(conn_url, token, "/content/sh1_out/DONE") is None:
                # Flush tail of log
                raw_log = base.contents_get(conn_url, token, "/content/sh1_out/worker.log")
                if raw_log:
                    for ln in raw_log.decode("utf-8", errors="ignore").splitlines()[printed_lines:]:
                        print(f"  [SH1-REMOTE] {ln}", flush=True)
                raise RuntimeError("SH-1 remote worker exited without writing DONE marker!")

        # Download final bundle and unpack into repo + Drive
        bundle_bytes = base.contents_get(conn_url, token, "/content/sh1_out/sh1_poc_bundle.zip")
        if bundle_bytes:
            bundle_path = CACHE_DIR / "sh1_poc_bundle.zip"
            bundle_path.write_bytes(bundle_bytes)
            DRIVE_RESULTS.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(bundle_path, "r") as zf:
                zf.extractall(RESULTS_DIR)
                zf.extractall(DRIVE_RESULTS)
            print(f"Unpacked SH-1 bundle ({len(bundle_bytes)} bytes) -> {RESULTS_DIR} and {DRIVE_RESULTS}", flush=True)
        return 0
    finally:
        if our_runtime and our_runtime not in pre_existing:
            try:
                mcp.call("delete_runtime", {"name": our_runtime})
                print(f"[TEARDOWN] Deleted our runtime: {our_runtime}", flush=True)
            except Exception as exc:
                print(f"[TEARDOWN WARN] delete_runtime failed: {exc}", flush=True)
        cu_end, active_end = base.check_colab_usage()
        print(f"[POST-TEARDOWN] Colab Pro+ balance: {cu_end:.2f} CU | Active assignments: {active_end}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
