#!/usr/bin/env python3
"""Pure-HTTPS Colab MCP Orchestrator for SH-1 Dual-Lid Protein-Side Alchemical FEP PoC.

Zero browser / zero reCAPTCHA / zero WebSockets.
Reuses ColabMCP + 5-min execute_code keepalive heartbeat + 45-min proxy JWT refresh
+ monotonic checkpoint sync to data/gpu_work/sh1_cache/
+ guaranteed delete_runtime(ONLY_OUR_RUNTIME) in finally:.
Run STRICTLY AFTER P1-P4 finishes and Active assignments == 0.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
import zipfile
from pathlib import Path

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
    ap.add_argument(
        "--probe-order",
        default="G4:SHAPE_STANDARD,H100:SHAPE_STANDARD,A100:SHAPE_HIGHMEM,A100:SHAPE_STANDARD,L4:SHAPE_STANDARD,T4:SHAPE_HIGHMEM",
    )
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

    cu, active = base.check_cu_and_active("SH1-PRE-FLIGHT")
    if cu < 500.0:
        raise RuntimeError(f"Refusing to run below 500 CU floor (current={cu:.2f})")
    if active > args.max_active_to_start:
        raise RuntimeError(f"Refusing to start while Active assignments ({active}) > {args.max_active_to_start}")

    mcp = base.ColabMCP()
    pre_existing = {
        rt.get("name")
        for rt in (mcp.call("list_runtimes", {}).get("runtimes") or [])
        if isinstance(rt, dict) and rt.get("name")
    }
    print(f"[SH1 PRE-FLIGHT] Pre-existing runtimes snapshot (NEVER touched): {sorted(pre_existing)}", flush=True)

    our_runtime: str | None = None
    try:
        probe_list = [tuple(s.strip().split(":", 1)) for s in args.probe_order.split(",") if ":" in s]
        for idx_p, (acc, shape) in enumerate(probe_list):
            if idx_p > 0:
                time.sleep(5)
            print(f"Provisioning Colab GPU runtime: {acc} ({shape})...", flush=True)
            try:
                resp = mcp.call(
                    "create_runtime",
                    {
                        "requestId": str(uuid.uuid4()),
                        "runtime": {"runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": acc, "shape": shape}},
                    },
                    timeout=240,
                    retries=1,
                )
                our_runtime = resp["name"]
                print(f"Allocated runtime: {our_runtime} ({acc} / {shape})", flush=True)
                break
            except Exception as exc:
                print(f"  {acc}/{shape} unavailable: {exc}", flush=True)
        if not our_runtime:
            raise RuntimeError("Could not provision any Colab GPU runtime for SH-1")

        sess = mcp.call("create_session", {"parent": our_runtime, "sessionId": "sh1-fep"}, timeout=90)
        sess_name = sess["name"]
        print(f"Created session: {sess_name}", flush=True)

        def _get_conn() -> tuple[str, str]:
            ci = mcp.call("get_runtime", {"name": our_runtime})["connectionInfo"]
            return ci["url"], ci["token"]

        conn_url, token = _get_conn()
        token_fetched_at = time.time()

        base.contents_mkdir(conn_url, token, "/content/sh1_gpu")
        base.contents_mkdir(conn_url, token, "/content/sh1_out")
        base.contents_put(conn_url, token, "/content/sh1_gpu/sh1_dual_lid_fep_remote.py", REMOTE_SCRIPT.read_bytes())
        base.contents_put(conn_url, token, "/content/sh1_gpu/sh1_dual_lid_poc_panel_v1.json", panel_path.read_bytes())

        local_ckpt = CACHE_DIR / "sh1_checkpoint.json"
        if local_ckpt.exists() and local_ckpt.stat().st_size > 20:
            base.contents_put(conn_url, token, "/content/sh1_out/sh1_checkpoint.json", local_ckpt.read_bytes())
            print(f"Uploaded existing SH-1 checkpoint ({local_ckpt.stat().st_size} bytes)", flush=True)

        launch_code = (
            "import os, subprocess\n"
            "env = dict(os.environ)\n"
            f"env['SH1_EQ_PS'] = '{args.eq_ps}'\n"
            f"env['SH1_PROD_PS'] = '{args.prod_ps}'\n"
            "logf = open('/content/sh1_out/worker.log', 'w', encoding='utf-8', buffering=1)\n"
            "p = subprocess.Popen(['python3', '-u', '/content/sh1_gpu/sh1_dual_lid_fep_remote.py'], "
            "env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)\n"
            "open('/content/sh1_out/worker.pid', 'w').write(str(p.pid))\n"
            "print(f'LAUNCHED_SH1_PID={p.pid}')\n"
        )
        lres = mcp.call("execute_code", {"session": sess_name, "code": launch_code, "executionId": str(uuid.uuid4())}, timeout=90)
        print(f"Launch response: {json.dumps(lres)[:300]}", flush=True)

        t_start = time.time()
        last_hb = t_start
        last_cu_check = t_start
        printed_lines = 0
        best_ckpt_len = local_ckpt.stat().st_size if local_ckpt.exists() else 0

        while True:
            time.sleep(25)
            elapsed = time.time() - t_start
            if elapsed > args.max_run_sec:
                print(f"[TIMEOUT] Reached max_run_sec={args.max_run_sec}s; checkpoints synced locally.", flush=True)
                break

            # Refresh 1-hour Jupyter proxy JWT every 40 min
            if time.time() - token_fetched_at >= 2400:
                conn_url, token = _get_conn()
                token_fetched_at = time.time()

            # 5-min execute_code keepalive heartbeat + PID liveness check
            if time.time() - last_hb >= 300:
                try:
                    hb = mcp.call(
                        "execute_code",
                        {
                            "session": sess_name,
                            "code": (
                                "import os, pathlib\n"
                                "pid = int(pathlib.Path('/content/sh1_out/worker.pid').read_text().strip())\n"
                                "st_p = pathlib.Path(f'/proc/{pid}/status')\n"
                                "alive = st_p.exists() and ('State:\\tZ' not in st_p.read_text(errors='ignore'))\n"
                                "print('HB', 'ALIVE' if alive else 'DEAD', os.path.exists('/content/sh1_out/DONE'))\n"
                            ),
                            "executionId": str(uuid.uuid4()),
                        },
                        timeout=60,
                        retries=2,
                    )
                    last_hb = time.time()
                    if "DEAD" in str(hb) and base.contents_get(conn_url, token, "/content/sh1_out/DONE") is None:
                        raw_log = base.contents_get(conn_url, token, "/content/sh1_out/worker.log")
                        if raw_log:
                            for ln in raw_log.decode("utf-8", errors="ignore").splitlines()[printed_lines:]:
                                print(f"  [SH1-REMOTE] {ln}", flush=True)
                        raise RuntimeError(f"SH-1 remote worker exited unexpectedly without DONE marker: {hb}")
                except RuntimeError:
                    raise
                except Exception as exc:
                    print(f"  [HB warn] {exc}", flush=True)

            # Mid-run CU check every 30 min
            if time.time() - last_cu_check >= 1800:
                cu_now, _ = base.check_cu_and_active("SH1-MID-RUN")
                last_cu_check = time.time()
                if cu_now < 500.0:
                    raise RuntimeError(f"Aborted: CU balance {cu_now:.2f} below 500 CU safety floor")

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
                print(f"  [SH1-SYNC] Saved sh1_checkpoint.json ({len(raw_ck)//1024} KB) locally!", flush=True)

            # Check FAILED marker immediately (zero wasted GPU minutes on remote crash!)
            fail_raw = base.contents_get(conn_url, token, "/content/sh1_out/FAILED")
            if fail_raw is not None:
                raw_log = base.contents_get(conn_url, token, "/content/sh1_out/worker.log")
                if raw_log:
                    for ln in raw_log.decode("utf-8", errors="ignore").splitlines()[printed_lines:]:
                        print(f"  [SH1-REMOTE] {ln}", flush=True)
                raise RuntimeError(f"SH-1 remote worker failed fast:\n{fail_raw.decode('utf-8', errors='ignore')[:1500]}")

            # Check DONE marker
            done_raw = base.contents_get(conn_url, token, "/content/sh1_out/DONE")
            if done_raw is not None:
                # Flush any final lines
                raw_log = base.contents_get(conn_url, token, "/content/sh1_out/worker.log")
                if raw_log:
                    for ln in raw_log.decode("utf-8", errors="ignore").splitlines()[printed_lines:]:
                        print(f"  [SH1-REMOTE] {ln}", flush=True)
                print(f"[SH1-DONE] Remote worker finished: {done_raw.decode('utf-8', errors='ignore').strip()}", flush=True)
                break

        # Download final bundle and unpack into repo + Drive
        bundle_bytes = base.contents_get(conn_url, token, "/content/sh1_out/sh1_poc_bundle.zip")
        if bundle_bytes:
            bundle_path = CACHE_DIR / "sh1_poc_bundle.zip"
            bundle_path.write_bytes(bundle_bytes)
            DRIVE_RESULTS.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(bundle_path, "r") as zf:
                zf.extractall(RESULTS_DIR)
                zf.extractall(DRIVE_RESULTS)
            print(f"Unpacked SH-1 bundle ({len(bundle_bytes)//1024} KB) -> {RESULTS_DIR} and {DRIVE_RESULTS}", flush=True)
        return 0
    finally:
        if our_runtime and our_runtime not in pre_existing:
            try:
                mcp.call("delete_runtime", {"name": our_runtime})
                print(f"[TEARDOWN] Deleted ONLY our runtime: {our_runtime}", flush=True)
            except Exception as exc:
                print(f"[TEARDOWN WARN] delete_runtime failed: {exc}", flush=True)
        base.check_cu_and_active("SH1-POST-TEARDOWN")


if __name__ == "__main__":
    raise SystemExit(main())
