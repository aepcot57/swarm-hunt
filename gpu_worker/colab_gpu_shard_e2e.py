"""Pure-HTTPS Google Colab MCP E2E Verifier for Swarm Hunt Blinded GPU Shards.

Safety guarantees:
  - Checks Colab Pro+ CU balance > 500.0 CU before and after run.
  - Snapshots pre-existing Colab runtimes and NEVER touches any runtime it did not create.
  - Uploads ONLY the public blinded shard JSON (zero control/decoy secrets!).
  - Guarantees delete_runtime(ONLY_OUR_RUNTIME_NAME) in finally:.
  - After downloading real Colab CUDA GNINA results, verifies full Ed25519 registration,
    signed GPU_SHARD lease, real broker unblinding & Gate-0 honeypot pass, idempotent replay,
    and adversarial 422 rejections against an isolated sandbox copy of ptsd_2024 (zero prod mutation).
"""

from __future__ import annotations

import base64
import importlib.util
import json
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests
from colab_cli.auth import get_credentials
from colab_cli.common import state

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

MCP_ENDPOINT = "https://colaboratory.googleapis.com/mcp"
QUOTA_PROJECT = "gen-lang-client-0356825843"
COLAB_EXE = r"C:\Users\steph\.colab-cli-venv\Scripts\colab.exe"
CU_FLOOR = 500.0
ARENA_DIR = REPO_ROOT / "arenas" / "ptsd_2024"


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
                if attempt + 1 < retries and any(k in txt.upper() for k in ("DEADLINE", "UNAVAILABLE", "INTERNAL", "RATE_LIMIT", "429")):
                    time.sleep(10 * (attempt + 1))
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


def contents_mkdir(conn_url: str, token: str, remote_path: str) -> None:
    quoted = quote(remote_path.strip("/"), safe="/")
    resp = requests.put(
        f"{conn_url.rstrip('/')}/api/contents/{quoted}",
        params={"authuser": "0", "colab-runtime-proxy-token": token},
        headers={"X-Colab-Client-Agent": "colab-cli", "X-Colab-Runtime-Proxy-Token": token},
        json={"type": "directory"},
        timeout=(30, 90),
    )
    resp.raise_for_status()


def contents_put(conn_url: str, token: str, remote_path: str, raw_bytes: bytes) -> None:
    quoted = quote(remote_path.strip("/"), safe="/")
    resp = requests.put(
        f"{conn_url.rstrip('/')}/api/contents/{quoted}",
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


def contents_get(conn_url: str, token: str, remote_path: str) -> bytes | None:
    quoted = quote(remote_path.strip("/"), safe="/")
    resp = requests.get(
        f"{conn_url.rstrip('/')}/api/contents/{quoted}",
        params={"content": "1", "authuser": "0", "colab-runtime-proxy-token": token},
        headers={"X-Colab-Client-Agent": "colab-cli", "X-Colab-Runtime-Proxy-Token": token},
        timeout=(30, 120),
    )
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    d = resp.json()
    if d.get("format") == "base64":
        return base64.b64decode(d["content"])
    return str(d.get("content", "")).encode("utf-8")


def _http_json(method: str, url: str, body: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> tuple[int, dict[str, Any]]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Accept": "application/json"}
    if data is not None:
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with opener.open(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def verify_real_colab_result_against_sandbox_broker(
    *,
    shard_id: str,
    colab_result: dict[str, Any],
    downloaded_sdf: Path,
) -> dict[str, Any]:
    """Run full Ed25519 register -> GPU_SHARD lease -> real broker unblind + negative honeypot checks on sandbox."""
    from crosscheck_core.signing import generate_ed25519_keypair, sign_canonical_payload
    from swarm_hunt.gpu_broker import load_gpu_shard_secret
    from swarm_hunt.server import (
        LEASE_SIGNATURE_DOMAIN,
        REGISTER_SIGNATURE_DOMAIN,
        attest_owner,
        create_live_server,
        mint_registration_token,
    )

    spec = importlib.util.spec_from_file_location("run_screening_job", REPO_ROOT / "gpu_worker" / "run_screening_job.py")
    assert spec and spec.loader
    worker_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker_mod)

    # 1. Confirm local run_screening_job._parse_gnina_sdf_scores parses the real Colab GNINA SDF identically
    local_parsed = worker_mod._parse_gnina_sdf_scores(downloaded_sdf)
    assert len(local_parsed) == colab_result["scored_count"], (
        f"Local parser count {len(local_parsed)} != Colab count {colab_result['scored_count']}"
    )
    assert local_parsed == colab_result["ligand_scores"], "Local _parse_gnina_sdf_scores mismatch with Colab parser"

    with tempfile.TemporaryDirectory() as td:
        sb_root = Path(td)
        sb_arena = sb_root / "arenas" / "ptsd_2024"
        sb_arena.mkdir(parents=True)
        (sb_root / "site" / "data").mkdir(parents=True)
        for fn in (
            "gpu_shards.json",
            "cns_repurposing_library_v1.smi",
            "cns_repurposing_library_v1.json",
            "agent_registry.json",
            "tribunal_queue.json",
            "direction_evidence.json",
        ):
            src = ARENA_DIR / fn
            if src.exists():
                shutil.copy2(src, sb_arena / fn)
        (sb_arena / "broker_private").mkdir(parents=True, exist_ok=True)
        shutil.copy2(ARENA_DIR / "broker_private" / "gpu_shard_keys.json", sb_arena / "broker_private" / "gpu_shard_keys.json")

        attest_owner(
            sb_arena,
            owner_id="colab-gpu-e2e",
            attested_model_family="cuda_gnina_v1",
            vetted_by="stephen",
            method="direct_colab_e2e",
        )
        tok = mint_registration_token(sb_arena, owner_id="colab-gpu-e2e", agent_id="colab-cuda-1", max_uses=1)["token"]
        httpd, _state = create_live_server(
            root=sb_root,
            arena_id="ptsd_2024",
            host="127.0.0.1",
            port=0,
            require_registration_token=True,
            verify_live_apis=False,
            rate_limit_enabled=True,
        )
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        thr = threading.Thread(target=httpd.serve_forever, daemon=True)
        thr.start()
        try:
            # Schema check
            c_sc, r_sc = _http_json("GET", f"{base}/api/v1/schema/GPU_SHARD")
            assert c_sc == 200 and r_sc.get("scoring_metric") == "CNNaffinity", (c_sc, r_sc)

            # Register Ed25519 GPU worker
            seed_hex, pub_hex = generate_ed25519_keypair()
            reg_msg = {
                "arena_id": "ptsd_2024",
                "aud": "arena:ptsd_2024",
                "owner_id": "colab-gpu-e2e",
                "agent_id": "colab-cuda-1",
                "model_family": "cuda_gnina_v1",
                "pubkey_hex": pub_hex,
                "iat": int(time.time()),
                "nonce": secrets.token_hex(16),
            }
            reg_sig = sign_canonical_payload(seed_hex, reg_msg, domain=REGISTER_SIGNATURE_DOMAIN)
            c_reg, r_reg = _http_json(
                "POST",
                f"{base}/api/v1/agents/register",
                {**reg_msg, "registration_signature": reg_sig},
                headers={"Authorization": f"Bearer {tok}"},
            )
            assert c_reg == 201, (c_reg, r_reg)

            # Signed POST /api/v1/tasks/next for GPU_SHARD (gene=GRM8)
            from swarm_hunt.server import build_lease_claim

            ts_now = int(time.time())
            nonce_ls = secrets.token_hex(16)
            lease_claim = build_lease_claim(
                arena_id="ptsd_2024",
                agent_id="colab-cuda-1",
                ts=ts_now,
                nonce=nonce_ls,
                task_type="GPU_SHARD",
                gene="GRM8",
                method="POST",
                path="/api/v1/tasks/next",
            )
            lease_sig = sign_canonical_payload(seed_hex, lease_claim, domain=LEASE_SIGNATURE_DOMAIN)
            c_ls, r_ls = _http_json(
                "POST",
                f"{base}/api/v1/tasks/next",
                {
                    "agent_id": "colab-cuda-1",
                    "task_type": "GPU_SHARD",
                    "gene": "GRM8",
                    "ts": ts_now,
                    "nonce": nonce_ls,
                    "lease_signature": lease_sig,
                },
            )
            assert c_ls == 200 and r_ls["task"]["shard_id"] == shard_id, (c_ls, r_ls)
            assert r_ls["task"]["receptor_spec"]["preferred_pdb_id"] == "9MB9"
            assert r_ls["artifact_schema"]["scoring_metric"] == "CNNaffinity"
            lv = int(r_ls["lease"]["lease_version"])

            # Load secret ONLY for verification reporting & negative honeypot test
            secret = load_gpu_shard_secret(sb_arena, shard_id)
            assert secret is not None
            ctrl_oid = secret["control_opaque_id"]
            decoy_oids = secret["decoy_opaque_ids"]
            ctrl_score = local_parsed[ctrl_oid]
            decoy_scores = {d: local_parsed[d] for d in decoy_oids}
            margin = round(ctrl_score - max(decoy_scores.values()), 4)

            # Negative check 1: promoting a hidden physical decoy MUST fail 422 with zero persistence
            bad_decoy_art = {
                "shard_id": shard_id,
                "gene": colab_result["gene"],
                "library_sha256": colab_result["library_sha256"],
                "scoring_metric": "CNNaffinity",
                "ligand_scores": local_parsed,
                "top_ranked_opaque_ids": colab_result["top_ranked_opaque_ids"],
                "promoted_hits": [
                    {"opaque_id": decoy_oids[0], "boltz2_iptm": 0.85, "ligand_strain_kcal": 1.2, "md_rmsd_angstrom": 1.1}
                ],
            }
            bad_path = worker_mod.seal_gpu_result(
                job_id=shard_id,
                owner_id="colab-gpu-e2e",
                agent_id="colab-cuda-1",
                artifact=bad_decoy_art,
                out_path=sb_root / "bad_decoy.env.json",
                lease_version=lv,
                seed_hex=seed_hex,
            )
            c_bad, r_bad = _http_json(
                "POST",
                f"{base}/api/v1/submissions/gpu-shard",
                {"envelope": json.loads(bad_path.read_text(encoding="utf-8")), "gpu_stack": "gnina_v1.3.3_cuda"},
            )
            assert c_bad == 422 and not r_bad["accepted"], (c_bad, r_bad)
            assert not (sb_arena / "gpu_submissions.json").exists(), "Failed GPU decoy promotion persisted!"

            # Positive check: submit REAL Colab CUDA GNINA result on the SAME intact lease!
            good_art = {
                "shard_id": shard_id,
                "gene": colab_result["gene"],
                "uniprot": colab_result["uniprot"],
                "library_sha256": colab_result["library_sha256"],
                "scoring_metric": "CNNaffinity",
                "ligand_scores": local_parsed,
                "top_ranked_opaque_ids": colab_result["top_ranked_opaque_ids"],
                "promoted_hits": [],
                "host_gpus": [colab_result["environment"]["gpu"]],
            }
            good_path = worker_mod.seal_gpu_result(
                job_id=shard_id,
                owner_id="colab-gpu-e2e",
                agent_id="colab-cuda-1",
                artifact=good_art,
                out_path=sb_root / "good_real.env.json",
                lease_version=lv,
                seed_hex=seed_hex,
            )
            good_env = json.loads(good_path.read_text(encoding="utf-8"))
            c_ok, r_ok = _http_json(
                "POST",
                f"{base}/api/v1/submissions/gpu-shard",
                {"envelope": good_env, "gpu_stack": "gnina_v1.3.3_cuda"},
            )
            assert c_ok == 200 and r_ok["accepted"] and r_ok["verifier_passed"], (c_ok, r_ok)

            # Idempotent replay check
            c_rep, r_rep = _http_json(
                "POST",
                f"{base}/api/v1/submissions/gpu-shard",
                {"envelope": good_env, "gpu_stack": "gnina_v1.3.3_cuda"},
            )
            assert c_rep == 200 and r_rep.get("already_submitted") is True, (c_rep, r_rep)

            # Resolve top-5 unblinded library IDs for reporting
            o2r = secret["opaque_to_real"]
            top5_unblinded = [
                {
                    "opaque_id": oid,
                    "real_id": o2r.get(oid, oid),
                    **colab_result["ligand_details"].get(oid, {}),
                }
                for oid in colab_result["top_ranked_opaque_ids"]
            ]

            return {
                "sandbox_e2e_passed": True,
                "shard_id": shard_id,
                "local_sdf_parser_matched_colab": True,
                "scored_ligands": len(local_parsed),
                "gate0_unblinded": {
                    "control_opaque_id": ctrl_oid,
                    "control_real_id": secret["control_real_id"],
                    "control_name": secret["control_name"],
                    "control_cnn_affinity": ctrl_score,
                    "control_details": colab_result["ligand_details"].get(ctrl_oid),
                    "decoy_cnn_affinities": decoy_scores,
                    "decoy_real_ids": {d: o2r.get(d) for d in decoy_oids},
                    "margin_over_max_decoy": margin,
                    "passed_gate0": margin > 0.05,
                },
                "negative_decoy_promotion_http": c_bad,
                "positive_real_submit_http": c_ok,
                "idempotent_replay_http": c_rep,
                "hit_digest": r_ok["result"]["hit_digest"],
                "top5_unblinded": top5_unblinded,
            }
        finally:
            httpd.shutdown()
            httpd.server_close()


def main() -> None:
    out_dir = Path(r"C:\Users\steph\.gemini\antigravity\brain\49b808ca-2f3f-4165-acf5-a0fe883158b7\scratch\colab_gpu_shard_test")
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_id = "ptsd_2024:gpu:GRM8:shard-01"

    cu_before = check_cu_balance("PRE-FLIGHT")
    mcp = ColabMCP()

    pre_rts = mcp.call("list_runtimes", {}, timeout=60).get("runtimes") or []
    pre_names = {r["name"] for r in pre_rts if isinstance(r, dict) and r.get("name")}
    print(f"Pre-existing runtimes (STRICTLY UNTOUCHED): {sorted(pre_names)}", flush=True)

    our_runtime_name: str | None = None
    try:
        # Probe fast, cost-efficient GPUs first (T4/L4 dock 53 ligands in ~60-90s at <0.15 CU total!)
        probe_order = [
            ("L4", "SHAPE_STANDARD"),
            ("T4", "SHAPE_STANDARD"),
            ("T4", "SHAPE_HIGHMEM"),
            ("A100", "SHAPE_STANDARD"),
            ("A100", "SHAPE_HIGHMEM"),
        ]
        allocated_spec = ""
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
                our_runtime_name = rt["name"]
                allocated_spec = f"{accel}/{shape}"
                print(f"Allocated ONLY our dedicated runtime: {our_runtime_name} ({allocated_spec})", flush=True)
                break
            except Exception as exc:
                print(f"  {accel}/{shape} unavailable: {exc}", flush=True)
        if not our_runtime_name:
            raise RuntimeError("Could not provision any dedicated Colab GPU runtime")

        sess = mcp.call("create_session", {"parent": our_runtime_name, "sessionId": "swarm-hunt-shard-e2e"}, timeout=90)
        session_name = sess["name"]
        ci = mcp.call("get_runtime", {"name": our_runtime_name})["connectionInfo"]
        conn_url, token = ci["url"], ci["token"]

        contents_mkdir(conn_url, token, "/content/shard_work")
        contents_mkdir(conn_url, token, "/content/shard_out")

        # Extract ONLY the public blinded shard JSON (zero broker_private secrets!)
        shards_doc = json.loads((ARENA_DIR / "gpu_shards.json").read_text(encoding="utf-8"))
        shard_spec = next(s for s in shards_doc["shards"] if s["shard_id"] == shard_id)
        public_shard_payload = {
            **shard_spec,
            "_funnel_base_url": "https://desktop-63cv2q0.tailec5389.ts.net:8443",
        }
        contents_put(
            conn_url,
            token,
            "/content/shard_work/blinded_shard.json",
            json.dumps(public_shard_payload, indent=2).encode("utf-8"),
        )
        worker_src = (REPO_ROOT / "gpu_worker" / "remote_shard_worker.py").read_bytes()
        contents_put(conn_url, token, "/content/shard_work/remote_shard_worker.py", worker_src)
        print(f"Uploaded blinded {shard_id} ({len(shard_spec['blinded_ligands'])} opaque ligands) + remote_shard_worker.py", flush=True)

        # Single execute_code call launches worker in background (immune to RPC timeouts)
        launch_code = (
            "import subprocess, sys\n"
            "fh = open('/content/shard_out/worker.log', 'w')\n"
            "p = subprocess.Popen([sys.executable, '-u', '/content/shard_work/remote_shard_worker.py'], stdout=fh, stderr=subprocess.STDOUT)\n"
            "print('LAUNCHED_PID', p.pid)\n"
        )
        exec_res = mcp.call(
            "execute_code",
            {"session": session_name, "executionId": str(uuid.uuid4()), "code": launch_code},
            timeout=90,
            retries=3,
        )
        print(f"Remote launch response: {json.dumps(exec_res)[:250]}", flush=True)

        # Poll status.json & worker.log over pure HTTPS Jupyter Contents API
        deadline = time.time() + 900
        last_log_len = 0
        final_status: dict[str, Any] = {}
        while time.time() < deadline:
            time.sleep(12)
            log_bytes = contents_get(conn_url, token, "/content/shard_out/worker.log")
            if log_bytes and len(log_bytes) > last_log_len:
                chunk = log_bytes[last_log_len:].decode("utf-8", errors="replace")
                print(chunk, end="", flush=True)
                last_log_len = len(log_bytes)
            st_bytes = contents_get(conn_url, token, "/content/shard_out/status.json")
            if st_bytes:
                final_status = json.loads(st_bytes.decode("utf-8"))
                if final_status.get("state") in ("DONE", "FAILED"):
                    break
        if final_status.get("state") != "DONE":
            raise RuntimeError(f"Colab remote shard worker did not complete cleanly: {final_status}")

        res_bytes = contents_get(conn_url, token, "/content/shard_out/shard_result.json")
        sdf_bytes = contents_get(conn_url, token, "/content/shard_out/gnina_out.sdf")
        assert res_bytes and sdf_bytes, "Missing shard_result.json or gnina_out.sdf on Colab"
        (out_dir / "shard_result.json").write_bytes(res_bytes)
        (out_dir / "gnina_out.sdf").write_bytes(sdf_bytes)
        colab_result = json.loads(res_bytes.decode("utf-8"))
        print(
            f"\nDownloaded real Colab CUDA GPU results: {colab_result['scored_count']} scored ligands "
            f"(dock_runtime={colab_result['dock_runtime_s']}s, gpu={colab_result['environment']['gpu']})",
            flush=True,
        )
    finally:
        if our_runtime_name and our_runtime_name not in pre_names:
            print(f"Tearing down ONLY our dedicated runtime: {our_runtime_name}...", flush=True)
            try:
                mcp.call("delete_runtime", {"name": our_runtime_name}, timeout=90)
                print(f"Deleted {our_runtime_name} cleanly.", flush=True)
            except Exception as exc:
                print(f"WARNING: delete_runtime error: {exc}", flush=True)
        post_rts = mcp.call("list_runtimes", {}, timeout=60).get("runtimes") or []
        post_names = {r["name"] for r in post_rts if isinstance(r, dict) and r.get("name")}
        print(f"Post-teardown runtimes: {sorted(post_names)} (matches pre-existing: {post_names == pre_names})", flush=True)
        cu_after = check_cu_balance("POST-FLIGHT")
        print(f"Net Colab CU spent: {cu_before - cu_after:.3f} CU", flush=True)

    # Now verify the REAL downloaded Colab CUDA GNINA output end-to-end against an isolated sandbox broker!
    broker_report = verify_real_colab_result_against_sandbox_broker(
        shard_id=shard_id,
        colab_result=colab_result,
        downloaded_sdf=out_dir / "gnina_out.sdf",
    )
    summary = {
        "colab_allocated_spec": allocated_spec,
        "colab_environment": colab_result["environment"],
        "colab_funnel_check": colab_result["funnel_check"],
        "colab_dock_runtime_s": colab_result["dock_runtime_s"],
        "colab_total_runtime_s": colab_result["total_runtime_s"],
        "cu_before": cu_before,
        "cu_after": cu_after,
        "cu_spent": round(cu_before - cu_after, 3),
        "broker_e2e_verification": broker_report,
    }
    (out_dir / "e2e_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== COLAB GPU SHARD E2E SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
