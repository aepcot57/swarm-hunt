"""Zero-Dependency External Replicator CLI (`swarmhunt`) for the 2-Minute PDE4B Rung-3 Canary.

Commands:
  swarmhunt keygen     --owner <handle> --agent <gpu-id> [--out swarmhunt.key.json]
  swarmhunt register   --base-url <url> --key <key.json> --model-family <stack> [--token <tok>]
  swarmhunt claim      --canary [--base-url <url>] [--key <key.json>] [--offline] [--out canary_task.json]
  swarmhunt run-canary --task canary_task.json [--engine gnina|vina] [--out canary_result.json]
  swarmhunt submit     --key <key.json> --task canary_task.json --artifact canary_result.json [--base-url <url>] [--out sealed_canary_envelope.json]
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from crosscheck_core.canonical import make_commit_reveal
from crosscheck_core.signing import (
    generate_ed25519_keypair,
    key_id_from_pubkey,
    sign_canonical_payload,
)

from .canary import (
    CANARY_COMPOUNDS,
    get_pde4b_canary_spec,
    verify_pde4b_canary_submission,
)

COMMIT_SIGNATURE_DOMAIN = "swarm-hunt:commit:v1"
REGISTER_SIGNATURE_DOMAIN = "swarm-hunt:register:v1"
LEASE_SIGNATURE_DOMAIN = "swarm-hunt:lease:v1"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _opener(url: str) -> urllib.request.OpenerDirector:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host in LOOPBACK_HOSTS:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def _http_json(
    method: str,
    url: str,
    body: dict[str, Any] | None = None,
    *,
    headers: dict[str, str] | None = None,
    timeout: int = 30,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    hdrs = {"Accept": "application/json"}
    if data is not None:
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with _opener(url).open(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, {"ok": False, "error": raw[:300]}


def _validate_base_url(raw: str) -> str:
    parsed = urllib.parse.urlparse(raw.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid --base-url {raw!r}")
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" and host not in LOOPBACK_HOSTS:
        raise ValueError(f"Refusing cleartext HTTP for non-loopback host {host!r}; use https://")
    return raw.strip().rstrip("/")


def cmd_keygen(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    if out_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite existing key file {out_path} (pass --force to overwrite)")
    seed_hex, pub_hex = generate_ed25519_keypair()
    kid = key_id_from_pubkey(pub_hex)
    doc = {
        "algorithm": "Ed25519-RFC8032",
        "owner_id": args.owner.strip(),
        "agent_id": args.agent.strip(),
        "key_id": kid,
        "pubkey_hex": pub_hex,
        "seed_hex": seed_hex,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    if os.name != "nt":
        try:
            os.chmod(out_path, 0o600)
        except OSError:
            pass
    print(f"Generated Ed25519 keypair -> {out_path}")
    print(f"  owner_id:   {doc['owner_id']}")
    print(f"  agent_id:   {doc['agent_id']}")
    print(f"  key_id:     {kid}")
    print(f"  pubkey_hex: {pub_hex}")
    print("  SECURITY: Keep seed_hex private and NEVER commit this key file.")
    return 0


def cmd_register(args: argparse.Namespace) -> int:
    base = _validate_base_url(args.base_url)
    key_doc = json.loads(Path(args.key).read_text(encoding="utf-8"))
    code_h, health = _http_json("GET", f"{base}/api/v1/health")
    if code_h != 200 or health.get("service") != "swarm-hunt":
        raise RuntimeError(f"Target {base} is not a healthy Swarm Hunt server (HTTP {code_h}: {health})")
    arena_id = str(health["arena_id"])
    claim = {
        "agent_id": str(key_doc["agent_id"]).strip(),
        "arena_id": arena_id,
        "aud": f"arena:{arena_id}",
        "iat": int(time.time()),
        "model_family": args.model_family.strip().lower(),
        "nonce": secrets.token_hex(16),
        "owner_id": str(key_doc["owner_id"]).strip(),
        "pubkey_hex": str(key_doc["pubkey_hex"]).strip().lower(),
    }
    reg_sig = sign_canonical_payload(str(key_doc["seed_hex"]), claim, domain=REGISTER_SIGNATURE_DOMAIN)
    body = {**claim, "registration_signature": reg_sig}
    tok = (args.token or os.environ.get("SWARM_HUNT_REGISTRATION_TOKEN") or "").strip()
    hdrs = {"Authorization": f"Bearer {tok}"} if tok else {}
    code, resp = _http_json("POST", f"{base}/api/v1/agents/register", body, headers=hdrs)
    print(f"HTTP {code}: {json.dumps(resp, indent=2)}")
    return 0 if code in (200, 201) else 1


def cmd_claim(args: argparse.Namespace) -> int:
    if not args.canary and not args.base_url:
        raise ValueError("Pass --canary (or provide --base-url for live task leasing)")
    out_path = Path(args.out)

    if args.offline or not args.base_url:
        spec = get_pde4b_canary_spec(args.arena)
        bundle = {
            "mode": "OFFLINE_CANARY_SPEC",
            "arena_id": args.arena,
            "lease": {
                "task_id": spec["shard_id"],
                "lease_version": 1,
                "mode": "OFFLINE_PR_OR_LOCAL_VERIFY",
            },
            "task": spec,
        }
        out_path.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        print(f"Claimed offline PDE4B canary spec -> {out_path}")
        print(f"  shard_id:           {spec['shard_id']}")
        print(f"  canary_spec_sha256: {spec['canary_spec_sha256']}")
        print("  compounds:          A-33 (61.9x 4B), ROFLUMILAST (1.08x pan), ZATOLMILAST (0.0067x 4D)")
        return 0

    if not args.key:
        raise ValueError("--key is required when claiming from a live --base-url server")
    base = _validate_base_url(args.base_url)
    key_doc = json.loads(Path(args.key).read_text(encoding="utf-8"))
    code_h, health = _http_json("GET", f"{base}/api/v1/health")
    if code_h != 200 or health.get("service") != "swarm-hunt":
        raise RuntimeError(f"Target {base} is not a healthy Swarm Hunt server (HTTP {code_h})")
    arena_id = str(health["arena_id"])
    ts_now = int(time.time())
    nonce = secrets.token_hex(16)
    gene = "PDE4B" if args.canary else (args.gene or "")
    lease_claim = {
        "agent_id": str(key_doc["agent_id"]).strip(),
        "arena_id": arena_id,
        "gene": gene,
        "method": "POST",
        "nonce": nonce,
        "path": "/api/v1/tasks/next",
        "task_type": "GPU_SHARD",
        "ts": ts_now,
    }
    sig = sign_canonical_payload(str(key_doc["seed_hex"]), lease_claim, domain=LEASE_SIGNATURE_DOMAIN)
    req_body: dict[str, Any] = {
        "agent_id": lease_claim["agent_id"],
        "task_type": "GPU_SHARD",
        "gene": gene,
        "ts": ts_now,
        "nonce": nonce,
        "lease_signature": sig,
    }
    if args.canary:
        req_body["canary"] = True
    code, resp = _http_json("POST", f"{base}/api/v1/tasks/next", req_body)
    if code != 200 or not resp.get("task"):
        print(f"HTTP {code}: {json.dumps(resp, indent=2)}")
        return 1
    out_path.write_text(json.dumps(resp, indent=2) + "\n", encoding="utf-8")
    print(f"Leased live PDE4B canary -> {out_path}")
    print(f"  shard_id:      {resp['task']['shard_id']}")
    print(f"  lease_version: {resp['lease']['lease_version']}")
    return 0


def _extract_pdb_with_metals(pdb_path: Path, chain_id: str, lig_res: str, rec_out: Path, lig_out: Path) -> None:
    rec_lines: list[str] = []
    lig_lines: list[str] = []
    for ln in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith("ENDMDL"):
            break
        if len(ln) < 54 or not ln.startswith(("ATOM  ", "HETATM")):
            continue
        if ln[16] not in (" ", "A") or ln[21].strip() != chain_id:
            continue
        rn = ln[17:20].strip().upper()
        if ln.startswith("ATOM  ") or (ln.startswith("HETATM") and rn in ("ZN", "MG")):
            rec_lines.append(ln + "\n")
        elif ln.startswith("HETATM") and rn == lig_res.upper():
            lig_lines.append(ln + "\n")
    rec_out.write_text("".join(rec_lines) + "END\n", encoding="utf-8")
    lig_out.write_text("".join(lig_lines) + "END\n", encoding="utf-8")


def cmd_run_canary(args: argparse.Namespace) -> int:
    """Execute the 2-minute 3-compound PDE4B (4MYQ A) vs PDE4D (4WCU B) physics mini-canary."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    task_doc = json.loads(Path(args.task).read_text(encoding="utf-8"))
    spec = task_doc.get("task") or task_doc
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    gnina_bin = args.gnina_bin or shutil.which("gnina") or "/usr/local/bin/gnina"
    if not Path(gnina_bin).exists():
        raise FileNotFoundError(f"GNINA binary not found at {gnina_bin!r}; install GNINA v1.3.3 or pass --gnina-bin")

    t0 = time.perf_counter()
    # 1. Fetch 4MYQ & 4WCU from RCSB and extract intact CR3 + Zn2+/Mg2+ chains
    for pdb_id, ch, lig in (("4MYQ", "A", "19T"), ("4WCU", "B", "3KQ")):
        p = work_dir / f"{pdb_id}.pdb"
        if not p.exists():
            req = urllib.request.Request(f"https://files.rcsb.org/download/{pdb_id}.pdb", headers={"User-Agent": "swarm-hunt-canary/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                p.write_bytes(r.read())
        _extract_pdb_with_metals(p, ch, lig, work_dir / f"{pdb_id}_{ch}_rec.pdb", work_dir / f"{pdb_id}_{ch}_{lig}.pdb")

    # 2. Build deterministic 3D ETKDGv3 + MMFF94s SDF of the 3 canary ligands
    in_sdf = work_dir / "canary_3ligs.sdf"
    writer = Chem.SDWriter(str(in_sdf))
    for idx, c in enumerate(spec.get("compounds") or CANARY_COMPOUNDS):
        mol = Chem.AddHs(Chem.MolFromSmiles(c["smiles"]))
        params = AllChem.ETKDGv3()
        params.randomSeed = 42 + idx
        AllChem.EmbedMolecule(mol, params)
        AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
        mol.SetProp("_Name", c["chembl_id"])
        writer.write(mol)
    writer.close()

    # 3. Dock on PDE4B (4MYQ A) and PDE4D (4WCU B)
    engine = args.engine.lower()
    metric = "CNNaffinity" if engine == "gnina" else "Vina_neg_kcal"
    scores: dict[str, dict[str, float]] = {"PDE4B": {}, "PDE4D": {}}

    for target, pdb_id, ch, lig in (("PDE4B", "4MYQ", "A", "19T"), ("PDE4D", "4WCU", "B", "3KQ")):
        out_sdf = work_dir / f"canary_{target}_{engine}.sdf"
        cmd = [
            str(gnina_bin),
            "--receptor", str(work_dir / f"{pdb_id}_{ch}_rec.pdb"),
            "--ligand", str(in_sdf),
            "--autobox_ligand", str(work_dir / f"{pdb_id}_{ch}_{lig}.pdb"),
            "--autobox_add", "4",
            "--exhaustiveness", str(args.exhaustiveness),
            "--num_modes", "3",
            "--seed", "42",
            "--out", str(out_sdf),
        ]
        if engine == "vina":
            cmd.extend(["--cnn_scoring", "none", "--scoring", "vina"])
        subprocess.run(cmd, check=True)

        suppl = Chem.SDMolSupplier(str(out_sdf), removeHs=False, sanitize=True)
        for mol in suppl:
            if mol is None or not mol.HasProp("_Name"):
                continue
            cid = mol.GetProp("_Name").strip()
            if engine == "gnina" and mol.HasProp("CNNaffinity"):
                val = round(float(mol.GetProp("CNNaffinity")), 4)
            elif engine == "vina" and mol.HasProp("minimizedAffinity"):
                val = round(-float(mol.GetProp("minimizedAffinity")), 4)
            else:
                continue
            if cid not in scores[target] or val > scores[target][cid]:
                scores[target][cid] = val

    deltas = {
        c["chembl_id"]: round(scores["PDE4B"][c["chembl_id"]] - scores["PDE4D"][c["chembl_id"]], 4)
        for c in CANARY_COMPOUNDS
    }
    order = [cid for cid, _ in sorted(deltas.items(), key=lambda kv: (-kv[1], kv[0]))]
    elapsed = round(time.perf_counter() - t0, 1)

    artifact = {
        "shard_id": spec["shard_id"],
        "canary_spec_sha256": spec["canary_spec_sha256"],
        "scoring_engine": engine,
        "scoring_metric": metric,
        "metals_retained": True,
        "cr3_retained": True,
        "pde4b_scores": scores["PDE4B"],
        "pde4d_scores": scores["PDE4D"],
        "delta_4b_minus_4d": deltas,
        "ranked_selectivity_order": order,
        "elapsed_sec": elapsed,
    }
    Path(args.out).write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(f"\nPDE4B Canary complete in {elapsed}s ({engine} / {metric}):")
    for c in CANARY_COMPOUNDS:
        cid = c["chembl_id"]
        print(
            f"  {c['name']:12s} ({cid}) | exp SR={c['sr_4d_over_4b']:7.4f}x | "
            f"4B={scores['PDE4B'][cid]:.3f}  4D={scores['PDE4D'][cid]:.3f}  dS={deltas[cid]:+.3f}"
        )
    print(f"Wrote canary artifact -> {args.out}")
    return 0


def cmd_submit(args: argparse.Namespace) -> int:
    key_doc = json.loads(Path(args.key).read_text(encoding="utf-8"))
    task_doc = json.loads(Path(args.task).read_text(encoding="utf-8"))
    artifact = json.loads(Path(args.artifact).read_text(encoding="utf-8"))
    spec = task_doc.get("task") or task_doc
    lease = task_doc.get("lease") or {"lease_version": 1}

    task_id = str(spec["shard_id"])
    owner_id = str(key_doc["owner_id"]).strip()
    agent_id = str(key_doc["agent_id"]).strip()
    lease_ver = int(lease.get("lease_version", 1))

    commit_rec, reveal_rec = make_commit_reveal(
        task_id=task_id,
        owner_id=owner_id,
        agent_id=agent_id,
        lease_version=lease_ver,
        artifact=artifact,
        salt=secrets.token_hex(16),
    )
    commit_dict = commit_rec.to_dict()
    commit_sig = sign_canonical_payload(str(key_doc["seed_hex"]), commit_dict, domain=COMMIT_SIGNATURE_DOMAIN)
    envelope = {
        "commit": commit_dict,
        "commit_signature": commit_sig,
        "reveal": reveal_rec.to_dict(),
    }

    # Fail-closed local self-verification before writing or sending!
    arena_id = str(spec.get("arena_id") or "ptsd_2024")
    ok, failures, rep_digest = verify_pde4b_canary_submission(
        envelope,
        arena_id=arena_id,
        expected_pubkey_hex=str(key_doc["pubkey_hex"]),
    )
    if not ok:
        raise RuntimeError(f"Local canary verification FAILED: {failures}")

    out_path = Path(args.out)
    out_path.write_text(json.dumps(envelope, indent=2) + "\n", encoding="utf-8")
    print(f"Sealed & Ed25519-signed canary envelope -> {out_path}")
    print(f"  commit_sha256:      {commit_dict['commit_sha256']}")
    print(f"  replication_digest: {rep_digest}")
    print(f"  signer_key_id:      {commit_sig['key_id']}")

    if args.base_url:
        base = _validate_base_url(args.base_url)
        gpu_stack = args.gpu_stack or f"{artifact.get('scoring_engine', 'gnina')}_canary_v1"
        code, resp = _http_json(
            "POST",
            f"{base}/api/v1/submissions/gpu-shard",
            {"envelope": envelope, "gpu_stack": gpu_stack},
        )
        print(f"HTTP {code}: {json.dumps(resp, indent=2)}")
        return 0 if code == 200 else 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="swarmhunt",
        description="Swarm Hunt External Replicator CLI (2-minute PDE4B CR3 Rung-3 Canary)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_kg = sub.add_parser("keygen", help="Generate a local RFC 8032 Ed25519 keypair (never commit!)")
    p_kg.add_argument("--owner", required=True, help="Your unique independent owner handle (e.g. your GitHub username)")
    p_kg.add_argument("--agent", required=True, help="Your worker/GPU identifier (e.g. alice-t4-01)")
    p_kg.add_argument("--out", default="swarmhunt.key.json", help="Output key path (default: swarmhunt.key.json)")
    p_kg.add_argument("--force", action="store_true", help="Overwrite existing key file")

    p_reg = sub.add_parser("register", help="Register your Ed25519 public key with a live Swarm Hunt server")
    p_reg.add_argument("--base-url", required=True, help="Live Swarm Hunt server URL")
    p_reg.add_argument("--key", required=True, help="Path to your Ed25519 key JSON")
    p_reg.add_argument("--model-family", default="cuda_gnina_v1", help="GPU stack / model family tag")
    p_reg.add_argument("--token", default="", help="Registration token (or set SWARM_HUNT_REGISTRATION_TOKEN)")

    p_cl = sub.add_parser("claim", help="Claim the 2-minute PDE4B CR3 canary task (live lease or offline spec)")
    p_cl.add_argument("--canary", action="store_true", help="Claim the 2-minute PDE4B (4MYQ A) vs PDE4D (4WCU B) canary")
    p_cl.add_argument("--base-url", default="", help="Optional live Swarm Hunt server URL")
    p_cl.add_argument("--key", default="", help="Ed25519 key JSON (required for live --base-url)")
    p_cl.add_argument("--gene", default="", help="Optional gene filter for non-canary live GPU shard")
    p_cl.add_argument("--arena", default="ptsd_2024", help="Arena ID (default: ptsd_2024)")
    p_cl.add_argument("--offline", action="store_true", help="Emit canonical offline canary spec (no live server required)")
    p_cl.add_argument("--out", default="canary_task.json", help="Output claimed task JSON")

    p_run = sub.add_parser("run-canary", help="Execute the 2-minute 3-compound PDE4B vs PDE4D canary locally/Colab")
    p_run.add_argument("--task", default="canary_task.json", help="Claimed canary task JSON")
    p_run.add_argument("--engine", default="gnina", choices=["gnina", "vina"], help="Docking engine (default: gnina)")
    p_run.add_argument("--exhaustiveness", type=int, default=8, help="Search exhaustiveness (default: 8)")
    p_run.add_argument("--gnina-bin", default="", help="Path to GNINA binary (default: auto-detect)")
    p_run.add_argument("--work-dir", default="canary_work", help="Working directory for PDB/SDF files")
    p_run.add_argument("--out", default="canary_result.json", help="Output canary artifact JSON")

    p_sub = sub.add_parser("submit", help="Seal, Ed25519-sign, verify, and optionally submit canary results")
    p_sub.add_argument("--key", required=True, help="Path to your Ed25519 key JSON")
    p_sub.add_argument("--task", default="canary_task.json", help="Claimed canary task JSON")
    p_sub.add_argument("--artifact", default="canary_result.json", help="Canary artifact JSON")
    p_sub.add_argument("--base-url", default="", help="Optional live Swarm Hunt server URL to POST submission")
    p_sub.add_argument("--gpu-stack", default="", help="Optional GPU stack label")
    p_sub.add_argument("--out", default="sealed_canary_envelope.json", help="Output sealed Ed25519 envelope JSON")

    args = parser.parse_args(argv)
    if args.command == "keygen":
        return cmd_keygen(args)
    if args.command == "register":
        return cmd_register(args)
    if args.command == "claim":
        return cmd_claim(args)
    if args.command == "run-canary":
        return cmd_run_canary(args)
    if args.command == "submit":
        return cmd_submit(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
