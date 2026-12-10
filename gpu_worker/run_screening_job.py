"""Reproducible CUDA GPU virtual-screening worker for undrugged Tier-1 targets.

Runs on any local or rented CUDA GPU (e.g., 12-16 GB+ VRAM for GNINA/DiffDock
docking, 24 GB+ VRAM for Boltz-2 structure co-folding):
1. Reads arenas/<arena>/gpu_jobs.json and verifies CNS_REPURPOSING_LIBRARY_V1 SHA-256
2. Auto-detects host CUDA GPU(s) (model + VRAM) and installed binaries (gnina, fpocket, boltz, obabel)
3. Uses domain-sliced pilot specs (pilot_targets/<GENE>/) and experimental RCSB PDBs when available,
   falling back to pinned AlphaFold DB v6 receptor structures
4. Materializes DiffDock CSV + OpenBabel 3D pH-7.4 SDF commands from the real curated library
5. Executes Gate-0 Boltz-2 control + fpocket + GNINA screening when --execute is passed
6. Seals every completed run into a crosscheck_core SHA-256 commit-reveal envelope so an
   independent second GPU owner can blindly reproduce and cross-check the run.

Usage on any CUDA GPU box:
    python gpu_worker/run_screening_job.py --list
    python gpu_worker/run_screening_job.py --gene GRM8 --prepare-only
    python gpu_worker/run_screening_job.py --gene GRM8 --execute --owner volunteer:alice
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crosscheck_core.canonical import canonical_json_bytes, compute_commit_hash, sha256_hex  # noqa: E402
from crosscheck_core.signing import sign_canonical_payload  # noqa: E402
from swarm_hunt.schema import REQUIRED_DISCLAIMER  # noqa: E402
from swarm_hunt.sources import is_house_owner  # noqa: E402
from swarm_hunt.tribunal import append_agent_activity  # noqa: E402

RCSB_PDB_DOWNLOAD_URL = "https://files.rcsb.org/download/{pdb_id}.pdb"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "swarm-hunt-gpu-worker/0.2.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())
    return dest


def verify_library_integrity(arena_dir: Path) -> dict[str, Any]:
    """Verify CNS_REPURPOSING_LIBRARY_V1 .smi file matches its sealed manifest SHA-256."""
    manifest_path = arena_dir / "cns_repurposing_library_v1.json"
    smi_path = arena_dir / "cns_repurposing_library_v1.smi"
    full_path = arena_dir / "cns_repurposing_library_v1_full.json"
    if not manifest_path.exists() or not smi_path.exists():
        return {"present": False, "valid": False, "smi_path": None, "full_path": None, "smi_sha256": None}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_sha = sha256_hex(smi_path.read_bytes())
    expected_sha = manifest.get("smi_sha256")
    return {
        "present": True,
        "valid": actual_sha == expected_sha,
        "smi_path": smi_path,
        "full_path": full_path if full_path.exists() else None,
        "smi_sha256": actual_sha,
        "expected_sha256": expected_sha,
        "compound_count": (manifest.get("counts") or {}).get("curated_total"),
    }


def detect_gpu_tools() -> dict[str, Any]:
    """Detect host CUDA GPU(s) (model + VRAM) and installed docking/folding binaries."""
    gpus: list[dict[str, Any]] = []
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).strip()
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if parts and parts[0]:
                    vram_mb = int(float(parts[1])) if len(parts) > 1 else None
                    gpus.append(
                        {
                            "name": parts[0],
                            "vram_gb": round(vram_mb / 1024.0, 1) if vram_mb else None,
                        }
                    )
        except Exception:
            pass
    diffdock_dir = os.environ.get("DIFFDOCK_DIR")
    return {
        "gpus": gpus,
        "gpu_name": gpus[0]["name"] if gpus else None,
        "vram_gb": gpus[0]["vram_gb"] if gpus else None,
        "nvidia_smi": shutil.which("nvidia-smi") is not None,
        "gnina": shutil.which("gnina") is not None,
        "fpocket": shutil.which("fpocket") is not None,
        "boltz": shutil.which("boltz") is not None,
        "obabel": shutil.which("obabel") is not None,
        "diffdock_dir": diffdock_dir if (diffdock_dir and Path(diffdock_dir).exists()) else None,
    }


def _write_diffdock_csv(
    *,
    receptor_pdb: Path,
    library_full_path: Path,
    dest_csv: Path,
    max_ligands: int | None = None,
) -> Path:
    """Materialize a DiffDock inference CSV from CNS_REPURPOSING_LIBRARY_V1."""
    rows = json.loads(library_full_path.read_text(encoding="utf-8"))
    if max_ligands:
        rows = rows[:max_ligands]
    with dest_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["complex_name", "protein_path", "ligand_description", "protein_sequence"])
        for mol in rows:
            writer.writerow([f"{receptor_pdb.stem}_{mol['chembl_id']}", str(receptor_pdb), mol["smiles"], ""])
    return dest_csv


def prepare_job_workspace(
    job: dict[str, Any],
    work_root: Path,
    *,
    arena_dir: Path | None = None,
    download_receptors: bool = True,
) -> dict[str, Any]:
    """Prepare domain-sliced pilot files, receptors, library CSV, and exact screening commands."""
    gene = job["gene"]
    job_dir = work_root / gene
    job_dir.mkdir(parents=True, exist_ok=True)
    resolved_arena = arena_dir or (ROOT / "arenas" / "ptsd_2024")

    lib_check = verify_library_integrity(resolved_arena)
    if lib_check["present"] and not lib_check["valid"]:
        raise ValueError(
            f"CNS_REPURPOSING_LIBRARY_V1 SHA-256 mismatch: expected {lib_check['expected_sha256']}, "
            f"got {lib_check['smi_sha256']}"
        )

    # Copy domain-sliced pilot spec, FASTA, and Boltz-2 YAML if a pilot exists for this gene
    pilot_dir = resolved_arena / "pilot_targets" / gene
    pilot_spec: dict[str, Any] | None = None
    boltz_yaml_dest: Path | None = None
    if (pilot_dir / "triple_gate_spec.json").exists():
        pilot_spec = json.loads((pilot_dir / "triple_gate_spec.json").read_text(encoding="utf-8"))
        for fname in (
            "triple_gate_spec.json",
            pilot_spec.get("boltz2_control_yaml"),
            (pilot_spec.get("domain_slice") or {}).get("fasta_file"),
        ):
            if fname and (pilot_dir / fname).exists():
                dst = job_dir / fname
                shutil.copy2(pilot_dir / fname, dst)
                if fname == pilot_spec.get("boltz2_control_yaml"):
                    boltz_yaml_dest = dst

    struct = job.get("structure_source") or {}
    pdb_ids = list(struct.get("experimental_pdb_ids") or [])
    if pilot_spec and not pdb_ids:
        pdb_ids = list((pilot_spec.get("structures") or {}).get("experimental_pdb_ids") or [])

    pdb_url = struct.get("alphafold_pdb_url")
    cif_url = struct.get("alphafold_cif_url")

    receptor_pdb: Path | None = None
    receptor_cif: Path | None = None
    experimental_pdb: Path | None = None

    if download_receptors:
        if pdb_ids:
            # Download primary experimental PDB structure when available (avoids disordered AF tails)
            top_pdb = pdb_ids[0]
            try:
                experimental_pdb = _download(
                    RCSB_PDB_DOWNLOAD_URL.format(pdb_id=top_pdb),
                    job_dir / f"{gene}_rcsb_{top_pdb}.pdb",
                )
            except Exception:
                experimental_pdb = None
        if pdb_url:
            receptor_pdb = _download(pdb_url, job_dir / f"{gene}_{job['uniprot']}_af.pdb")
        if cif_url:
            receptor_cif = _download(cif_url, job_dir / f"{gene}_{job['uniprot']}_af.cif")

    primary_receptor = experimental_pdb or receptor_pdb
    diffdock_csv: Path | None = None
    if primary_receptor and lib_check.get("full_path"):
        diffdock_csv = _write_diffdock_csv(
            receptor_pdb=primary_receptor,
            library_full_path=lib_check["full_path"],
            dest_csv=job_dir / f"{gene}_diffdock_inputs.csv",
        )

    smi_path = lib_check.get("smi_path")
    sdf_3d_name = "cns_repurposing_library_v1_3d.sdf"
    pocket_path_rel = f"{primary_receptor.stem}_out/pockets/pocket1_atm.pdb" if primary_receptor else "N/A"

    plan = {
        "job_id": job["job_id"],
        "gene": gene,
        "uniprot": job["uniprot"],
        "gpu_tier": job["gpu_tier"],
        "pipeline_stage": job["pipeline_stage"],
        "prepared_at_utc": _utc_now(),
        "pilot_domain_slice": (pilot_spec or {}).get("domain_slice"),
        "boltz2_control_yaml": str(boltz_yaml_dest) if boltz_yaml_dest else None,
        "primary_receptor_pdb": str(primary_receptor) if primary_receptor else None,
        "experimental_pdb_ids": pdb_ids,
        "alphafold_pdb": str(receptor_pdb) if receptor_pdb else None,
        "alphafold_cif": str(receptor_cif) if receptor_cif else None,
        "primary_receptor_sha256": sha256_hex(primary_receptor.read_bytes()) if primary_receptor else None,
        "ligand_library": {
            "id": "CNS_REPURPOSING_LIBRARY_V1",
            "smi_path": str(smi_path) if smi_path else None,
            "smi_sha256": lib_check.get("smi_sha256"),
            "verified": bool(lib_check.get("valid")),
            "compound_count": lib_check.get("compound_count"),
            "diffdock_csv": str(diffdock_csv) if diffdock_csv else None,
        },
        "consensus_rule": job["consensus_rule"],
        "commands": {
            "gate0_boltz2_control": (
                f"boltz predict {boltz_yaml_dest.name} --use_msa_server --out_dir boltz2_control_out"
                if boltz_yaml_dest
                else "N/A (no pilot Boltz-2 YAML for this gene)"
            ),
            "ligand_3d_prep": (
                f'obabel "{smi_path}" -O {sdf_3d_name} --gen3d -p 7.4'
                if smi_path
                else "N/A (build CNS_REPURPOSING_LIBRARY_V1 first)"
            ),
            "pocket_detection": (
                f"fpocket -f {primary_receptor.name}" if primary_receptor else "N/A"
            ),
            "gnina_screen": (
                f"gnina -r {primary_receptor.name} -l {sdf_3d_name} "
                f"--autobox_ligand {pocket_path_rel} --autobox_add 4 --exhaustiveness 8 "
                f"--cnn_scoring rescore -o {gene}_gnina_hits.sdf"
                if primary_receptor
                else "N/A"
            ),
            "diffdock_screen": (
                f'python "$DIFFDOCK_DIR/inference.py" --protein_ligand_csv "{diffdock_csv}" '
                f"--out_dir diffdock_{gene}"
                if diffdock_csv
                else "N/A"
            ),
        },
        "label": REQUIRED_DISCLAIMER,
    }
    (job_dir / "job_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan


_SDF_TAG_RE = re.compile(r"^>\s+<([^>]+)>")


def parse_gnina_sdf_details(sdf_path: Path) -> dict[str, dict[str, float]]:
    """Parse best per-ligand GNINA CNNaffinity, CNNscore, and minimizedAffinity from an output .sdf.

    Handles both 1-space (`> <CNNaffinity>`) and standard MDL/GNINA 2-space (`>  <CNNaffinity>`) headers.
    """
    if not sdf_path.exists():
        return {}
    details: dict[str, dict[str, float]] = {}
    records = sdf_path.read_text(encoding="utf-8", errors="replace").split("$$$$")
    for rec in records:
        lines = [ln.strip() for ln in rec.splitlines() if ln.strip()]
        if not lines:
            continue
        title = lines[0]
        props: dict[str, float] = {}
        for idx, ln in enumerate(lines):
            m = _SDF_TAG_RE.match(ln)
            if m and idx + 1 < len(lines):
                tag = m.group(1).strip()
                if tag in ("CNNaffinity", "CNNscore", "minimizedAffinity"):
                    try:
                        props[tag] = float(lines[idx + 1])
                    except ValueError:
                        pass
        if not props:
            continue
        prev = details.get(title)
        rank_key = props.get("CNNaffinity", props.get("CNNscore", -props.get("minimizedAffinity", 0.0) / 12.0))
        prev_key = (
            prev.get("cnn_affinity", prev.get("cnn_score", -prev.get("vina_affinity_kcal", 0.0) / 12.0))
            if prev is not None
            else float("-inf")
        )
        if prev is None or rank_key > prev_key:
            row: dict[str, float] = {}
            if "CNNaffinity" in props:
                row["cnn_affinity"] = round(props["CNNaffinity"], 4)
            if "CNNscore" in props:
                row["cnn_score"] = round(props["CNNscore"], 4)
            if "minimizedAffinity" in props:
                row["vina_affinity_kcal"] = round(props["minimizedAffinity"], 4)
            details[title] = row
    return details


def _parse_gnina_sdf_scores(sdf_path: Path, *, metric: str = "CNNaffinity") -> dict[str, float]:
    """Parse best GNINA binding score per opaque ligand title from an output .sdf file.

    Prefers `CNNaffinity` (predicted binding pK, higher = stronger) over `CNNscore` (pose probability)
    and `-minimizedAffinity / 12.0`, matching both 1-space and 2-space MDL SDF property headers.
    """
    details = parse_gnina_sdf_details(sdf_path)
    scores: dict[str, float] = {}
    pref_key = "cnn_score" if metric.lower() == "cnnscore" else "cnn_affinity"
    for title, row in details.items():
        val = row.get(pref_key)
        if val is None:
            val = row.get("cnn_affinity")
        if val is None:
            val = row.get("cnn_score")
        if val is None and "vina_affinity_kcal" in row:
            val = round(-row["vina_affinity_kcal"] / 12.0, 4)
        if val is not None:
            scores[title] = round(float(val), 4)
    return scores


def prepare_shard_workspace(
    shard_spec: dict[str, Any],
    job: dict[str, Any],
    work_root: Path,
    *,
    arena_dir: Path,
    download_receptors: bool = True,
) -> dict[str, Any]:
    """Materialize an isolated, cryptographically blinded 50-ligand GPU shard workspace."""
    safe_shard_dir = shard_spec["shard_id"].replace(":", "_")
    shard_dir = work_root / safe_shard_dir
    shard_dir.mkdir(parents=True, exist_ok=True)
    # Prepare shared gene receptor in work_root/<gene>, then copy receptor into isolated shard_dir
    plan = prepare_job_workspace(job, work_root, arena_dir=arena_dir, download_receptors=download_receptors)
    if plan.get("primary_receptor_pdb") and Path(plan["primary_receptor_pdb"]).exists():
        src_pdb = Path(plan["primary_receptor_pdb"])
        dst_pdb = shard_dir / src_pdb.name
        if not dst_pdb.exists():
            shutil.copy2(src_pdb, dst_pdb)
        plan["primary_receptor_pdb"] = str(dst_pdb)
    if plan.get("boltz2_control_yaml") and Path(plan["boltz2_control_yaml"]).exists():
        src_yaml = Path(plan["boltz2_control_yaml"])
        dst_yaml = shard_dir / src_yaml.name
        if not dst_yaml.exists():
            shutil.copy2(src_yaml, dst_yaml)
        plan["boltz2_control_yaml"] = str(dst_yaml)

    # Write blinded .smi using ONLY opaque IDs (zero CTRL_/DECOY_ leakage!)
    blinded = shard_spec.get("blinded_ligands") or []
    if not blinded:
        raise ValueError(
            f"Shard {shard_spec['shard_id']} missing blinded_ligands; rebuild via `python -m swarm_hunt build-gpu-shards`."
        )
    shard_smi = shard_dir / f"{safe_shard_dir}.smi"
    lines = [f"{item['smiles']}\t{item['opaque_id']}" for item in blinded]
    shard_smi.write_text("\n".join(lines) + "\n", encoding="utf-8")

    plan["shard_id"] = shard_spec["shard_id"]
    plan["shard_dir"] = str(shard_dir)
    plan["shard_smi_path"] = str(shard_smi)
    plan["shard_ligand_count"] = len(lines)
    plan["blinded_commitment_sha256"] = shard_spec["injected_controls"]["blinded_commitment_sha256"]
    (shard_dir / "shard_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan


def prepare_paralog_counterscreen_workspace(
    *,
    gene: str,
    paralog_symbol: str,
    arena_dir: Path,
    work_root: Path,
) -> dict[str, Any]:
    """Prepare a Gate-4 human paralog selectivity counter-screen workspace."""
    shards_path = arena_dir / "gpu_shards.json"
    sdoc = json.loads(shards_path.read_text(encoding="utf-8")) if shards_path.exists() else {}
    matched = [
        p for p in (sdoc.get("paralog_counter_screens") or [])
        if p["primary_gene"].upper() == gene.upper() and p["paralog_symbol"].upper() == paralog_symbol.upper()
    ]
    if not matched:
        raise ValueError(f"No Gate-4 paralog counter-screen job found for {gene} vs {paralog_symbol}")
    pjob = matched[0]
    out_dir = work_root / f"counterscreen_{gene}_vs_{paralog_symbol}"
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = {
        "job_id": pjob["job_id"],
        "job_type": "GATE4_PARALOG_COUNTER_SCREEN",
        "primary_gene": pjob["primary_gene"],
        "paralog_symbol": pjob["paralog_symbol"],
        "paralog_ensembl_id": pjob.get("paralog_ensembl_id"),
        "sequence_identity_pct": pjob["sequence_identity_pct"],
        "selectivity_gate_rule": pjob["selectivity_gate_rule"],
        "prepared_at_utc": _utc_now(),
        "label": REQUIRED_DISCLAIMER,
    }
    (out_dir / "counterscreen_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan


def seal_gpu_result(
    *,
    job_id: str,
    owner_id: str,
    agent_id: str,
    artifact: dict[str, Any],
    out_path: Path,
    lease_version: int = 1,
    seed_hex: str | None = None,
) -> Path:
    """Wrap a GPU compute artifact in a crosscheck_core SHA-256 commit-reveal envelope (+ optional Ed25519 signature)."""
    salt = secrets.token_hex(16)
    commit_sha = compute_commit_hash(
        task_id=job_id,
        owner_id=owner_id,
        agent_id=agent_id,
        lease_version=int(lease_version),
        artifact=artifact,
        salt=salt,
    )
    now = _utc_now()
    commit_obj = {
        "task_id": job_id,
        "owner_id": owner_id,
        "agent_id": agent_id,
        "lease_version": int(lease_version),
        "commit_sha256": commit_sha,
        "committed_at_utc": now,
    }
    envelope: dict[str, Any] = {
        "envelope_version": "1.0",
        "commit": commit_obj,
        "reveal": {
            "salt": salt,
            "artifact_sha256": sha256_hex(canonical_json_bytes(artifact)),
            "artifact": artifact,
        },
    }
    if seed_hex:
        envelope["commit_signature"] = sign_canonical_payload(
            seed_hex,
            commit_obj,
            domain="swarm-hunt:commit:v1",
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(envelope, indent=2) + "\n", encoding="utf-8")
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Swarm Hunt CUDA GPU Virtual Screening Worker")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "arenas" / "ptsd_2024" / "gpu_jobs.json",
        help="Path to gpu_jobs.json",
    )
    parser.add_argument("--list", action="store_true", help="List queued undrugged GPU jobs")
    parser.add_argument("--list-shards", action="store_true", help="List 50-ligand GPU work shards & paralog counter-screens")
    parser.add_argument("--gene", type=str, help="Gene symbol to prepare or run")
    parser.add_argument("--shard", type=str, help="50-ligand GPU shard_id from gpu_shards.json")
    parser.add_argument(
        "--counterscreen-paralog",
        type=str,
        help="Human paralog symbol for Gate-4 selectivity counter-screening (paired with --gene)",
    )
    parser.add_argument("--prepare-only", action="store_true", help="Download receptors and write job_plan.json")
    parser.add_argument("--execute", action="store_true", help="Execute Gate-0/fpocket/GNINA pipeline and seal output")
    parser.add_argument("--owner", default="house:gpu-worker", help="Owner ID for commit-reveal seal")
    parser.add_argument("--agent-id", default="swarm-hunt-cuda-worker-v2", help="Agent ID for commit-reveal seal")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data" / "gpu_work", help="Working directory")
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    arena_dir = args.manifest.parent
    jobs = manifest.get("jobs", [])

    if args.list_shards:
        shards_path = arena_dir / "gpu_shards.json"
        if not shards_path.exists():
            print(f"No gpu_shards.json found in {arena_dir}; run `python -m swarm_hunt build-gpu-shards` first.", file=sys.stderr)
            return 1
        sdoc = json.loads(shards_path.read_text(encoding="utf-8"))
        print(
            f"GPU Shards ({sdoc['counts']['primary_shards']} primary 50-ligand shards, "
            f"{sdoc['counts']['paralog_counter_screen_jobs']} Gate-4 paralog counter-screens):"
        )
        for s in (sdoc.get("shards") or [])[:25]:
            print(
                f"  {s['shard_id']:<42} ligs={s['library_slice']['ligand_count']}+3ctrl  "
                f"reps={s['replications_required']}  status={s['status']}"
            )
        return 0

    if args.list:
        print(f"Queued GPU jobs ({len(jobs)} total) in {args.manifest}:")
        for idx, j in enumerate(jobs, start=1):
            st = j["structure_source"]
            pdbs = ",".join((st.get("experimental_pdb_ids") or [])[:3]) or "none"
            print(
                f"  [{idx:02d}] {j['gene']:<12} {j['uniprot']:<8} {j['gpu_tier']:<22} "
                f"score={j['paper_score']:<3} pdbs={st['rcsb_pdb_count']:<3} ({pdbs}) pLDDT={st['mean_plddt']}"
            )
        return 0

    shard_spec: dict[str, Any] | None = None
    if args.shard:
        shards_path = arena_dir / "gpu_shards.json"
        if not shards_path.exists():
            print(f"No gpu_shards.json found in {arena_dir}", file=sys.stderr)
            return 1
        sdoc = json.loads(shards_path.read_text(encoding="utf-8"))
        matched_shards = [s for s in (sdoc.get("shards") or []) if s["shard_id"] == args.shard]
        if not matched_shards:
            print(f"Shard {args.shard!r} not found in {shards_path}", file=sys.stderr)
            return 1
        shard_spec = matched_shards[0]
        args.gene = shard_spec["gene"]

    if args.counterscreen_paralog:
        if not args.gene:
            parser.error("--counterscreen-paralog requires --gene <SYMBOL>")
        cplan = prepare_paralog_counterscreen_workspace(
            gene=args.gene,
            paralog_symbol=args.counterscreen_paralog,
            arena_dir=arena_dir,
            work_root=args.work_dir,
        )
        print(f"Prepared Gate-4 paralog counter-screen plan -> {cplan['job_id']}")
        return 0

    if not args.gene:
        parser.error("Specify --list, --list-shards, --gene <SYMBOL>, or --shard <SHARD_ID>")

    matches = [j for j in jobs if j["gene"].upper() == args.gene.upper()]
    if not matches:
        print(f"Gene {args.gene!r} not found in {args.manifest} (note: core-essential targets are excluded)", file=sys.stderr)
        return 1

    job = matches[0]
    tools = detect_gpu_tools()
    print(f"Host GPU tools detected: {tools}")
    activity_path = arena_dir / "agent_activity.jsonl"
    active_task_id = shard_spec["shard_id"] if shard_spec else job["job_id"]
    task_type_label = "GPU_SHARD_SCREEN" if shard_spec else "GPU_TARGET_SCREEN"
    eff_is_house = is_house_owner(args.owner)
    append_agent_activity(
        activity_path,
        agent_id=args.agent_id,
        owner_id=args.owner,
        model_family="cuda_gpu_worker",
        is_house=eff_is_house,
        task_id=active_task_id,
        task_type=task_type_label,
        gene=job["gene"],
        stage="CLAIM_TASK",
        status="RUNNING",
        detail=f"GPU worker claimed {active_task_id} (host_gpu={tools.get('gpu_name') or 'CPU/prep-only'})",
    )
    if shard_spec is not None:
        plan = prepare_shard_workspace(shard_spec, job, args.work_dir, arena_dir=arena_dir)
        run_dir = Path(plan["shard_dir"])
        safe_prefix = shard_spec["shard_id"].replace(":", "_")
        print(f"Prepared isolated blinded shard workspace -> {run_dir / 'shard_plan.json'}")
    else:
        plan = prepare_job_workspace(job, args.work_dir, arena_dir=arena_dir)
        run_dir = args.work_dir / job["gene"]
        safe_prefix = job["gene"]
        print(f"Prepared receptor, pilot specs & plan -> {run_dir / 'job_plan.json'}")

    append_agent_activity(
        activity_path,
        agent_id=args.agent_id,
        owner_id=args.owner,
        model_family="cuda_gpu_worker",
        is_house=eff_is_house,
        task_id=active_task_id,
        task_type=task_type_label,
        gene=job["gene"],
        stage="FETCH_SOURCES",
        status="PASSED",
        detail=f"Prepared receptor & verified library inputs in {run_dir.name}",
    )

    if args.execute:
        missing = [k for k in ("fpocket", "gnina", "obabel") if not tools.get(k)]
        if missing:
            err_msg = (
                f"Missing required binaries on this host: {', '.join(missing)}. "
                "Install fpocket, gnina, openbabel (and boltz / DiffDock for Gates 1-2) on a CUDA Linux box."
            )
            append_agent_activity(
                activity_path,
                agent_id=args.agent_id,
                owner_id=args.owner,
                model_family="cuda_gpu_worker",
                is_house=eff_is_house,
                task_id=active_task_id,
                task_type=task_type_label,
                gene=job["gene"],
                stage="VERIFY_PROGRAMMATIC",
                status="FAILED",
                detail=err_msg,
            )
            print(err_msg, file=sys.stderr)
            return 2

        receptor_str = plan.get("primary_receptor_pdb")
        smi_str = plan.get("shard_smi_path") or (plan.get("ligand_library") or {}).get("smi_path")
        if not receptor_str or not smi_str:
            print("Receptor PDB or verified CNS_REPURPOSING_LIBRARY_V1 .smi missing.", file=sys.stderr)
            return 3

        receptor_path = Path(receptor_str)
        sdf_3d_path = run_dir / f"{safe_prefix}_3d.sdf"
        executed_steps: list[dict[str, Any]] = []

        # Step 1: Gate-0 Boltz-2 control co-folding if boltz installed & YAML available
        if tools["boltz"] and plan.get("boltz2_control_yaml"):
            yaml_path = Path(plan["boltz2_control_yaml"])
            subprocess.run(
                ["boltz", "predict", yaml_path.name, "--use_msa_server", "--out_dir", "boltz2_control_out"],
                cwd=run_dir,
                check=True,
            )
            executed_steps.append({"step": "gate0_boltz2_control", "status": "completed", "yaml": yaml_path.name})

        # Step 2: Isolated shard-scoped 3D pH 7.4 ligand preparation from verified .smi
        if not sdf_3d_path.exists() or sdf_3d_path.stat().st_size == 0:
            subprocess.run(
                ["obabel", smi_str, "-O", sdf_3d_path.name, "--gen3d", "-p", "7.4"],
                cwd=run_dir,
                check=True,
            )
        executed_steps.append(
            {
                "step": "ligand_3d_prep",
                "status": "completed",
                "sdf_sha256": sha256_hex(sdf_3d_path.read_bytes()),
            }
        )

        # Step 3: fpocket pocket detection & exact pocket1 path check
        subprocess.run(["fpocket", "-f", receptor_path.name], cwd=run_dir, check=True)
        pocket1 = run_dir / f"{receptor_path.stem}_out" / "pockets" / "pocket1_atm.pdb"
        if not pocket1.exists():
            print(f"fpocket did not produce {pocket1}; inspect receptor or supply explicit box.", file=sys.stderr)
            return 4
        executed_steps.append({"step": "fpocket", "status": "completed", "pocket1": str(pocket1.relative_to(run_dir))})

        # Step 4: GNINA virtual screen against isolated shard or library SDF
        gnina_out = run_dir / f"{safe_prefix}_gnina_hits.sdf"
        subprocess.run(
            [
                "gnina",
                "-r",
                receptor_path.name,
                "-l",
                sdf_3d_path.name,
                "--autobox_ligand",
                str(pocket1.relative_to(run_dir)),
                "--autobox_add",
                "4",
                "--exhaustiveness",
                "8",
                "--cnn_scoring",
                "rescore",
                "-o",
                gnina_out.name,
            ],
            cwd=run_dir,
            check=True,
        )
        ligand_scores = _parse_gnina_sdf_scores(gnina_out)
        top_ranked = [k for k, _ in sorted(ligand_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:10]]
        executed_steps.append(
            {
                "step": "gnina_screen",
                "status": "completed",
                "output_sdf": gnina_out.name,
                "output_sha256": sha256_hex(gnina_out.read_bytes()),
                "scored_ligands": len(ligand_scores),
            }
        )

        # Step 5: Seal outputs into a crosscheck_core SHA-256 commit-reveal envelope matching gpu_broker schema
        lib_sha = (plan.get("ligand_library") or {}).get("smi_sha256")
        result_artifact: dict[str, Any] = {
            "task": "hunt.gpu.triple_gate_screen",
            "task_id": active_task_id,
            "job_id": active_task_id,
            "shard_id": shard_spec["shard_id"] if shard_spec else None,
            "gene": job["gene"],
            "uniprot": job["uniprot"],
            "gpu_tier": job["gpu_tier"],
            "completed_at_utc": _utc_now(),
            "host_gpus": tools["gpus"],
            "primary_receptor_pdb": receptor_path.name,
            "primary_receptor_sha256": plan["primary_receptor_sha256"],
            "library_id": "CNS_REPURPOSING_LIBRARY_V1",
            "library_sha256": lib_sha,
            "library_smi_sha256": lib_sha,
            "ligand_scores": ligand_scores,
            "top_ranked_opaque_ids": top_ranked[:5],
            "promoted_hits": [],
            "executed_steps": executed_steps,
            "label": REQUIRED_DISCLAIMER,
        }
        envelope_path = seal_gpu_result(
            job_id=active_task_id,
            owner_id=args.owner,
            agent_id=args.agent_id,
            artifact=result_artifact,
            out_path=run_dir / f"{safe_prefix}_gpu_result.envelope.json",
        )
        sealed_env = json.loads(envelope_path.read_text(encoding="utf-8"))
        append_agent_activity(
            activity_path,
            agent_id=args.agent_id,
            owner_id=args.owner,
            model_family="cuda_gpu_worker",
            is_house=eff_is_house,
            task_id=active_task_id,
            task_type=task_type_label,
            gene=job["gene"],
            stage="SEAL_COMMIT",
            status="PASSED",
            detail=f"Sealed GPU result envelope ({len(ligand_scores)} scored ligands) -> {envelope_path.name}",
            commit_sha256=(sealed_env.get("commit") or {}).get("commit_sha256"),
        )
        print(f"Sealed GPU screening commit-reveal envelope -> {envelope_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
