"""Sharded Volunteer GPU Work-Unit Specification Broker & Gate-4 Paralog Counter-Screens.

Turns each Tier-A Ready-to-Dock undrugged target into deterministic 50-ligand GPU screening shard
specifications over the SHA-256-pinned `CNS_REPURPOSING_LIBRARY_V1`, with:
  - Target-specific pilot positive-control + physical-decoy injection ONLY when a validated
    target binder SMILES exists in `pilot_targets/index.json` (`positive_control`); dark targets
    without a known binder use `DECOY_AND_CONSENSUS_ONLY` (never a mismatched cross-family control).
  - Real on-disk SHA-256 verification of `cns_repurposing_library_v1.smi`.
  - Independent 2-GPU replication requirement (`owner_id` distinct) via `crosscheck_core.quorum`.
  - Automatic Gate-4 Paralog Selectivity Counter-Screen definitions for every human paralog >= 40%
    identity (e.g., GRM8 vs GRM4 74.1% / GRM7 73.3% / GRM6 66.9%).

Honest trust note: Local repo shard specs use opaque shuffled IDs + local `broker_private/` keys
as a development prototype; true adversarial blinding requires a remote broker server outside the
public repository holding a non-public control/decoy pool and authenticating contributors with keys.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
from pathlib import Path
from typing import Any

from crosscheck_core.canonical import CommitRecord, canonical_json_bytes, sha256_hex, verify_reveal
from crosscheck_core.ledger import (
    HashChainedLog,
    atomic_write_json,
    exclusive_file_lock,
    refresh_ledger_head_signature_if_present,
)
from crosscheck_core.quorum import AgentVote, QuorumPolicy, evaluate_quorum
from crosscheck_core.signing import verify_canonical_payload

from .sources import is_house_owner, utc_now_iso

GPU_BROKER_VERSION = "swarm-hunt-gpu-broker/0.3.1"
COMMIT_SIGNATURE_DOMAIN = "swarm-hunt:commit:v1"
DEFAULT_SHARD_SIZE = 50
MIN_CONTROL_DECOY_MARGIN = 0.05

# Validated co-crystallized pocket definitions for pilot targets so remote GPU workers can dock
# directly from POST /api/v1/tasks/next (task_type=GPU_SHARD) without needing local repo files.
PILOT_RECEPTOR_POCKETS: dict[str, dict[str, Any]] = {
    "GRM8": {
        "preferred_pdb_id": "9MB9",
        "preferred_chain": "R",
        "autobox_ligand_resname": "A1ENS",
        "autobox_add_angstrom": 4,
        "pocket_note": "2.97 A cryo-EM human mGluR8 7TM allosteric pocket (chain R, co-crystallized PAM/NAM site A1ENS)",
    },
    "PEBP1": {
        "preferred_pdb_id": "1BEH",
        "preferred_chain": "A",
        "autobox_ligand_resname": "CAC",
        "autobox_add_angstrom": 4,
        "pocket_note": "1.75 A X-ray RKIP canonical phosphoethanolamine/cacodylate pocket (chain A, Asp70/His86/Tyr120)",
    },
}


def get_gpu_shard_schema(shard_spec: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a JSON-Schema-like specification for GPU_SHARD volunteer submissions."""
    sp = shard_spec or {}
    prefill = {
        k: sp.get(k)
        for k in ("shard_id", "gene", "uniprot", "library_sha256")
        if sp.get(k)
    }
    if sp.get("shard_id"):
        prefill["task_id"] = sp.get("shard_id")
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "task_type": "GPU_SHARD",
        "submit_endpoint": "/api/v1/submissions/gpu-shard",
        "scoring_metric": "CNNaffinity",
        "scoring_metric_note": (
            "Report GNINA CNNaffinity (predicted binding pK, higher = stronger) per opaque_id in ligand_scores "
            "(fallback: CNNscore or -minimizedAffinity/12.0 if CNNaffinity unavailable)."
        ),
        "required_fields": ["shard_id", "library_sha256", "ligand_scores"],
        "optional_fields": ["gene", "uniprot", "scoring_metric", "top_ranked_opaque_ids", "promoted_hits", "host_gpus", "executed_steps"],
        "field_schemas": {
            "shard_id": {"type": "string"},
            "library_sha256": {"type": "string", "description": "Must match pinned CNS_REPURPOSING_LIBRARY_V1 .smi SHA-256"},
            "scoring_metric": {"type": "string", "enum": ["CNNaffinity", "CNNscore", "Vina_neg_scaled"]},
            "ligand_scores": {
                "type": "object",
                "additionalProperties": {"type": "number", "minimum": 0.5, "maximum": 14.0},
                "description": (
                    "Mapping of blinded opaque_id (SHxx_L001..) to finite GNINA CNNaffinity (pK in [0.5, 14.0]); "
                    "must cover >= 90% of blinded_ligands including all hidden control/decoy ligands"
                ),
            },
            "top_ranked_opaque_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 10},
            "promoted_hits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["opaque_id", "boltz2_iptm", "ligand_strain_kcal", "md_rmsd_angstrom"],
                    "properties": {
                        "opaque_id": {"type": "string"},
                        "boltz2_iptm": {"type": "number", "minimum": 0.70},
                        "ligand_strain_kcal": {"type": "number", "maximum": 5.0},
                        "md_rmsd_angstrom": {"type": "number", "maximum": 2.5},
                    },
                },
            },
        },
        "constraints": {
            "min_shard_coverage": "At least 90% of blinded_ligands must be scored (finite numbers in physical CNNaffinity range [0.5, 14.0])",
            "gate0_honeypot_margin": (
                f"When control_mode == TARGET_SPECIFIC_PILOT_CONTROL, hidden broker-private positive control must exceed "
                f"max(hidden broker-private decoy scores) by > {MIN_CONTROL_DECOY_MARGIN:.2f}"
            ),
            "no_decoy_or_control_promotion": "Promoting a hidden physical decoy or injected control fails with HTTP 422",
            "rung3_cross_gpu_consensus": (
                "Gate 0 is a first-line sanity honeypot; Rung-3 promotion requires >= 2 independent attested GPU owners "
                "agreeing on top-5 hit_digest across all 50 library molecules."
            ),
            "ed25519_commit_signature_required": True,
            "active_lease_required": True,
        },
        "mechanically_checked_fields": [
            "commit_reveal_sha256",
            "commit_signature_ed25519",
            "active_lease_version",
            "shard_id",
            "library_sha256",
            "blinded_commitment_sha256",
            "ligand_scores (hidden control + decoys + Gate-0 margin)",
            "promoted_hits (slice membership + boltz2_iptm >= 0.70 + strain <= 5.0 + md_rmsd <= 2.5)",
        ],
        "unverified_judgement_fields": ["host_gpus", "executed_steps"],
        "prefill": prefill,
        "example_shape": {
            "shard_id": prefill.get("shard_id", "ptsd_2024:gpu:GRM8:shard-01"),
            "gene": prefill.get("gene", "GRM8"),
            "library_sha256": prefill.get("library_sha256", "<pinned_cns_library_smi_sha256>"),
            "scoring_metric": "CNNaffinity",
            "ligand_scores": {"SH01_L001": 5.84, "SH01_L002": 4.91},
            "top_ranked_opaque_ids": ["SH01_L001", "SH01_L002"],
            "promoted_hits": [],
        },
    }

# Small deterministic CNS-sized physical decoy set (inert scaffolds matched to MW 250-380, cLogP 1.5-3.5)
# Used to verify volunteer GPU ranking sanity and reject decoy false-positive promotions.
MATCHED_PHYSICAL_DECOYS: tuple[dict[str, str], ...] = (
    {"id": "DECOY_CNS_01", "smiles": "CC(C)c1ccc(C(=O)N2CCOCC2)cc1"},
    {"id": "DECOY_CNS_02", "smiles": "COc1ccc(CC(=O)NC2CCCC2)cc1"},
    {"id": "DECOY_CNS_03", "smiles": "Cc1ccc(-c2noc(C3CC3)n2)cc1"},
    {"id": "DECOY_CNS_04", "smiles": "FC(F)(F)c1ccc(NC(=O)C2CCC2)cc1"},
)


def verify_library_smi_on_disk(arena_dir: Path, expected_sha256: str) -> tuple[bool, str]:
    """Re-hash `cns_repurposing_library_v1.smi` directly from disk and compare to expected SHA-256."""
    smi_path = arena_dir / "cns_repurposing_library_v1.smi"
    if not smi_path.exists():
        return False, f"Missing on-disk library file: {smi_path.name}"
    actual_sha = sha256_hex(smi_path.read_bytes())
    if actual_sha != expected_sha256:
        return (
            False,
            f"On-disk {smi_path.name} SHA-256 mismatch: actual={actual_sha}, expected={expected_sha256}",
        )
    return True, actual_sha


def compute_shard_control_commitment(
    *,
    shard_id: str,
    control_opaque_id: str,
    decoy_opaque_ids: list[str],
    control_real_id: str,
    decoy_real_ids: list[str],
    secret_salt: str,
) -> str:
    """Compute CSPRNG-salted SHA-256 commitment over the hidden control/decoy mapping."""
    payload = {
        "shard_id": shard_id,
        "control_opaque_id": control_opaque_id,
        "decoy_opaque_ids": sorted(decoy_opaque_ids),
        "control_real_id": control_real_id,
        "decoy_real_ids": sorted(decoy_real_ids),
        "secret_salt": secret_salt,
    }
    return sha256_hex(canonical_json_bytes(payload))


def build_gpu_shards(
    *,
    arena_dir: Path,
    shard_size: int = DEFAULT_SHARD_SIZE,
    paralog_identity_threshold: float = 40.0,
) -> dict[str, Any]:
    """Generate deterministic 50-ligand GPU shard specifications + Gate-4 paralog counter-screens.

    - Re-hashes `cns_repurposing_library_v1.smi` on disk if present to enforce real file integrity.
    - Injects a target-specific positive control ONLY for targets with a validated `positive_control`
      SMILES in `pilot_targets/index.json` (e.g., GRM8, PEBP1, SNRK). Targets with no validated binder
      receive `DECOY_AND_CONSENSUS_ONLY` (2 physical decoys, 0 mismatched cross-family controls).
    - Public `gpu_shards.json` ships opaque shuffled ligand IDs (`SH01_L001`..); local key mapping is
      stored in gitignored `arena_dir/broker_private/gpu_shard_keys.json`.
    """
    triage_path = arena_dir / "undrugged_triage.json"
    lib_meta_path = arena_dir / "cns_repurposing_library_v1.json"
    lib_full_path = arena_dir / "cns_repurposing_library_v1_full.json"
    smi_path = arena_dir / "cns_repurposing_library_v1.smi"
    pilots_path = arena_dir / "pilot_targets" / "index.json"

    triage_doc = json.loads(triage_path.read_text(encoding="utf-8"))
    lib_meta = json.loads(lib_meta_path.read_text(encoding="utf-8"))
    all_mols: list[dict[str, Any]] = (
        json.loads(lib_full_path.read_text(encoding="utf-8")) if lib_full_path.exists() else []
    )
    pilots_doc = json.loads(pilots_path.read_text(encoding="utf-8")) if pilots_path.exists() else {}
    pilots_by_gene = {p["gene"]: p for p in (pilots_doc.get("pilots") or [])}

    # Load gitignored broker-private honeypot pool (non-public decoys + controls) whenever present
    private_pool_path = arena_dir / "broker_private" / "gpu_honeypot_pool.json"
    private_pool = (
        json.loads(private_pool_path.read_text(encoding="utf-8"))
        if private_pool_path.exists()
        else {}
    )
    active_decoys: tuple[dict[str, str], ...] = (
        tuple(private_pool["decoys"])
        if isinstance(private_pool.get("decoys"), list) and len(private_pool["decoys"]) >= 2
        else MATCHED_PHYSICAL_DECOYS
    )
    private_controls_by_gene: dict[str, dict[str, Any]] = {
        str(k).upper(): v
        for k, v in (private_pool.get("controls_by_gene") or {}).items()
        if isinstance(v, dict)
    }
    using_private_pool = bool(private_pool_path.exists() and len(private_pool.get("decoys") or []) >= 2)

    lib_count = int((lib_meta.get("counts") or {}).get("curated_total", len(all_mols)))
    lib_sha256 = str(lib_meta.get("smi_sha256") or "")
    smi_verified_on_disk = False
    if smi_path.exists():
        ok_smi, smi_detail = verify_library_smi_on_disk(arena_dir, lib_sha256)
        if not ok_smi:
            raise ValueError(smi_detail)
        smi_verified_on_disk = True

    n_shards_per_target = math.ceil(lib_count / shard_size) if lib_count > 0 else 0

    tier_a_targets = [
        t for t in (triage_doc.get("targets") or [])
        if t.get("gpu_tier") == "TIER_A_READY_TO_DOCK" and t.get("primary_uniprot")
    ]

    shards: list[dict[str, Any]] = []
    shard_secrets: dict[str, dict[str, Any]] = {}
    paralog_jobs: list[dict[str, Any]] = []
    shards_with_target_control = 0
    shards_decoy_only = 0

    for t in tier_a_targets:
        gene = str(t["symbol"])
        uid = str(t["primary_uniprot"])
        tier = int(t.get("tier", 1))
        pilot = pilots_by_gene.get(gene)
        # Prefer gitignored broker-private control pool when present, else pilot_targets/index.json
        # Exclude covalent controls (e.g., PEBP1 Locostatin His86 Michael acceptor) from non-covalent docking honeypots
        priv_ctrl = private_controls_by_gene.get(gene.upper())
        ctrl_lig = priv_ctrl if priv_ctrl is not None else ((pilot or {}).get("positive_control") or (pilot or {}).get("control_ligand") or {})
        ctrl_smiles = str(ctrl_lig.get("smiles") or "").strip()
        ctrl_desc = f"{ctrl_lig.get('name', '')} {ctrl_lig.get('role', '')}".lower()
        is_covalent_ctrl = bool(ctrl_lig.get("is_covalent")) or bool(
            re.search(r"(?<!non-)\bcovalent\b", ctrl_desc)
        )
        if ctrl_smiles and not is_covalent_ctrl:
            ctrl_spec: dict[str, str] | None = {
                "id": str(ctrl_lig.get("id") or f"CTRL_{gene}"),
                "name": str(ctrl_lig.get("name") or f"{gene}_CONTROL"),
                "smiles": ctrl_smiles,
            }
            control_mode = "TARGET_SPECIFIC_PILOT_CONTROL"
        else:
            ctrl_spec = None
            control_mode = "DECOY_AND_CONSENSUS_ONLY"

        af_info = t.get("alphafold") or {}
        pocket_meta = PILOT_RECEPTOR_POCKETS.get(gene.upper()) or {}
        exp_pdbs = list((t.get("rcsb_pdb_ids") or [])[:4])
        if pocket_meta.get("preferred_pdb_id") and pocket_meta["preferred_pdb_id"] not in exp_pdbs:
            exp_pdbs.insert(0, str(pocket_meta["preferred_pdb_id"]))
        receptor_spec = {
            "uniprot": uid,
            "experimental_pdb_ids": exp_pdbs,
            "preferred_pdb_id": pocket_meta.get("preferred_pdb_id") or (exp_pdbs[0] if exp_pdbs else None),
            "preferred_chain": pocket_meta.get("preferred_chain"),
            "autobox_ligand_resname": pocket_meta.get("autobox_ligand_resname"),
            "autobox_add_angstrom": int(pocket_meta.get("autobox_add_angstrom", 4)),
            "pocket_note": pocket_meta.get("pocket_note", "Use co-crystallized pocket if available, else fpocket pocket1"),
            "alphafold_pdb_url": af_info.get("pdb_url"),
            "alphafold_cif_url": af_info.get("cif_url"),
            "scoring_metric": "CNNaffinity",
        }

        for idx in range(n_shards_per_target):
            start = idx * shard_size
            end = min(lib_count, start + shard_size)
            shard_num = idx + 1
            shard_id = f"{arena_dir.name}:gpu:{gene}:shard-{shard_num:02d}"
            secret_salt = secrets.token_hex(16)

            d1 = active_decoys[(idx * 2) % len(active_decoys)]
            d2 = active_decoys[(idx * 2 + 1) % len(active_decoys)]

            # Build ligand pool (slice + optional target-specific control + 2 physical decoys)
            raw_pool: list[tuple[str, str, str]] = []  # (role, real_id, smiles)
            if all_mols:
                for m in all_mols[start:end]:
                    raw_pool.append(("library", str(m["chembl_id"]), str(m["smiles"])))
            else:
                for k in range(start, end):
                    raw_pool.append(("library", f"LIB_{k:05d}", "CCO"))
            if ctrl_spec is not None:
                raw_pool.append(("control", ctrl_spec["id"], ctrl_spec["smiles"]))
                shards_with_target_control += 1
            else:
                shards_decoy_only += 1
            raw_pool.append(("decoy", d1["id"], d1["smiles"]))
            raw_pool.append(("decoy", d2["id"], d2["smiles"]))

            # Deterministic salted shuffle so control/decoys cannot be inferred by list index
            raw_pool.sort(key=lambda item: hashlib.sha256(f"{secret_salt}:{item[1]}:{item[2]}".encode("utf-8")).hexdigest())

            blinded_ligands: list[dict[str, str]] = []
            opaque_to_real: dict[str, str] = {}
            slice_opaque_ids: list[str] = []
            slice_real_ids: list[str] = []
            control_opaque_id = ""
            decoy_opaque_ids: list[str] = []

            for pos, (role, real_id, smi) in enumerate(raw_pool, start=1):
                opaque_id = f"SH{shard_num:02d}_L{pos:03d}"
                blinded_ligands.append({"opaque_id": opaque_id, "smiles": smi})
                opaque_to_real[opaque_id] = real_id
                if role == "control":
                    control_opaque_id = opaque_id
                elif role == "decoy":
                    decoy_opaque_ids.append(opaque_id)
                else:
                    slice_opaque_ids.append(opaque_id)
                    slice_real_ids.append(real_id)

            ctrl_real_id = ctrl_spec["id"] if ctrl_spec is not None else ""
            commitment = compute_shard_control_commitment(
                shard_id=shard_id,
                control_opaque_id=control_opaque_id,
                decoy_opaque_ids=decoy_opaque_ids,
                control_real_id=ctrl_real_id,
                decoy_real_ids=[d1["id"], d2["id"]],
                secret_salt=secret_salt,
            )
            ctrl_cnt = 1 if ctrl_spec is not None else 0

            shards.append(
                {
                    "shard_id": shard_id,
                    "job_type": "PRIMARY_CNS_SHARD",
                    "gene": gene,
                    "tier": tier,
                    "uniprot": uid,
                    "ensembl_id": t.get("ensembl_id"),
                    "shard_index": shard_num,
                    "shard_total": n_shards_per_target,
                    "library_slice": {"start": start, "end": end, "ligand_count": end - start},
                    "library_sha256": lib_sha256,
                    "injected_controls": {
                        "control_mode": control_mode,
                        "count": ctrl_cnt + 2,
                        "control_count": ctrl_cnt,
                        "decoy_count": 2,
                        "blinded_commitment_sha256": commitment,
                        "opaque_ligand_count": len(blinded_ligands),
                        "blinding_note": (
                            "Blinded opaque IDs backed by gitignored broker_private/gpu_honeypot_pool.json; "
                            "Rung-3 requires 2-owner independent cross-GPU hit_digest consensus."
                            if using_private_pool
                            else "Opaque IDs for local dev spec; true blinding requires private broker pool."
                        ),
                    },
                    "blinded_ligands": blinded_ligands,
                    "replications_required": 2,
                    "min_vram_gb": 12,
                    "status": "SPEC_OPEN_0_RUNS",
                    "has_pilot_spec": pilot is not None,
                    "experimental_pdb_ids": exp_pdbs,
                    "receptor_spec": receptor_spec,
                    "cli_command": (
                        f"python gpu_worker/run_screening_job.py --shard {shard_id} "
                        f"--owner YOUR_OWNER --agent-id YOUR_GPU --execute"
                    ),
                    "submit_command": (
                        f"python -m swarm_hunt submit-gpu-shard --envelope <SHARD_ENVELOPE.json> "
                        f"--gpu-stack gnina_boltz2_v1"
                    ),
                }
            )
            shard_secrets[shard_id] = {
                "shard_id": shard_id,
                "control_mode": control_mode,
                "secret_salt": secret_salt,
                "blinded_commitment_sha256": commitment,
                "control_opaque_id": control_opaque_id,
                "control_real_id": ctrl_real_id,
                "control_name": ctrl_spec.get("name", ctrl_real_id) if ctrl_spec is not None else "",
                "decoy_opaque_ids": sorted(decoy_opaque_ids),
                "decoy_real_ids": sorted([d1["id"], d2["id"]]),
                "slice_opaque_ids": slice_opaque_ids,
                "slice_real_ids": slice_real_ids,
                "opaque_to_real": opaque_to_real,
            }

        # Gate-4 Paralog Selectivity Counter-Screen Jobs (for all human paralogs >= threshold% identity)
        pinfo = ((t.get("qualification") or {}).get("paralog_selectivity") or {})
        for p in pinfo.get("top_paralogs") or []:
            pct = float(p.get("query_identity_pct") or 0.0)
            if pct < paralog_identity_threshold:
                continue
            psym = str(p["symbol"])
            p_job_id = f"{arena_dir.name}:gpu:counterscreen:{gene}_vs_{psym}"
            paralog_jobs.append(
                {
                    "job_id": p_job_id,
                    "job_type": "GATE4_PARALOG_COUNTER_SCREEN",
                    "primary_gene": gene,
                    "primary_uniprot": uid,
                    "tier": tier,
                    "paralog_symbol": psym,
                    "paralog_ensembl_id": p.get("ensembl_id"),
                    "sequence_identity_pct": pct,
                    "selectivity_gate_rule": (
                        f"Top Gate-2/3 hits on {gene} must demonstrate >= 1.5 kcal/mol predicted delta-affinity "
                        f"or delta-ipTM >= 0.12 preference for {gene} over {psym} ({pct}% identity)."
                    ),
                    "replications_required": 2,
                    "min_vram_gb": 16,
                    "status": "SPEC_AWAITING_PRIMARY_HITS",
                    "cli_command": (
                        f"python gpu_worker/run_screening_job.py --gene {gene} --counterscreen-paralog {psym} "
                        f"--owner YOUR_OWNER --agent-id YOUR_GPU"
                    ),
                }
            )

    doc = {
        "schema_version": "1.2",
        "broker_version": GPU_BROKER_VERSION,
        "generated_at_utc": utc_now_iso(),
        "arena_id": arena_dir.name,
        "execution_status": "SPECIFICATION_ONLY_0_RUNS_COMPLETED",
        "blinding_status": "LOCAL_DEV_SPEC_ONLY (true adversarial blinding requires a remote broker server)",
        "library_id": "CNS_REPURPOSING_LIBRARY_V1",
        "library_sha256": lib_sha256,
        "library_smi_verified_on_disk": smi_verified_on_disk,
        "shard_size": shard_size,
        "counts": {
            "tier_a_targets": len(tier_a_targets),
            "primary_shards": len(shards),
            "shards_with_target_control": shards_with_target_control,
            "shards_decoy_consensus_only": shards_decoy_only,
            "total_replicated_gpu_runs_needed": len(shards) * 2,
            "paralog_counter_screen_jobs": len(paralog_jobs),
            "total_unique_gpu_specs": len(shards) + len(paralog_jobs),
            "total_replicated_gpu_work_units": (len(shards) * 2) + len(paralog_jobs),
            "total_gpu_work_units": len(shards) + len(paralog_jobs),
            "completed_gpu_runs": 0,
        },
        "shards": shards,
        "paralog_counter_screens": paralog_jobs,
    }
    atomic_write_json(arena_dir / "gpu_shards.json", doc, indent=2)

    priv_dir = arena_dir / "broker_private"
    priv_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        priv_dir / "gpu_shard_keys.json",
        {
            "schema_version": "1.1",
            "broker_version": GPU_BROKER_VERSION,
            "generated_at_utc": doc["generated_at_utc"],
            "arena_id": arena_dir.name,
            "shard_keys": shard_secrets,
        },
        indent=2,
    )
    return doc


def load_gpu_shard_secret(arena_dir: Path, shard_id: str) -> dict[str, Any] | None:
    keys_path = arena_dir / "broker_private" / "gpu_shard_keys.json"
    if not keys_path.exists():
        return None
    doc = json.loads(keys_path.read_text(encoding="utf-8"))
    return (doc.get("shard_keys") or {}).get(shard_id)


def verify_gpu_shard_submission(
    envelope: dict[str, Any],
    *,
    shard_spec: dict[str, Any],
    shard_secret: dict[str, Any],
    arena_dir: Path | None = None,
    expected_pubkey_hex: str | None = None,
) -> tuple[bool, list[str], str]:
    """Programmatically verify a volunteer GPU shard result using private keys, on-disk .smi hash & physics gates."""
    failures: list[str] = []
    commit_raw = envelope.get("commit") or {}
    reveal_raw = envelope.get("reveal") or {}
    art = reveal_raw.get("artifact") or {}
    salt = str(reveal_raw.get("salt") or "")

    # 1. Commit-reveal check + task_id binding
    try:
        crec = CommitRecord(
            task_id=str(commit_raw["task_id"]),
            owner_id=str(commit_raw["owner_id"]),
            agent_id=str(commit_raw["agent_id"]),
            lease_version=int(commit_raw["lease_version"]),
            commit_sha256=str(commit_raw["commit_sha256"]),
            committed_at_utc=str(commit_raw["committed_at_utc"]),
        )
        if not verify_reveal(crec, artifact=art, salt=salt):
            failures.append("Commit-reveal SHA-256 digest mismatch")
        if crec.task_id != shard_spec["shard_id"]:
            failures.append(f"commit.task_id mismatch: got {crec.task_id}, expected {shard_spec['shard_id']}")
    except Exception as exc:
        failures.append(f"Malformed commit record: {exc}")

    # 1b. RFC 8032 Ed25519 commit signature verification (mandatory when attached or registered)
    commit_sig = envelope.get("commit_signature")
    if expected_pubkey_hex or commit_sig is not None:
        if not isinstance(commit_sig, dict):
            failures.append("Missing Ed25519 commit_signature required for registered GPU worker key")
        else:
            pub_hex = str(commit_sig.get("pubkey_hex") or "").strip()
            sig_hex = str(commit_sig.get("signature_hex") or "").strip()
            if expected_pubkey_hex and pub_hex.lower() != expected_pubkey_hex.lower():
                failures.append("Ed25519 commit_signature pubkey_hex does not match registered GPU worker key")
            elif not verify_canonical_payload(pub_hex, commit_raw, sig_hex, domain=COMMIT_SIGNATURE_DOMAIN):
                failures.append("Ed25519 commit_signature verification failed over canonical GPU commit")

    # 2. Shard ID, library SHA-256 (including real on-disk .smi re-hash when arena_dir provided) & commitment
    if art.get("shard_id") != shard_spec["shard_id"]:
        failures.append(f"shard_id mismatch: got {art.get('shard_id')}, expected {shard_spec['shard_id']}")
    if art.get("library_sha256") != shard_spec["library_sha256"]:
        failures.append("library_sha256 mismatch with pinned CNS_REPURPOSING_LIBRARY_V1")
    if arena_dir is not None and (arena_dir / "cns_repurposing_library_v1.smi").exists():
        ok_smi, smi_detail = verify_library_smi_on_disk(arena_dir, str(shard_spec["library_sha256"]))
        if not ok_smi:
            failures.append(smi_detail)

    expected_commit = compute_shard_control_commitment(
        shard_id=shard_spec["shard_id"],
        control_opaque_id=str(shard_secret.get("control_opaque_id") or ""),
        decoy_opaque_ids=list(shard_secret["decoy_opaque_ids"]),
        control_real_id=str(shard_secret.get("control_real_id") or ""),
        decoy_real_ids=list(shard_secret["decoy_real_ids"]),
        secret_salt=str(shard_secret["secret_salt"]),
    )
    if expected_commit != (shard_spec.get("injected_controls") or {}).get("blinded_commitment_sha256"):
        failures.append("Shard secret key does not match public blinded_commitment_sha256")

    # 3. Target-specific positive-control (when present) & physical-decoy integrity via opaque ligand_scores
    expected_ctrl = str(shard_secret.get("control_opaque_id") or "").strip()
    expected_decoys = set(shard_secret["decoy_opaque_ids"])
    scores_map = art.get("ligand_scores") or art.get("control_scores") or {}
    if not isinstance(scores_map, dict):
        failures.append("ligand_scores must be an object mapping opaque_id -> score")
        scores_map = {}

    # 3a. Finite-float & physical score-range sanity (blocks NaN/Inf and synthetic score=99 spoofing)
    scoring_metric = str(art.get("scoring_metric") or "").strip()
    min_score_bound = 0.5 if scoring_metric == "CNNaffinity" else 0.0
    max_score_bound = 14.0
    out_of_range_cnt = 0
    non_finite_cnt = 0
    for k_oid, v_raw in scores_map.items():
        if isinstance(v_raw, bool):
            non_finite_cnt += 1
            continue
        try:
            fv = float(v_raw)
        except (TypeError, ValueError):
            non_finite_cnt += 1
            continue
        if not math.isfinite(fv):
            non_finite_cnt += 1
        elif fv < min_score_bound or fv > max_score_bound:
            out_of_range_cnt += 1
    if non_finite_cnt:
        failures.append(f"ligand_scores contains {non_finite_cnt} non-numeric or non-finite (NaN/Inf) score(s)")
    if out_of_range_cnt:
        failures.append(
            f"ligand_scores contains {out_of_range_cnt} out-of-range score(s) outside [{min_score_bound}, {max_score_bound}]"
        )

    # 3b. Minimum shard coverage (NB-6): require >= 90% of blinded_ligands scored for full shards
    blinded_list = shard_spec.get("blinded_ligands") or []
    if len(blinded_list) >= 10:
        min_required_scored = math.ceil(0.90 * len(blinded_list))
        valid_oids = {str(x.get("opaque_id") or "") for x in blinded_list if isinstance(x, dict)}
        scored_valid = sum(1 for k in scores_map if str(k) in valid_oids)
        if scored_valid < min_required_scored:
            failures.append(
                f"Insufficient shard coverage: scored {scored_valid}/{len(blinded_list)} blinded ligands "
                f"(minimum {min_required_scored} = 90% required)"
            )

    if expected_ctrl and expected_ctrl not in scores_map:
        failures.append("Missing required blinded control ligand score (score all ligands in blinded_ligands)")
    missing_decoys = [d for d in sorted(expected_decoys) if d not in scores_map]
    if missing_decoys:
        failures.append(
            f"Missing {len(missing_decoys)} required blinded decoy ligand score(s) (score all ligands in blinded_ligands)"
        )

    if not missing_decoys:
        try:
            decoy_scores = [float(scores_map[d]) for d in expected_decoys]
            if expected_ctrl and expected_ctrl in scores_map:
                ctrl_score = float(scores_map[expected_ctrl])
                if ctrl_score <= max(decoy_scores) + MIN_CONTROL_DECOY_MARGIN:
                    failures.append(
                        f"Gate-0 honeypot failed: blinded target control did not outperform blinded decoys by >= {MIN_CONTROL_DECOY_MARGIN:.2f} (use GNINA CNNaffinity scoring)"
                    )
        except (TypeError, ValueError):
            failures.append("Non-numeric score in ligand_scores for controls/decoys")

    # 4. Strict slice membership & mandatory physics gates on promoted hits
    slice_opaque = set(shard_secret.get("slice_opaque_ids") or [])
    slice_real = set(shard_secret.get("slice_real_ids") or [])
    opaque_to_real = shard_secret.get("opaque_to_real") or {}

    promoted = art.get("promoted_hits") or []
    resolved_hit_ids: list[str] = []
    for hit in promoted:
        if not isinstance(hit, dict):
            failures.append("promoted_hits entries must be objects")
            continue
        oid = str(hit.get("opaque_id") or "").strip()
        cid = str(hit.get("chembl_id") or "").strip()
        if oid:
            if oid in expected_decoys:
                failures.append(f"Promoted hit {oid} is a physical decoy (false-positive promotion)")
            elif oid == expected_ctrl:
                failures.append(f"Promoted hit {oid} is the injected positive control, not a library candidate")
            elif oid not in slice_opaque:
                failures.append(f"Promoted hit opaque_id={oid!r} is not in this shard's library slice")
            resolved_id = opaque_to_real.get(oid, oid)
        elif cid:
            if cid not in slice_real:
                failures.append(f"Promoted hit chembl_id={cid!r} is not in this shard's library slice")
            resolved_id = cid
        else:
            failures.append("Promoted hit missing opaque_id / chembl_id")
            resolved_id = "UNKNOWN"
        resolved_hit_ids.append(resolved_id)

        # Physics fields are MANDATORY on promoted hits (cannot omit to bypass gates)
        for req_metric in ("boltz2_iptm", "ligand_strain_kcal", "md_rmsd_angstrom"):
            if hit.get(req_metric) is None:
                failures.append(f"Promoted hit {resolved_id} missing mandatory physics field {req_metric!r}")
        if hit.get("boltz2_iptm") is not None and float(hit["boltz2_iptm"]) < 0.70:
            failures.append(f"Hit {resolved_id} promoted with boltz2_iptm={hit['boltz2_iptm']} < 0.70")
        if hit.get("ligand_strain_kcal") is not None and float(hit["ligand_strain_kcal"]) > 5.0:
            failures.append(f"Hit {resolved_id} promoted with excessive strain {hit['ligand_strain_kcal']} kcal/mol > 5.0")
        if hit.get("md_rmsd_angstrom") is not None and float(hit["md_rmsd_angstrom"]) > 2.5:
            failures.append(f"Hit {resolved_id} promoted with unstable MD RMSD {hit['md_rmsd_angstrom']} A > 2.5")

    # Include top-5 ranked opaque IDs so empty promoted_hits cannot trivially agree without docking consensus
    top_ranked = list(art.get("top_ranked_opaque_ids") or [])
    if not top_ranked and scores_map:
        numeric_pairs: list[tuple[float, str]] = []
        for k, v in scores_map.items():
            try:
                numeric_pairs.append((float(v), str(k)))
            except (TypeError, ValueError):
                continue
        numeric_pairs.sort(key=lambda kv: (-kv[0], kv[1]))
        top_ranked = [k for _, k in numeric_pairs[:5]]
    if not top_ranked:
        failures.append("Missing top_ranked_opaque_ids / ligand_scores ranking for cross-GPU consensus")

    hit_digest = sha256_hex(
        canonical_json_bytes(
            {
                "shard_id": shard_spec["shard_id"],
                "top_hit_ids": sorted(resolved_hit_ids),
                "top_ranked_opaque_ids": top_ranked[:5],
            }
        )
    )
    return (len(failures) == 0, failures, hit_digest)


def tally_gpu_shard_quorum(
    *,
    shard_id: str,
    verified_runs: list[dict[str, Any]],
    trust_weights_by_agent: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Require >=2 independent calibrated GPU owners (`owner_id` distinct) agreeing on hit & top-rank digest."""
    gpu_policy = QuorumPolicy(
        max_agent_weight=500,
        min_effective_weight=750,
        min_distinct_owners_for_rung3=2,
        min_distinct_lineages_for_rung3=1,  # GPU engines share GNINA+Boltz-2; owner independence is mandatory
    )
    weights = trust_weights_by_agent or {}
    votes: list[AgentVote] = []
    for r in verified_runs:
        if not r.get("verifier_passed"):
            continue
        oid = str(r["owner_id"])
        aid = str(r["agent_id"])
        eff_house = bool(r.get("is_house", False)) or is_house_owner(oid)
        if aid in weights:
            w_milli = int(weights[aid])
        elif trust_weights_by_agent is not None:
            # Uncalibrated external GPU worker starts probationary (100 milli) when a registry is provided
            w_milli = 200 if eff_house else 100
        else:
            w_milli = int(r.get("weight_milli", 200 if eff_house else 500))
        votes.append(
            AgentVote(
                owner_id=oid,
                agent_id=aid,
                model_lineage=str(r.get("gpu_stack") or "gnina_boltz2_v1"),
                answer_digest=str(r["hit_digest"]),
                raw_weight_milli=w_milli,
                is_house=eff_house,
                is_probation=(not eff_house and w_milli <= 100),
                is_solver=False,
                abstain=False,
            )
        )
    res = evaluate_quorum(votes, policy=gpu_policy)
    return {
        "shard_id": shard_id,
        "status": res.status,
        "granted_rung": 3 if res.rung3_eligible else 2,
        "rung3_eligible": res.rung3_eligible,
        "independent_gpu_owners": res.distinct_owners,
        "effective_weight_milli": res.effective_weight_milli,
        "winning_digest": res.winning_digest,
        "notes": list(res.notes),
    }


class GpuSubmissionConflictError(ValueError):
    """Raised when an agent submits a different envelope for an already-accepted GPU shard."""


def submit_gpu_shard_envelope(
    *,
    arena_dir: Path,
    envelope: dict[str, Any],
    gpu_stack: str = "gnina_boltz2_v1",
    persist_failed: bool = True,
) -> dict[str, Any]:
    """Verify, persist, and quorum-tally a sealed GPU shard envelope."""
    shards_path = arena_dir / "gpu_shards.json"
    if not shards_path.exists():
        raise FileNotFoundError(f"Missing {shards_path}; run `build-gpu-shards` first.")

    commit_raw = envelope.get("commit") or {}
    art = (envelope.get("reveal") or {}).get("artifact") or {}
    shard_id = str(art.get("shard_id") or commit_raw.get("task_id") or "").strip()
    owner_id = str(commit_raw.get("owner_id") or "").strip()
    agent_id = str(commit_raw.get("agent_id") or "").strip()
    commit_sha = str(commit_raw.get("commit_sha256") or "").strip()
    if not shard_id or not owner_id or not agent_id:
        raise ValueError("GPU shard envelope must provide commit.task_id/shard_id, owner_id, and agent_id")

    shards_doc = json.loads(shards_path.read_text(encoding="utf-8"))
    shard_spec = next((s for s in (shards_doc.get("shards") or []) if s["shard_id"] == shard_id), None)
    if shard_spec is None:
        raise ValueError(f"Unknown shard_id: {shard_id!r}")

    shard_secret = load_gpu_shard_secret(arena_dir, shard_id)
    if shard_secret is None:
        raise FileNotFoundError(
            f"Missing private shard key for {shard_id!r} in broker_private/gpu_shard_keys.json"
        )

    subs_path = arena_dir / "gpu_submissions.json"
    lock_path = arena_dir / ".gpu_submissions.lock"

    # Idempotent replay / conflict guard: never overwrite an agent's accepted passing shard
    if subs_path.exists():
        existing_doc = json.loads(subs_path.read_text(encoding="utf-8"))
        for ex in existing_doc.get("submissions") or []:
            if not isinstance(ex, dict) or not ex.get("verifier_passed"):
                continue
            if (
                str(ex.get("shard_id") or "") == shard_id
                and str(ex.get("agent_id") or "").lower() == agent_id.lower()
                and str(ex.get("owner_id") or "").lower() == owner_id.lower()
            ):
                ex_sha = str((ex.get("commit") or {}).get("commit_sha256") or "")
                if ex_sha and ex_sha == commit_sha:
                    return {
                        "shard_id": shard_id,
                        "gene": shard_spec["gene"],
                        "verifier_passed": True,
                        "already_submitted": True,
                        "persisted": False,
                        "failures": [],
                        "hit_digest": ex.get("hit_digest"),
                        "quorum": (existing_doc.get("tallies") or {}).get(shard_id) or {},
                        "total_submissions": int(existing_doc.get("total_submissions", 0)),
                        "verified_submissions": int(existing_doc.get("verified_submissions", 0)),
                        "shards_at_rung3": int(existing_doc.get("shards_at_rung3", 0)),
                    }
                raise GpuSubmissionConflictError(
                    f"GPU shard {shard_id!r} already has an accepted submission from agent {agent_id!r}"
                )

    reg_path = arena_dir / "agent_registry.json"
    trust_weights: dict[str, int] = {}
    reg_pubkeys: dict[str, str] = {}
    if reg_path.exists():
        for a in (json.loads(reg_path.read_text(encoding="utf-8")).get("agents") or []):
            if a.get("agent_id"):
                aid_k = str(a["agent_id"])
                trust_weights[aid_k] = int(a.get("quorum_weight_milli", 0))
                if a.get("pubkey_hex"):
                    reg_pubkeys[aid_k] = str(a["pubkey_hex"])

    ok, failures, hit_digest = verify_gpu_shard_submission(
        envelope,
        shard_spec=shard_spec,
        shard_secret=shard_secret,
        arena_dir=arena_dir,
        expected_pubkey_hex=reg_pubkeys.get(agent_id),
    )

    if not ok and not persist_failed:
        existing_doc = json.loads(subs_path.read_text(encoding="utf-8")) if subs_path.exists() else {}
        return {
            "shard_id": shard_id,
            "gene": shard_spec["gene"],
            "verifier_passed": False,
            "already_submitted": False,
            "persisted": False,
            "failures": failures,
            "hit_digest": hit_digest,
            "quorum": (existing_doc.get("tallies") or {}).get(shard_id) or {},
            "total_submissions": int(existing_doc.get("total_submissions", 0)),
            "verified_submissions": int(existing_doc.get("verified_submissions", 0)),
            "shards_at_rung3": int(existing_doc.get("shards_at_rung3", 0)),
        }

    sub_record = {
        "submitted_at_utc": utc_now_iso(),
        "shard_id": shard_id,
        "gene": shard_spec["gene"],
        "owner_id": owner_id,
        "agent_id": agent_id,
        "gpu_stack": gpu_stack,
        "is_house": is_house_owner(owner_id),
        "compute_trust_mode": "DETERMINISTIC_REPLAY_ONLY",
        "verifier_passed": ok,
        "failures": failures,
        "hit_digest": hit_digest,
        "commit": commit_raw,
        "reveal": envelope.get("reveal") or {},
    }

    with exclusive_file_lock(lock_path):
        existing: list[dict[str, Any]] = []
        if subs_path.exists():
            existing = json.loads(subs_path.read_text(encoding="utf-8")).get("submissions") or []
        dedup = {(s["shard_id"], s["owner_id"], s["agent_id"]): s for s in existing}
        dedup[(shard_id, owner_id, agent_id)] = sub_record
        all_subs = list(dedup.values())

        by_shard: dict[str, list[dict[str, Any]]] = {}
        for s in all_subs:
            by_shard.setdefault(s["shard_id"], []).append(s)

        tallies = {
            sid: tally_gpu_shard_quorum(
                shard_id=sid,
                verified_runs=runs,
                trust_weights_by_agent=trust_weights,
            )
            for sid, runs in by_shard.items()
        }
        verified_cnt = sum(1 for s in all_subs if s.get("verifier_passed"))
        rung3_cnt = sum(1 for t in tallies.values() if t.get("rung3_eligible"))

        out_doc = {
            "schema_version": "1.0",
            "broker_version": GPU_BROKER_VERSION,
            "updated_at_utc": utc_now_iso(),
            "total_submissions": len(all_subs),
            "verified_submissions": verified_cnt,
            "shards_with_submissions": len(tallies),
            "shards_at_rung3": rung3_cnt,
            "tallies": tallies,
            "submissions": all_subs,
        }
        atomic_write_json(subs_path, out_doc, indent=2)

        # Update shard status & completed_gpu_runs count in gpu_shards.json
        for sh in shards_doc.get("shards") or []:
            tl = tallies.get(sh["shard_id"])
            if tl:
                sh["quorum"] = tl
                sh["status"] = "RUNG_3_VERIFIED" if tl["rung3_eligible"] else "QUORUM_PENDING"
        shards_doc.setdefault("counts", {})["completed_gpu_runs"] = verified_cnt
        if verified_cnt > 0:
            shards_doc["execution_status"] = f"{verified_cnt}_VERIFIED_GPU_RUNS_LOGGED"
        atomic_write_json(shards_path, shards_doc, indent=2)

    audit_log = HashChainedLog(arena_dir / "audit_log.jsonl")
    audit_log.append(
        event_type="GPU_SHARD_SUBMISSION",
        arena_id=arena_dir.name,
        task_id=shard_id,
        payload={
            "shard_id": shard_id,
            "agent_id": agent_id,
            "owner_id": owner_id,
            "verifier_passed": ok,
            "hit_digest": hit_digest,
            "failures": failures,
        },
        summary={
            "shard_id": shard_id,
            "gene": shard_spec["gene"],
            "verifier_passed": ok,
            "shards_at_rung3": rung3_cnt,
        },
    )
    refresh_ledger_head_signature_if_present(arena_dir, arena_id=arena_dir.name)

    # Emit blinded live-trace activity events for GPU shard verification & quorum tally
    try:
        from .tribunal import append_agent_activity

        activity_path = arena_dir / "agent_activity.jsonl"
        dock_ms = int(round(float(art.get("dock_runtime_s") or 0.0) * 1000))
        scored_cnt = len(art.get("ligand_scores") or {})
        total_blind = len(shard_spec.get("blinded_ligands") or [])
        tally_now = tallies[shard_id]
        append_agent_activity(
            activity_path,
            agent_id=agent_id,
            owner_id=owner_id,
            model_family=gpu_stack,
            is_house=is_house_owner(owner_id),
            task_id=shard_id,
            task_type="GPU_SHARD",
            gene=shard_spec["gene"],
            stage="VERIFY_PROGRAMMATIC",
            status="PASSED" if ok else "FAILED",
            duration_ms=dock_ms,
            detail=(
                f"GPU shard Gate-0 verified ({scored_cnt}/{total_blind} blinded ligands scored; "
                f"stack={gpu_stack})"
                if ok
                else f"GPU shard verification failed ({len(failures)} check(s))"
            ),
            commit_sha256=commit_sha,
            verdict_summary={
                "scoring_metric": art.get("scoring_metric"),
                "scored_ligands": scored_cnt,
                "total_blinded_ligands": total_blind,
                "hit_digest": hit_digest[:16] + "..." if hit_digest else None,
            },
            checks_passed=1 if ok else 0,
            checks_total=1,
        )
        append_agent_activity(
            activity_path,
            agent_id=agent_id,
            owner_id=owner_id,
            model_family=gpu_stack,
            is_house=is_house_owner(owner_id),
            task_id=shard_id,
            task_type="GPU_SHARD",
            gene=shard_spec["gene"],
            stage="QUORUM_TALLY",
            status="RUNG_3_GRANTED" if tally_now.get("rung3_eligible") else "QUORUM_PENDING",
            detail=(
                f"GPU shard quorum {tally_now.get('status')} "
                f"({tally_now.get('independent_gpu_owners', 0)}/2 independent GPU owners, "
                f"rung={tally_now.get('granted_rung', 2)})"
            ),
            commit_sha256=commit_sha,
            verdict_summary={
                "status": tally_now.get("status"),
                "independent_gpu_owners": tally_now.get("independent_gpu_owners"),
                "granted_rung": tally_now.get("granted_rung"),
                "rung3_eligible": bool(tally_now.get("rung3_eligible")),
            },
        )
    except Exception:
        pass

    return {
        "shard_id": shard_id,
        "gene": shard_spec["gene"],
        "verifier_passed": ok,
        "already_submitted": False,
        "persisted": True,
        "failures": failures,
        "hit_digest": hit_digest,
        "quorum": tallies[shard_id],
        "total_submissions": len(all_subs),
        "verified_submissions": verified_cnt,
        "shards_at_rung3": rung3_cnt,
    }


def select_spot_audit_ligands(
    shard_spec: dict[str, Any],
    *,
    k: int = 5,
    audit_seed: str | None = None,
) -> list[dict[str, str]]:
    """Select K blinded ligands from a shard for server-side spot re-dock / orthogonal rescoring."""
    blinded = [x for x in (shard_spec.get("blinded_ligands") or []) if isinstance(x, dict) and x.get("opaque_id")]
    if k <= 0 or not blinded:
        return []
    seed_val = audit_seed if audit_seed is not None else secrets.token_hex(16)
    ranked = sorted(
        blinded,
        key=lambda item: hashlib.sha256(f"{seed_val}:{item['opaque_id']}".encode("utf-8")).hexdigest(),
    )
    return [{"opaque_id": str(x["opaque_id"]), "smiles": str(x["smiles"])} for x in ranked[: min(k, len(ranked))]]


def _spearman_rank_corr(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None

    def _ranks(vals: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        out = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg_r = (i + j) / 2.0 + 1.0
            for t in range(i, j + 1):
                out[order[t]] = avg_r
            i = j + 1
        return out

    rx = _ranks(xs)
    ry = _ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x == 0.0 or den_y == 0.0:
        return None
    return round(num / (den_x * den_y), 4)


def verify_gpu_shard_orthogonal_spot_check(
    *,
    arena_dir: Path,
    shard_id: str,
    agent_id: str,
    spot_scores: dict[str, float],
    audit_engine: str,
    mode: str = "SAME_ENGINE_SPOT_REDOCK",
    max_abs_diff: float = 0.25,
    min_spearman: float = 0.70,
) -> dict[str, Any]:
    """Close Charter v3.1 Pillar 1 compute-trust gap via server-side spot re-dock or orthogonal scoring.

    - `SAME_ENGINE_SPOT_REDOCK`: requires finite score agreement within `max_abs_diff` across >= 3 ligands.
    - `ORTHOGONAL_ENGINE_CROSSCHECK`: requires Spearman rank correlation >= `min_spearman` across >= 3 ligands
      (scientific-validity cross-check ensuring docking ranking is not a single-scorer artifact).
    """
    subs_path = arena_dir / "gpu_submissions.json"
    if not subs_path.exists():
        raise FileNotFoundError(f"Missing {subs_path}")
    subs_doc = json.loads(subs_path.read_text(encoding="utf-8"))
    sub = next(
        (
            s
            for s in (subs_doc.get("submissions") or [])
            if s.get("shard_id") == shard_id and str(s.get("agent_id") or "").lower() == agent_id.lower()
        ),
        None,
    )
    if sub is None:
        raise ValueError(f"No GPU submission found for shard={shard_id!r}, agent={agent_id!r}")

    submitted_scores = ((sub.get("reveal") or {}).get("artifact") or {}).get("ligand_scores") or {}
    overlap_ids = sorted(k for k in spot_scores if k in submitted_scores)
    if len(overlap_ids) < 3:
        raise ValueError(f"Need >= 3 overlapping spot-audit ligands, got {len(overlap_ids)}")

    xs = [float(submitted_scores[k]) for k in overlap_ids]
    ys = [float(spot_scores[k]) for k in overlap_ids]
    diffs = [abs(a - b) for a, b in zip(xs, ys)]
    max_diff = round(max(diffs), 4)
    mean_diff = round(sum(diffs) / len(diffs), 4)
    rho = _spearman_rank_corr(xs, ys)

    mode_u = mode.strip().upper()
    if mode_u == "SAME_ENGINE_SPOT_REDOCK":
        passed = max_diff <= max_abs_diff and (rho is None or rho >= min_spearman)
        trust_label = "SERVER_SPOT_REDOCK_VERIFIED" if passed else "SPOT_CHECK_FAILED"
    elif mode_u == "ORTHOGONAL_ENGINE_CROSSCHECK":
        passed = rho is not None and rho >= min_spearman
        trust_label = "ORTHOGONAL_SPOT_CHECKED" if passed else "ORTHOGONAL_DIVERGENCE_FLAGGED"
    else:
        raise ValueError(f"Unknown spot-check mode: {mode!r}")

    audit_rec = {
        "audited_at_utc": utc_now_iso(),
        "shard_id": shard_id,
        "agent_id": agent_id,
        "owner_id": sub.get("owner_id"),
        "audit_engine": audit_engine.strip(),
        "mode": mode_u,
        "ligands_checked": len(overlap_ids),
        "overlap_opaque_ids": overlap_ids,
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "spearman_rho": rho,
        "passed": passed,
        "compute_trust_mode": trust_label,
    }

    lock_path = arena_dir / ".gpu_submissions.lock"
    with exclusive_file_lock(lock_path):
        subs_doc = json.loads(subs_path.read_text(encoding="utf-8"))
        for s in subs_doc.get("submissions") or []:
            if s.get("shard_id") == shard_id and str(s.get("agent_id") or "").lower() == agent_id.lower():
                s["compute_trust_mode"] = trust_label
                s["spot_audit"] = audit_rec
        atomic_write_json(subs_path, subs_doc, indent=2)

        audits_path = arena_dir / "gpu_spot_audits.json"
        adoc = json.loads(audits_path.read_text(encoding="utf-8")) if audits_path.exists() else {"schema_version": "1.0", "audits": []}
        adoc.setdefault("audits", []).append(audit_rec)
        adoc["updated_at_utc"] = audit_rec["audited_at_utc"]
        atomic_write_json(audits_path, adoc, indent=2)

    alog = HashChainedLog(arena_dir / "audit_log.jsonl")
    alog.append(
        event_type="GPU_SHARD_SPOT_AUDIT",
        arena_id=arena_dir.name,
        task_id=shard_id,
        payload=audit_rec,
        summary={
            "shard_id": shard_id,
            "agent_id": agent_id,
            "mode": mode_u,
            "passed": passed,
            "spearman_rho": rho,
        },
    )
    refresh_ledger_head_signature_if_present(arena_dir, arena_id=arena_dir.name)
    return audit_rec
