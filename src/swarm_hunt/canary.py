"""2-Minute PDE4B CR3 Isoform-Selectivity Mini-Canary & Rung-3 Replication Wedge.

Provides a fast (~2-minute on a free Colab T4 GPU), known-answer, open-verification
physics canary (`ptsd_2024:gpu:PDE4B:canary-01`) spanning 4 orders of magnitude in
experimental PDE4B vs PDE4D IC50 selectivity:
  - A-33 (CHEMBL1782306, 4MYQ co-ligand 19T):  61.9x PDE4B-selective (29.8 vs 1842.5 nM)
  - ROFLUMILAST (CHEMBL193240):                1.08x pan-PDE4         (1.00 vs 1.08 nM)
  - ZATOLMILAST (CHEMBL4541964, BPN14770):    0.0067x (148x PDE4D-selective; 2013 vs 13.6 nM)

Scientific & Quorum Guardrails:
  - Isoform-selectivity physics capability benchmark ONLY; zero clinical or PTSD therapeutic claims.
  - Determinism (bit-identical reruns by the same owner) != Rung-3 replication.
  - Rung 3 ticks ONLY when >= 2 distinct, operator-attested independent Ed25519 owners submit
    verified canary artifacts agreeing on the canonical replication digest.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from crosscheck_core.canonical import CommitRecord, canonical_json_bytes, sha256_hex, verify_reveal
from crosscheck_core.ledger import (
    HashChainedLog,
    atomic_write_json,
    exclusive_file_lock,
    refresh_ledger_head_signature_if_present,
)
from crosscheck_core.signing import verify_canonical_payload

from .gpu_broker import (
    COMMIT_SIGNATURE_DOMAIN,
    GpuSubmissionConflictError,
    tally_gpu_shard_quorum,
)
from .sources import is_house_owner, utc_now_iso

PDE4B_CANARY_VERSION = "swarm-hunt-pde4b-canary/1.0"

CANARY_COMPOUNDS: tuple[dict[str, Any], ...] = (
    {
        "chembl_id": "CHEMBL1782306",
        "name": "A-33",
        "role": "PDE4B_SELECTIVE",
        "smiles": "CCc1c(C)nc(-c2ccc(Cl)s2)nc1Nc1ccc(CC(=O)O)cc1",
        "pde4b_ic50_nm": 29.776,
        "pde4d_ic50_nm": 1842.525,
        "sr_4d_over_4b": 61.8793,
    },
    {
        "chembl_id": "CHEMBL193240",
        "name": "ROFLUMILAST",
        "role": "PAN_PDE4",
        "smiles": "O=C(Nc1c(Cl)cncc1Cl)c1ccc(OC(F)F)c(OCC2CC2)c1",
        "pde4b_ic50_nm": 0.995,
        "pde4d_ic50_nm": 1.079,
        "sr_4d_over_4b": 1.0848,
    },
    {
        "chembl_id": "CHEMBL4541964",
        "name": "ZATOLMILAST",
        "role": "PDE4D_SELECTIVE_REVERSE_CONTROL",
        "smiles": "O=C(O)Cc1ccc(Cc2cc(-c3cccc(Cl)c3)nc(C(F)(F)F)c2)cc1",
        "pde4b_ic50_nm": 2013.0,
        "pde4d_ic50_nm": 13.554,
        "sr_4d_over_4b": 0.0067,
    },
)


def canary_shard_id(arena_id: str = "ptsd_2024") -> str:
    return f"{arena_id}:gpu:PDE4B:canary-01"


def is_pde4b_canary_shard_id(shard_id: str) -> bool:
    return str(shard_id or "").strip().endswith(":gpu:PDE4B:canary-01")


def get_pde4b_canary_spec(arena_id: str = "ptsd_2024") -> dict[str, Any]:
    """Return the canonical, deterministic 2-minute PDE4B CR3 canary specification."""
    sid = canary_shard_id(arena_id)
    core = {
        "schema_version": "1.0",
        "canary_version": PDE4B_CANARY_VERSION,
        "arena_id": arena_id,
        "shard_id": sid,
        "task_id": sid,
        "task_type": "GPU_SHARD",
        "is_canary": True,
        "gene": "PDE4B",
        "paralog_counter_screen": "PDE4D",
        "scope_disclaimer": (
            "Isoform-selectivity physics capability canary only (zero clinical or PTSD therapeutic claims). "
            "PDE4B PTSD genetic direction is UNRESOLVED (PIP=0.035; GRIA1 holds stronger causal PTSD genetics). "
            "Nerandomilast (~8.9x in vitro) mitigates but does not eliminate PDE4D emesis (FDA NDA 218764 / EMA EPAR). "
            "Veterans Crisis Line: dial 988, then press 1."
        ),
        "receptors": {
            "PDE4B": {
                "pdb_id": "4MYQ",
                "chain": "A",
                "co_ligand": "19T",
                "autobox_add_angstrom": 4,
                "cr3_motif": "671-CQGLMEKFQF-680",
                "metals_required": ["MG:A:702", "ZN:A:703"],
            },
            "PDE4D": {
                "pdb_id": "4WCU",
                "chain": "B",
                "co_ligand": "3KQ",
                "autobox_add_angstrom": 4,
                "cr3_motif": "427-GQTEKFQFEL-436",
                "metals_required": ["ZN:B:501", "MG:B:502"],
            },
        },
        "compounds": [dict(c) for c in CANARY_COMPOUNDS],
        "expected_runtime_minutes_t4": 2,
        "rung3_rule": (
            "Rung 3 requires >= 2 distinct operator-attested independent Ed25519 owners agreeing on the "
            "canary replication digest. Single-owner reruns demonstrate determinism, NOT Rung-3 replication."
        ),
    }
    spec_sha = sha256_hex(canonical_json_bytes(core))
    return {**core, "canary_spec_sha256": spec_sha}


def get_pde4b_canary_schema(spec: dict[str, Any] | None = None) -> dict[str, Any]:
    sp = spec or get_pde4b_canary_spec()
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "task_type": "GPU_SHARD",
        "canary_mode": True,
        "submit_endpoint": "/api/v1/submissions/gpu-shard",
        "required_fields": [
            "shard_id",
            "canary_spec_sha256",
            "scoring_engine",
            "scoring_metric",
            "metals_retained",
            "cr3_retained",
            "pde4b_scores",
            "pde4d_scores",
        ],
        "optional_fields": ["delta_4b_minus_4d", "ranked_selectivity_order", "gpu_info", "elapsed_sec"],
        "field_schemas": {
            "shard_id": {"type": "string", "const": sp["shard_id"]},
            "canary_spec_sha256": {"type": "string", "const": sp["canary_spec_sha256"]},
            "scoring_engine": {"type": "string", "enum": ["gnina", "vina"]},
            "scoring_metric": {"type": "string", "enum": ["CNNaffinity", "Vina_neg_kcal"]},
            "metals_retained": {"type": "boolean", "const": True},
            "cr3_retained": {"type": "boolean", "const": True},
            "pde4b_scores": {"type": "object", "required": [c["chembl_id"] for c in CANARY_COMPOUNDS]},
            "pde4d_scores": {"type": "object", "required": [c["chembl_id"] for c in CANARY_COMPOUNDS]},
        },
        "example_shape": {
            "shard_id": sp["shard_id"],
            "canary_spec_sha256": sp["canary_spec_sha256"],
            "scoring_engine": "gnina",
            "scoring_metric": "CNNaffinity",
            "metals_retained": True,
            "cr3_retained": True,
            "pde4b_scores": {"CHEMBL1782306": 7.42, "CHEMBL193240": 7.15, "CHEMBL4541964": 6.21},
            "pde4d_scores": {"CHEMBL1782306": 6.80, "CHEMBL193240": 7.10, "CHEMBL4541964": 6.55},
        },
    }


def verify_pde4b_canary_submission(
    envelope: dict[str, Any],
    *,
    arena_id: str = "ptsd_2024",
    expected_pubkey_hex: str | None = None,
) -> tuple[bool, list[str], str]:
    """Deterministically verify an Ed25519-signed PDE4B CR3 mini-canary replication envelope."""
    spec = get_pde4b_canary_spec(arena_id)
    expected_sid = spec["shard_id"]
    expected_cids = [c["chembl_id"] for c in CANARY_COMPOUNDS]
    failures: list[str] = []

    commit_raw = envelope.get("commit") or {}
    reveal_raw = envelope.get("reveal") or {}
    art = reveal_raw.get("artifact") or {}
    salt = str(reveal_raw.get("salt") or "")

    # 1. Commit-reveal integrity & task_id binding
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
        if crec.task_id != expected_sid:
            failures.append(f"commit.task_id mismatch: got {crec.task_id!r}, expected {expected_sid!r}")
    except Exception as exc:
        failures.append(f"Malformed commit record: {exc}")

    # 2. RFC 8032 Ed25519 commit_signature verification
    commit_sig = envelope.get("commit_signature")
    if expected_pubkey_hex or commit_sig is not None:
        if not isinstance(commit_sig, dict):
            failures.append("Missing Ed25519 commit_signature required for canary submission")
        else:
            pub_hex = str(commit_sig.get("pubkey_hex") or "").strip()
            sig_hex = str(commit_sig.get("signature_hex") or "").strip()
            if expected_pubkey_hex and pub_hex.lower() != expected_pubkey_hex.lower():
                failures.append("Ed25519 commit_signature pubkey_hex does not match registered agent key")
            elif not verify_canonical_payload(pub_hex, commit_raw, sig_hex, domain=COMMIT_SIGNATURE_DOMAIN):
                failures.append("Ed25519 commit_signature verification failed over canonical canary commit")

    # 3. Spec hash, mandatory CR3 + Zn/Mg biophysical flags, engine/metric validation
    if art.get("shard_id") != expected_sid:
        failures.append(f"artifact.shard_id mismatch: got {art.get('shard_id')!r}, expected {expected_sid!r}")
    if art.get("canary_spec_sha256") != spec["canary_spec_sha256"]:
        failures.append("canary_spec_sha256 mismatch with canonical PDE4B CR3 canary specification")
    if art.get("metals_retained") is not True:
        failures.append("metals_retained must be true (ZN + MG catalytic ions are mandatory on intact 4MYQ/4WCU)")
    if art.get("cr3_retained") is not True:
        failures.append("cr3_retained must be true (CR3 helix is mandatory on intact 4MYQ Chain A / 4WCU Chain B)")

    engine = str(art.get("scoring_engine") or "").strip().lower()
    metric = str(art.get("scoring_metric") or "").strip()
    if engine not in ("gnina", "vina"):
        failures.append(f"Unsupported scoring_engine {engine!r} (expected 'gnina' or 'vina')")
    if metric not in ("CNNaffinity", "Vina_neg_kcal"):
        failures.append(f"Unsupported scoring_metric {metric!r} (expected 'CNNaffinity' or 'Vina_neg_kcal')")

    lo, hi = (0.5, 14.0) if metric == "CNNaffinity" else (0.5, 20.0)
    s4b = art.get("pde4b_scores")
    s4d = art.get("pde4d_scores")
    deltas: dict[str, float] = {}
    if not isinstance(s4b, dict) or not isinstance(s4d, dict):
        failures.append("Both pde4b_scores and pde4d_scores must be JSON objects mapping ChEMBL ID -> finite score")
    else:
        for label, smap in (("pde4b_scores", s4b), ("pde4d_scores", s4d)):
            for cid in expected_cids:
                if cid not in smap:
                    failures.append(f"Missing required canary compound {cid} in {label}")
                    continue
                raw_v = smap[cid]
                if isinstance(raw_v, bool):
                    failures.append(f"Boolean value not permitted for {cid} in {label}")
                    continue
                try:
                    fv = float(raw_v)
                except (TypeError, ValueError):
                    failures.append(f"Non-numeric score for {cid} in {label}")
                    continue
                if not math.isfinite(fv) or fv < lo or fv > hi:
                    failures.append(f"Score for {cid} in {label} ({fv}) outside physical range [{lo}, {hi}]")
        if not failures:
            for cid in expected_cids:
                deltas[cid] = round(float(s4b[cid]) - float(s4d[cid]), 4)

    ranked_order = [cid for cid, _ in sorted(deltas.items(), key=lambda kv: (-kv[1], kv[0]))]
    # Consensus digest binds the canary spec, scoring engine, and differential selectivity ordering
    # (tolerant to tiny GPU float jitter while strictly validating physical direction agreement).
    replication_digest = sha256_hex(
        canonical_json_bytes(
            {
                "shard_id": expected_sid,
                "canary_spec_sha256": spec["canary_spec_sha256"],
                "scoring_engine": engine,
                "scoring_metric": metric,
                "ranked_selectivity_order": ranked_order,
                "a33_beats_zatolmilast": bool(deltas.get("CHEMBL1782306", 0.0) > deltas.get("CHEMBL4541964", 0.0)),
            }
        )
    )
    return (len(failures) == 0, failures, replication_digest)


def submit_pde4b_canary_envelope(
    *,
    arena_dir: Path,
    envelope: dict[str, Any],
    gpu_stack: str = "gnina_canary_v1",
    persist_failed: bool = False,
) -> dict[str, Any]:
    """Verify, persist, and quorum-tally a sealed PDE4B canary replication envelope."""
    arena_id = arena_dir.name
    expected_sid = canary_shard_id(arena_id)
    commit_raw = envelope.get("commit") or {}
    art = (envelope.get("reveal") or {}).get("artifact") or {}
    shard_id = str(art.get("shard_id") or commit_raw.get("task_id") or "").strip()
    owner_id = str(commit_raw.get("owner_id") or "").strip()
    agent_id = str(commit_raw.get("agent_id") or "").strip()
    commit_sha = str(commit_raw.get("commit_sha256") or "").strip()
    if shard_id != expected_sid:
        raise ValueError(f"Expected PDE4B canary shard_id {expected_sid!r}, got {shard_id!r}")
    if not owner_id or not agent_id:
        raise ValueError("Canary envelope must provide commit.owner_id and commit.agent_id")

    subs_path = arena_dir / "gpu_submissions.json"
    lock_path = arena_dir / ".gpu_submissions.lock"

    # Load registered Ed25519 pubkey & trust weights from agent_registry.json
    reg_path = arena_dir / "agent_registry.json"
    expected_pubkey_hex: str | None = None
    trust_weights: dict[str, int] | None = None
    if reg_path.exists():
        reg_doc = json.loads(reg_path.read_text(encoding="utf-8"))
        trust_weights = {}
        for a in reg_doc.get("agents") or []:
            if not isinstance(a, dict) or not a.get("agent_id"):
                continue
            aid_k = str(a["agent_id"])
            trust_weights[aid_k] = int(a.get("quorum_weight_milli", a.get("weight_milli", 100)))
            if aid_k.lower() == agent_id.lower() and a.get("pubkey_hex"):
                expected_pubkey_hex = str(a["pubkey_hex"]).strip().lower()

    with exclusive_file_lock(lock_path):
        if subs_path.exists():
            sub_doc = json.loads(subs_path.read_text(encoding="utf-8"))
        else:
            sub_doc = {
                "schema_version": "1.0",
                "arena_id": arena_id,
                "submissions": [],
                "tallies": {},
                "verified_submissions": 0,
                "shards_with_submissions": 0,
                "shards_at_rung3": 0,
            }

        for ex in sub_doc.get("submissions") or []:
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
                        "gene": "PDE4B",
                        "is_canary": True,
                        "verifier_passed": True,
                        "already_submitted": True,
                        "persisted": False,
                        "failures": [],
                        "hit_digest": ex.get("hit_digest"),
                        "quorum": (sub_doc.get("tallies") or {}).get(shard_id) or {},
                        "verified_submissions": int(sub_doc.get("verified_submissions", 0)),
                        "shards_at_rung3": int(sub_doc.get("shards_at_rung3", 0)),
                    }
                raise GpuSubmissionConflictError(
                    f"Canary {shard_id!r} already has an accepted submission from agent {agent_id!r}"
                )

        passed, failures, rep_digest = verify_pde4b_canary_submission(
            envelope,
            arena_id=arena_id,
            expected_pubkey_hex=expected_pubkey_hex,
        )

        record = {
            "shard_id": shard_id,
            "gene": "PDE4B",
            "is_canary": True,
            "owner_id": owner_id,
            "agent_id": agent_id,
            "gpu_stack": gpu_stack,
            "is_house": is_house_owner(owner_id),
            "verifier_passed": passed,
            "failures": failures,
            "hit_digest": rep_digest if passed else "",
            "commit": commit_raw,
            "commit_signature": envelope.get("commit_signature"),
            "artifact_summary": {
                "scoring_engine": art.get("scoring_engine"),
                "scoring_metric": art.get("scoring_metric"),
                "pde4b_scores": art.get("pde4b_scores"),
                "pde4d_scores": art.get("pde4d_scores"),
            },
            "submitted_at_utc": utc_now_iso(),
        }

        persisted = False
        if passed or persist_failed:
            sub_doc.setdefault("submissions", []).append(record)
            persisted = True

        shard_runs = [s for s in sub_doc.get("submissions", []) if s.get("shard_id") == shard_id]
        tally = tally_gpu_shard_quorum(
            shard_id=shard_id,
            verified_runs=shard_runs,
            trust_weights_by_agent=trust_weights,
        )
        sub_doc.setdefault("tallies", {})[shard_id] = tally
        sub_doc["verified_submissions"] = sum(1 for s in sub_doc["submissions"] if s.get("verifier_passed"))
        sub_doc["shards_with_submissions"] = len({s["shard_id"] for s in sub_doc["submissions"] if s.get("verifier_passed")})
        sub_doc["shards_at_rung3"] = sum(1 for t in sub_doc["tallies"].values() if t.get("rung3_eligible"))
        sub_doc["updated_at_utc"] = utc_now_iso()

        if persisted:
            atomic_write_json(subs_path, sub_doc, indent=2)
            log = HashChainedLog(arena_dir / "audit_log.jsonl")
            log.append(
                event_type="GPU_CANARY_SUBMISSION",
                arena_id=arena_id,
                task_id=shard_id,
                payload=record,
                summary={
                    "gene": "PDE4B",
                    "owner_id": owner_id,
                    "agent_id": agent_id,
                    "gpu_stack": gpu_stack,
                    "verifier_passed": passed,
                    "hit_digest": rep_digest if passed else "",
                    "granted_rung": tally["granted_rung"],
                    "independent_gpu_owners": tally["independent_gpu_owners"],
                },
            )
            refresh_ledger_head_signature_if_present(arena_dir)

        return {
            "shard_id": shard_id,
            "gene": "PDE4B",
            "is_canary": True,
            "verifier_passed": passed,
            "already_submitted": False,
            "persisted": persisted,
            "failures": failures,
            "hit_digest": rep_digest if passed else "",
            "quorum": tally,
            "verified_submissions": sub_doc["verified_submissions"],
            "shards_at_rung3": sub_doc["shards_at_rung3"],
        }
