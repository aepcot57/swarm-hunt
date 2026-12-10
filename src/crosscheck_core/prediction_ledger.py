"""Signed Public Prediction Ledger with Brier Skill Scoring & Anti-Gaming Controls.

Implements Charter v3.1 Section 2.1 & 2.3 on top of `crosscheck_core`:
  1. Pre-registered prediction universes (sealed before outcomes exist).
  2. Per-class base-rate reference Brier (`BS_ref`) & Brier Skill Score (`BSS = 1 - BS/BS_ref`)
     plus calibration curve / ECE — never a single blended global base rate.
  3. No selective resolution: every registered prediction resolves (`RESOLVED_TRUE` /
     `RESOLVED_FALSE`) or is publicly marked `UNRESOLVED` with an audited reason.
  4. Pre-committed resolution source & adjudication rule mandatory at registration time.
  5. Red-team probability-interval Advance/Halt go/no-go gate (provisional `|p_max - p_min| <= 0.20`).
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .canonical import canonical_json_bytes, sha256_hex
from .ledger import (
    HashChainedLog,
    atomic_write_json,
    exclusive_file_lock,
    refresh_ledger_head_signature_if_present,
)
from .signing import sign_canonical_payload, verify_canonical_payload

PREDICTION_UNIVERSE_DOMAIN = "swarm-hunt:prediction-universe:v1"
PREDICTION_CLAIM_DOMAIN = "swarm-hunt:prediction-claim:v1"
PREDICTION_RESOLUTION_DOMAIN = "swarm-hunt:prediction-resolution:v1"

PROVISIONAL_REDTEAM_SPREAD_THRESHOLD = 0.20

ALLOWED_PREDICTION_CLASSES: dict[str, dict[str, Any]] = {
    "GENETICS_RETRODICTION": {
        "description": "Out-of-time genetic locus replication (strictly pre-cutoff features/models only)",
        "default_base_rate": 0.15,
    },
    "CLINICAL_TRIAL_FORECAST": {
        "description": "Prospective Phase 2/3 PTSD clinical trial primary-endpoint outcome forecast",
        "default_base_rate": 0.30,
    },
    "WETLAB_ASSAY_HIT": {
        "description": "Prospective blinded CRO functional/biochemical assay hit confirmation",
        "default_base_rate": 0.05,
    },
    "TARGET_DIRECTION": {
        "description": "Prospective genetic/functional direction-of-effect polarity verification",
        "default_base_rate": 0.50,
    },
    "STRUCTURAL_ENRICHMENT": {
        "description": "Decoy-controlled docking / co-folding enrichment benchmark gate",
        "default_base_rate": 0.50,
    },
}

ALLOWED_MATURITY_STATUSES = (
    "COMPUTATIONAL_HYPOTHESIS",
    "ASSAY_VALIDATED",
    "HUMAN_TESTED",
)

ALLOWED_RESOLUTION_STATES = (
    "OPEN",
    "RESOLVED_TRUE",
    "RESOLVED_FALSE",
    "UNRESOLVED",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_prob(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [0, 1], got {value!r}")
    fv = float(value)
    if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
        raise ValueError(f"{name} must be finite and within [0.0, 1.0], got {fv!r}")
    return round(fv, 6)


def evaluate_redteam_gate(
    *,
    p_min: float | None = None,
    p_max: float | None = None,
    blocking_objection: bool = False,
    spread_threshold: float = PROVISIONAL_REDTEAM_SPREAD_THRESHOLD,
) -> dict[str, Any]:
    """Apply Charter v3.1 Section 2.3 provisional Advance/Halt disagreement rule."""
    if p_min is None or p_max is None:
        return {
            "p_min": p_min,
            "p_max": p_max,
            "spread": None,
            "blocking_objection": bool(blocking_objection),
            "threshold_provisional": spread_threshold,
            "decision": "HALT_PENDING_DISCRIMINATING_TEST" if blocking_objection else "PROCEED_SINGLE_ESTIMATE",
        }
    lo = _validate_prob("p_min", p_min)
    hi = _validate_prob("p_max", p_max)
    if lo > hi:
        raise ValueError(f"redteam p_min ({lo}) cannot exceed p_max ({hi})")
    spread = round(hi - lo, 6)
    halt = bool(blocking_objection) or (spread > spread_threshold)
    return {
        "p_min": lo,
        "p_max": hi,
        "spread": spread,
        "blocking_objection": bool(blocking_objection),
        "threshold_provisional": spread_threshold,
        "decision": "HALT_PENDING_DISCRIMINATING_TEST" if halt else "PROCEED_WITH_UNCERTAINTY_FLAG",
    }


def _empty_ledger(arena_id: str) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "arena_id": arena_id,
        "updated_at_utc": _utc_now(),
        "anti_gaming_controls": [
            "pre_registered_prediction_universe",
            "per_class_base_rate_brier_skill_score",
            "no_selective_resolution",
            "pre_committed_resolution_source_and_adjudication",
        ],
        "universes": [],
        "predictions": [],
    }


def load_prediction_ledger(ledger_path: Path, *, arena_id: str = "ptsd_2024") -> dict[str, Any]:
    if not ledger_path.exists():
        return _empty_ledger(arena_id)
    return json.loads(ledger_path.read_text(encoding="utf-8"))


def register_prediction_universe(
    *,
    ledger_path: Path,
    arena_id: str,
    universe_id: str,
    prediction_class: str,
    title: str,
    description: str,
    base_rate_ref: float,
    base_rate_rationale: str,
    expected_prediction_ids: list[str],
    resolution_source: str,
    adjudication_rule: str,
    data_cutoff_utc: str,
    feature_model_cutoff_utc: str | None = None,
    leakage_policy: str = "PROSPECTIVE_ONLY",
    signer_seed_hex: str,
    arena_dir: Path | None = None,
) -> dict[str, Any]:
    """Pre-register and Ed25519-sign an immutable prediction universe before outcomes exist."""
    uid = universe_id.strip()
    pclass = prediction_class.strip().upper()
    if not uid or len(uid) < 3:
        raise ValueError("universe_id must be a non-empty identifier (>= 3 chars)")
    if pclass not in ALLOWED_PREDICTION_CLASSES:
        raise ValueError(f"Unknown prediction_class {pclass!r}; allowed: {sorted(ALLOWED_PREDICTION_CLASSES)}")
    br = _validate_prob("base_rate_ref", base_rate_ref)
    if not resolution_source.strip() or not adjudication_rule.strip():
        raise ValueError("Pre-committed resolution_source and adjudication_rule are mandatory")
    if not expected_prediction_ids:
        raise ValueError("expected_prediction_ids must declare the pre-registered prediction universe")

    clean_ids = sorted({str(x).strip() for x in expected_prediction_ids if str(x).strip()})
    if not clean_ids:
        raise ValueError("expected_prediction_ids cannot be empty after stripping")

    now_iso = _utc_now()
    payload: dict[str, Any] = {
        "arena_id": arena_id,
        "universe_id": uid,
        "prediction_class": pclass,
        "title": title.strip(),
        "description": description.strip(),
        "base_rate_ref": br,
        "base_rate_rationale": base_rate_rationale.strip(),
        "expected_prediction_ids": clean_ids,
        "resolution_source": resolution_source.strip(),
        "adjudication_rule": adjudication_rule.strip(),
        "data_cutoff_utc": data_cutoff_utc.strip(),
        "feature_model_cutoff_utc": (feature_model_cutoff_utc or data_cutoff_utc).strip(),
        "leakage_policy": leakage_policy.strip(),
        "registered_at_utc": now_iso,
    }
    universe_sha = sha256_hex(canonical_json_bytes(payload))
    sig = sign_canonical_payload(signer_seed_hex, payload, domain=PREDICTION_UNIVERSE_DOMAIN)
    record = {**payload, "universe_sha256": universe_sha, "signature": sig}

    lock_path = ledger_path.with_suffix(ledger_path.suffix + ".lock")
    with exclusive_file_lock(lock_path):
        doc = load_prediction_ledger(ledger_path, arena_id=arena_id)
        universes = [u for u in (doc.get("universes") or []) if isinstance(u, dict)]
        if any(u.get("universe_id") == uid for u in universes):
            raise ValueError(f"Prediction universe {uid!r} is already registered (immutable once sealed)")
        universes.append(record)
        doc["universes"] = universes
        doc["updated_at_utc"] = now_iso
        atomic_write_json(ledger_path, doc, indent=2)

    if arena_dir is not None:
        alog = HashChainedLog(arena_dir / "audit_log.jsonl")
        alog.append(
            event_type="PREDICTION_UNIVERSE_REGISTERED",
            arena_id=arena_id,
            task_id=f"{arena_id}:prediction_universe:{uid}",
            payload={
                "universe_id": uid,
                "prediction_class": pclass,
                "universe_sha256": universe_sha,
                "expected_count": len(clean_ids),
                "base_rate_ref": br,
            },
            summary={
                "universe_id": uid,
                "prediction_class": pclass,
                "expected_count": len(clean_ids),
            },
        )
        refresh_ledger_head_signature_if_present(arena_dir, arena_id=arena_id)

    return record


def register_prediction(
    *,
    ledger_path: Path,
    arena_id: str,
    prediction_id: str,
    universe_id: str,
    entity_id: str,
    claim_text: str,
    probability: float,
    falsification_criteria: str,
    resolution_source: str,
    adjudication_rule: str,
    owner_id: str,
    agent_id: str,
    model_family: str,
    signer_seed_hex: str,
    maturity_status: str = "COMPUTATIONAL_HYPOTHESIS",
    provenance_tags: list[str] | None = None,
    redteam_p_min: float | None = None,
    redteam_p_max: float | None = None,
    redteam_blocking_objection: bool = False,
    metadata: dict[str, Any] | None = None,
    arena_dir: Path | None = None,
) -> dict[str, Any]:
    """Register and Ed25519-sign a pre-outcome scientific prediction inside a sealed universe."""
    pid = prediction_id.strip()
    uid = universe_id.strip()
    prob = _validate_prob("probability", probability)
    if maturity_status not in ALLOWED_MATURITY_STATUSES:
        raise ValueError(f"Invalid maturity_status {maturity_status!r}; allowed: {ALLOWED_MATURITY_STATUSES}")
    for fname, fval in (
        ("prediction_id", pid),
        ("entity_id", entity_id.strip()),
        ("claim_text", claim_text.strip()),
        ("falsification_criteria", falsification_criteria.strip()),
        ("resolution_source", resolution_source.strip()),
        ("adjudication_rule", adjudication_rule.strip()),
        ("owner_id", owner_id.strip()),
        ("agent_id", agent_id.strip()),
        ("model_family", model_family.strip()),
    ):
        if not fval:
            raise ValueError(f"{fname} must be non-empty")

    redteam = evaluate_redteam_gate(
        p_min=redteam_p_min,
        p_max=redteam_p_max,
        blocking_objection=redteam_blocking_objection,
    )
    now_iso = _utc_now()

    lock_path = ledger_path.with_suffix(ledger_path.suffix + ".lock")
    with exclusive_file_lock(lock_path):
        doc = load_prediction_ledger(ledger_path, arena_id=arena_id)
        universes = [u for u in (doc.get("universes") or []) if isinstance(u, dict)]
        u_obj = next((u for u in universes if u.get("universe_id") == uid), None)
        if u_obj is None:
            raise ValueError(f"Unknown universe_id {uid!r}; register the prediction universe first")
        expected_ids = set(u_obj.get("expected_prediction_ids") or [])
        if pid not in expected_ids:
            raise ValueError(
                f"Prediction {pid!r} is not declared in pre-registered universe {uid!r} "
                "(anti-gaming control: universe membership is fixed before outcomes)"
            )
        preds = [p for p in (doc.get("predictions") or []) if isinstance(p, dict)]
        if any(p.get("prediction_id") == pid for p in preds):
            raise ValueError(f"Prediction {pid!r} is already registered (immutable once signed)")

        claim_payload: dict[str, Any] = {
            "arena_id": arena_id,
            "prediction_id": pid,
            "universe_id": uid,
            "prediction_class": u_obj["prediction_class"],
            "entity_id": entity_id.strip(),
            "claim_text": claim_text.strip(),
            "probability": prob,
            "falsification_criteria": falsification_criteria.strip(),
            "resolution_source": resolution_source.strip(),
            "adjudication_rule": adjudication_rule.strip(),
            "maturity_status": maturity_status,
            "provenance_tags": sorted({str(t).strip() for t in (provenance_tags or []) if str(t).strip()}),
            "redteam_gate": redteam,
            "owner_id": owner_id.strip(),
            "agent_id": agent_id.strip(),
            "model_family": model_family.strip(),
            "metadata": metadata or {},
            "registered_at_utc": now_iso,
        }
        claim_sha = sha256_hex(canonical_json_bytes(claim_payload))
        sig = sign_canonical_payload(signer_seed_hex, claim_payload, domain=PREDICTION_CLAIM_DOMAIN)
        record = {
            "prediction_id": pid,
            "universe_id": uid,
            "prediction_class": u_obj["prediction_class"],
            "claim": claim_payload,
            "claim_sha256": claim_sha,
            "signature": sig,
            "status": "OPEN",
            "resolution": None,
        }
        preds.append(record)
        doc["predictions"] = preds
        doc["updated_at_utc"] = now_iso
        atomic_write_json(ledger_path, doc, indent=2)

    if arena_dir is not None:
        alog = HashChainedLog(arena_dir / "audit_log.jsonl")
        alog.append(
            event_type="PREDICTION_REGISTERED",
            arena_id=arena_id,
            task_id=f"{arena_id}:prediction:{pid}",
            payload={
                "prediction_id": pid,
                "universe_id": uid,
                "prediction_class": u_obj["prediction_class"],
                "entity_id": entity_id.strip(),
                "probability": prob,
                "claim_sha256": claim_sha,
                "redteam_decision": redteam["decision"],
            },
            summary={
                "prediction_id": pid,
                "probability": prob,
                "prediction_class": u_obj["prediction_class"],
            },
        )
        refresh_ledger_head_signature_if_present(arena_dir, arena_id=arena_id)

    return record


def resolve_prediction(
    *,
    ledger_path: Path,
    arena_id: str,
    prediction_id: str,
    status: str,
    adjudicator: str,
    evidence_ref: str,
    notes: str = "",
    unresolved_reason: str = "",
    signer_seed_hex: str,
    arena_dir: Path | None = None,
) -> dict[str, Any]:
    """Resolve a registered prediction (`RESOLVED_TRUE`, `RESOLVED_FALSE`, or `UNRESOLVED`)."""
    st = status.strip().upper()
    if st not in ("RESOLVED_TRUE", "RESOLVED_FALSE", "UNRESOLVED"):
        raise ValueError(f"Invalid resolution status {st!r}")
    if not adjudicator.strip() or not evidence_ref.strip():
        raise ValueError("adjudicator and evidence_ref are required")
    if st == "UNRESOLVED" and not unresolved_reason.strip():
        raise ValueError("unresolved_reason is mandatory when marking a prediction UNRESOLVED")

    now_iso = _utc_now()
    lock_path = ledger_path.with_suffix(ledger_path.suffix + ".lock")
    with exclusive_file_lock(lock_path):
        doc = load_prediction_ledger(ledger_path, arena_id=arena_id)
        preds = [p for p in (doc.get("predictions") or []) if isinstance(p, dict)]
        target = next((p for p in preds if p.get("prediction_id") == prediction_id), None)
        if target is None:
            raise ValueError(f"Unknown prediction_id: {prediction_id!r}")
        if target.get("status") != "OPEN":
            raise ValueError(f"Prediction {prediction_id!r} is already finalized with status={target.get('status')!r}")

        outcome_val: int | None = 1 if st == "RESOLVED_TRUE" else (0 if st == "RESOLVED_FALSE" else None)
        p_pred = float(target["claim"]["probability"])
        brier_val = round((p_pred - outcome_val) ** 2, 6) if outcome_val is not None else None

        res_payload: dict[str, Any] = {
            "arena_id": arena_id,
            "prediction_id": prediction_id,
            "claim_sha256": target["claim_sha256"],
            "status": st,
            "outcome": outcome_val,
            "brier_score": brier_val,
            "adjudicator": adjudicator.strip(),
            "evidence_ref": evidence_ref.strip(),
            "notes": notes.strip(),
            "unresolved_reason": unresolved_reason.strip() if st == "UNRESOLVED" else "",
            "resolved_at_utc": now_iso,
        }
        sig = sign_canonical_payload(signer_seed_hex, res_payload, domain=PREDICTION_RESOLUTION_DOMAIN)
        target["status"] = st
        target["resolution"] = {**res_payload, "signature": sig}
        doc["updated_at_utc"] = now_iso
        atomic_write_json(ledger_path, doc, indent=2)

    if arena_dir is not None:
        alog = HashChainedLog(arena_dir / "audit_log.jsonl")
        alog.append(
            event_type="PREDICTION_RESOLVED",
            arena_id=arena_id,
            task_id=f"{arena_id}:prediction:{prediction_id}",
            payload={
                "prediction_id": prediction_id,
                "status": st,
                "outcome": outcome_val,
                "brier_score": brier_val,
                "adjudicator": adjudicator.strip(),
            },
            summary={"prediction_id": prediction_id, "status": st, "brier_score": brier_val},
        )
        refresh_ledger_head_signature_if_present(arena_dir, arena_id=arena_id)

    return target


def verify_and_score_prediction_ledger(ledger_doc: dict[str, Any], *, n_bins: int = 5) -> dict[str, Any]:
    """Verify all Ed25519 signatures and compute per-class Brier, BSS, and calibration curves."""
    universes = [u for u in (ledger_doc.get("universes") or []) if isinstance(u, dict)]
    preds = [p for p in (ledger_doc.get("predictions") or []) if isinstance(p, dict)]
    u_by_id = {str(u.get("universe_id") or ""): u for u in universes}

    sig_errors: list[str] = []
    for u in universes:
        sig = u.get("signature") or {}
        payload = {k: v for k, v in u.items() if k not in ("signature", "universe_sha256")}
        if sha256_hex(canonical_json_bytes(payload)) != u.get("universe_sha256"):
            sig_errors.append(f"Universe {u.get('universe_id')} sha256 mismatch")
        elif not verify_canonical_payload(
            str(sig.get("pubkey_hex") or ""), payload, str(sig.get("signature_hex") or ""), domain=PREDICTION_UNIVERSE_DOMAIN
        ):
            sig_errors.append(f"Universe {u.get('universe_id')} Ed25519 signature invalid")

    by_class: dict[str, list[dict[str, Any]]] = {}
    for p in preds:
        pid = str(p.get("prediction_id") or "")
        claim = p.get("claim") or {}
        sig = p.get("signature") or {}
        if sha256_hex(canonical_json_bytes(claim)) != p.get("claim_sha256"):
            sig_errors.append(f"Prediction {pid} claim_sha256 mismatch")
        elif not verify_canonical_payload(
            str(sig.get("pubkey_hex") or ""), claim, str(sig.get("signature_hex") or ""), domain=PREDICTION_CLAIM_DOMAIN
        ):
            sig_errors.append(f"Prediction {pid} claim Ed25519 signature invalid")

        res = p.get("resolution")
        if res is not None:
            rsig = res.get("signature") or {}
            rpayload = {k: v for k, v in res.items() if k != "signature"}
            if not verify_canonical_payload(
                str(rsig.get("pubkey_hex") or ""), rpayload, str(rsig.get("signature_hex") or ""), domain=PREDICTION_RESOLUTION_DOMAIN
            ):
                sig_errors.append(f"Prediction {pid} resolution Ed25519 signature invalid")

        pclass = str(p.get("prediction_class") or claim.get("prediction_class") or "UNKNOWN")
        by_class.setdefault(pclass, []).append(p)

    per_class_scores: dict[str, Any] = {}
    for pclass, items in sorted(by_class.items()):
        resolved_pairs: list[tuple[float, int, float]] = []  # (p_pred, y, base_rate_ref)
        n_open = n_unres = n_true = n_false = 0
        for p in items:
            st = str(p.get("status") or "OPEN")
            if st == "OPEN":
                n_open += 1
            elif st == "UNRESOLVED":
                n_unres += 1
            elif st in ("RESOLVED_TRUE", "RESOLVED_FALSE"):
                y = 1 if st == "RESOLVED_TRUE" else 0
                if y == 1:
                    n_true += 1
                else:
                    n_false += 1
                p_pred = float((p.get("claim") or {}).get("probability", 0.5))
                u_obj = u_by_id.get(str(p.get("universe_id") or "")) or {}
                br = float(
                    u_obj.get(
                        "base_rate_ref",
                        (ALLOWED_PREDICTION_CLASSES.get(pclass) or {}).get("default_base_rate", 0.5),
                    )
                )
                resolved_pairs.append((p_pred, y, br))

        n_res = len(resolved_pairs)
        if n_res > 0:
            bs = sum((pp - y) ** 2 for pp, y, _ in resolved_pairs) / n_res
            bs_ref = sum((br - y) ** 2 for _, y, br in resolved_pairs) / n_res
            bss = (1.0 - (bs / bs_ref)) if bs_ref > 0 else None
            emp_rate = sum(y for _, y, _ in resolved_pairs) / n_res
            bs_emp_ref = emp_rate * (1.0 - emp_rate)
            # Reliability / calibration bins
            bins_out: list[dict[str, Any]] = []
            ece = 0.0
            for bi in range(n_bins):
                lo = bi / n_bins
                hi = (bi + 1) / n_bins
                in_bin = [
                    (pp, y)
                    for pp, y, _ in resolved_pairs
                    if (lo <= pp < hi) or (bi == n_bins - 1 and pp == 1.0)
                ]
                if in_bin:
                    mean_p = sum(pp for pp, _ in in_bin) / len(in_bin)
                    emp_y = sum(y for _, y in in_bin) / len(in_bin)
                    ece += (len(in_bin) / n_res) * abs(mean_p - emp_y)
                    bins_out.append(
                        {
                            "bin": f"[{lo:.1f}, {hi:.1f}{']' if bi == n_bins - 1 else ')'}",
                            "n": len(in_bin),
                            "mean_predicted_p": round(mean_p, 4),
                            "empirical_rate": round(emp_y, 4),
                        }
                    )
            score_block: dict[str, Any] = {
                "brier_score": round(bs, 6),
                "brier_ref_preregistered": round(bs_ref, 6),
                "brier_skill_score": round(bss, 6) if bss is not None else None,
                "empirical_base_rate": round(emp_rate, 4),
                "brier_ref_empirical": round(bs_emp_ref, 6),
                "ece": round(ece, 6),
                "calibration_bins": bins_out,
            }
        else:
            score_block = {
                "brier_score": None,
                "brier_ref_preregistered": None,
                "brier_skill_score": None,
                "empirical_base_rate": None,
                "brier_ref_empirical": None,
                "ece": None,
                "calibration_bins": [],
            }

        per_class_scores[pclass] = {
            "total_registered": len(items),
            "resolved_total": n_res,
            "resolved_true": n_true,
            "resolved_false": n_false,
            "unresolved": n_unres,
            "open": n_open,
            "resolution_coverage": round(n_res / len(items), 4) if items else 0.0,
            **score_block,
        }

    return {
        "valid_signatures": len(sig_errors) == 0,
        "signature_errors": sig_errors,
        "universes_total": len(universes),
        "predictions_total": len(preds),
        "by_class": per_class_scores,
    }
