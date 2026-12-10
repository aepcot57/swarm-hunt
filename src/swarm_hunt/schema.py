"""Strict data contracts, ad-safe content guardrails, and rung-headline rules."""

from __future__ import annotations

import re
from typing import Any

from crosscheck_core.quorum import Rung

REQUIRED_DISCLAIMER = "research synthesis, not medical advice"
VETERANS_CRISIS_LINE = "Veterans Crisis Line: dial 988, then press 1 (free, confidential, 24/7)."

# Forbidden phrasing per Google Publisher Policies and Hunt ad-safe rules.
FORBIDDEN_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "treatment_claim",
        re.compile(
            r"\b(treats|helps|cures|works\s+for|relief\s+from|best\s+drugs?\s+for)\s+ptsd\b",
            re.IGNORECASE,
        ),
    ),
    (
        "dosing_instruction",
        re.compile(r"\b(recommended\s+dose|take\s+\d+\s*mg|dosing\s+guide|how\s+to\s+take)\b", re.IGNORECASE),
    ),
    (
        "purchase_sourcing",
        re.compile(r"\b(buy\s+online|order\s+from\s+pharmacy|where\s+to\s+get|retreat\s+booking)\b", re.IGNORECASE),
    ),
)

# Headlines allowed at each rung (strictly monotonic; never claim "no PTSD trial found" below Rung 4).
RUNG_HEADLINES: dict[int, str] = {
    int(Rung.ATTEMPTED): "attempted (unverified)",
    int(Rung.ARTIFACT_SUBMITTED): "artifact submitted (unverified)",
    int(Rung.MACHINE_CHECKED): "machine-checked gene-drug link",
    int(Rung.CROSS_CHECKED): "cross-checked gene-drug link",
    int(Rung.LITERATURE_CHECKED): "literature-checked gene-drug link",
    int(Rung.HUMAN_CONFIRMED): "human-confirmed gene-drug link",
    int(Rung.SOURCE_ACCEPTED): "source-accepted curation or publication",
}

LATE_STAGE_LABELS: frozenset[str] = frozenset(
    {
        "APPROVAL",
        "APPROVED",
        "PHASE_4",
        "PHASE_3",
        "PREAPPROVAL",
        "WITHDRAWAL",
        "WITHDRAWN",
    }
)

# Broader clinical stage set queried against CT.gov, Europe PMC, openFDA, and B3DB
# so Phase 2 / Phase 2-3 translational trials (e.g., CRHR1 CRF1 antagonists) are audited.
CLINICAL_S3_QUERY_LABELS: frozenset[str] = LATE_STAGE_LABELS | frozenset(
    {
        "PHASE_2_3",
        "PHASE_2",
        "PHASE_1_2",
    }
)


def check_ad_safe_text(text: str, *, rung: int) -> list[str]:
    """Return a list of ad-safe / ladder-rule violations found in text."""
    violations: list[str] = []
    for name, pattern in FORBIDDEN_TEXT_PATTERNS:
        if pattern.search(text):
            violations.append(f"Forbidden phrasing ({name}): matched in text")
    if rung < int(Rung.LITERATURE_CHECKED):
        if re.search(r"\bno\s+ptsd\s+trial\s+found\b", text, re.IGNORECASE):
            violations.append(
                f"Ladder violation: 'no PTSD trial found' is forbidden below Rung 4 (current rung={rung})"
            )
    return violations


def validate_artifact_schema(artifact: dict[str, Any]) -> list[str]:
    """Validate an S1+S3 gene artifact against required fields and guardrails."""
    errors: list[str] = []
    required_top = ("task", "arena_id", "gene", "versions", "drugs", "label")
    for field in required_top:
        if field not in artifact:
            errors.append(f"Missing required top-level field: {field}")

    if artifact.get("label") != REQUIRED_DISCLAIMER:
        errors.append(f"Artifact label must equal {REQUIRED_DISCLAIMER!r}")

    versions = artifact.get("versions", {})
    for vkey in ("open_targets", "chembl", "ctgov_snapshot"):
        if not versions.get(vkey):
            errors.append(f"Missing pinned version key: versions.{vkey}")

    drugs = artifact.get("drugs", [])
    if not isinstance(drugs, list):
        errors.append("Field 'drugs' must be a list")
        return errors

    rung = int(artifact.get("rung", 1))
    for idx, drug in enumerate(drugs):
        if not isinstance(drug, dict):
            errors.append(f"drugs[{idx}] must be an object")
            continue
        for req in ("chembl_id", "name", "max_stage", "action_type", "ptsd_registry_hits"):
            if req not in drug:
                errors.append(f"drugs[{idx}] missing required field: {req}")
        cid = str(drug.get("chembl_id", ""))
        if cid and not re.match(r"^CHEMBL\d+$", cid):
            errors.append(f"drugs[{idx}] invalid ChEMBL ID format: {cid!r}")
        for nct in drug.get("ptsd_registry_hits", []):
            nct_id = nct["nct_id"] if isinstance(nct, dict) else str(nct)
            if not re.match(r"^NCT\d{8}$", nct_id):
                errors.append(f"drugs[{idx}] invalid NCT ID format: {nct_id!r}")
        summary_text = " ".join(
            str(drug.get(k, "")) for k in ("name", "headline", "notes", "direction_match")
        )
        errors.extend(check_ad_safe_text(summary_text, rung=rung))

    return errors
