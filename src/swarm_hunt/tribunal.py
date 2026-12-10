"""Rung-3 Multi-AI Evidence Tribunal, Verbatim Quote Verifier, Red-Team Bounties & Live Agent Activity Log.

Turns Swarm Hunt from a one-shot Rung-2 gene lookup into hundreds/thousands of strictly typed,
programmatically verifiable, commit-reveal work units for independent LLM and programmatic agents:

  1. DIRECTION_OF_EFFECT — Resolve genetic direction & therapeutic polarity (PAM vs NAM / inhibit vs activate)
  2. TRIAL_OUTCOME_AUDIT — Extract structured clinical/preclinical outcomes with verbatim quote proof
  3. SAFETY_FAERS_DDI    — Verify openFDA FAERS psychiatric/cardiac signals, BBB viability & SSRI/Prazosin DDIs
  4. RED_TEAM_CHALLENGE  — Adversarial falsification bounties hunting fatal flaws (fetal-only, paralog trap,
                           essentiality, withdrawal/boxed safety, negative RCTs, direction conflicts)

Every submission is:
  - Sealed with RFC 8785 JCS SHA-256 commit-reveal (`crosscheck_core.canonical`)
  - Programmatically verified against live primary sources (CT.gov JSON, Europe PMC XML/abstract,
    openFDA FAERS, Open Targets) with zero hallucinated quotes allowed
  - Tallied through `crosscheck_core.quorum.evaluate_quorum` (pure-integer thousandths weights,
    owner-unit independence, 200-milli House cap, >=2 distinct model families required for Rung 3)
  - Streamed step-by-step to `agent_activity.jsonl` so users visibly see agents working in real time.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from crosscheck_core.canonical import (
    CommitRecord,
    canonical_json_bytes,
    make_commit_reveal,
    sha256_hex,
    verify_reveal,
)
from crosscheck_core.ledger import HashChainedLog, atomic_write_json, exclusive_file_lock
from crosscheck_core.signing import verify_canonical_payload
from crosscheck_core.quorum import (
    AgentVote,
    QuorumDecision,
    QuorumPolicy,
    Rung,
    evaluate_quorum,
)

from .genes import (
    DIRECTION_SIGN_CONVENTION,
    load_direction_evidence_map,
    summarize_gene_signed_direction,
)
from .schema import check_ad_safe_text
from .sources import (
    CARDIAC_FAERS_PTS,
    PSYCHIATRIC_FAERS_PTS,
    SourceClient,
    assess_lof_constraint_lethality,
    extract_ctgov_primary_results,
    extract_human_paralogs,
    is_house_owner,
    normalize_quote_text,
    summarize_adult_brain_expression,
    utc_now_iso,
)

TRIBUNAL_VERSION = "swarm-hunt-tribunal/0.4.0"
COMMIT_SIGNATURE_DOMAIN = "swarm-hunt:commit:v1"

TASK_TYPES: tuple[str, ...] = (
    "DIRECTION_OF_EFFECT",
    "TRIAL_OUTCOME_AUDIT",
    "SAFETY_FAERS_DDI",
    "RED_TEAM_CHALLENGE",
)

ALLOWED_DIRECTIONS: frozenset[str] = frozenset({"up", "down", "unresolved"})
ALLOWED_POLARITIES: frozenset[str] = frozenset(
    {"INHIBIT_OR_NAM", "ACTIVATE_OR_PAM", "CONTEXT_DEPENDENT", "UNRESOLVED"}
)
ALLOWED_CONFIDENCE: frozenset[str] = frozenset({"high", "moderate", "low"})
ALLOWED_TRIAL_OUTCOMES: frozenset[str] = frozenset(
    {"improved", "null", "worsened", "biomarker_only", "no_results_posted"}
)
ALLOWED_DDI_RISK: frozenset[str] = frozenset({"HIGH", "MODERATE", "LOW", "UNKNOWN"})
ALLOWED_BBB_VERDICT: frozenset[str] = frozenset({"CNS_VIABLE", "LIMITED", "PERIPHERAL_ONLY", "UNKNOWN"})
ALLOWED_CHALLENGE_CATEGORIES: frozenset[str] = frozenset(
    {
        "fetal_only_expression",
        "paralog_selectivity_trap",
        "constraint_lethality_liability",
        "withdrawn_or_boxed_safety",
        "direction_conflict",
        "negative_trial_unflagged",
        "bbb_efflux_failure",
        "no_fatal_flaw_found",
    }
)
ALLOWED_SEVERITY: frozenset[str] = frozenset({"CRITICAL", "HIGH", "MODERATE", "NONE"})


class SubmissionConflictError(ValueError):
    """Raised when an agent submits a different envelope for an already-accepted task."""


def _summarize_direction_grounding_index(
    direction_evidence_by_gene: dict[str, list[dict[str, Any]]],
    *,
    gene_filter: str | None = None,
) -> dict[str, Any]:
    """Build a compact read-only summary of pinned signed directional sources for schema discovery."""
    accepted_sources = sorted(
        {
            str(r["source_id"])
            for rows in direction_evidence_by_gene.values()
            for r in rows
            if isinstance(r, dict) and r.get("source_id")
        }
    )
    signed_by_gene: dict[str, list[dict[str, Any]]] = {}
    for g_sym, rows in sorted(direction_evidence_by_gene.items()):
        # NB2: Publish accepted source_ids and provenance locations WITHOUT leaking per-gene sign/effect_value
        # so external DIRECTION_OF_EFFECT submissions must independently look up the signed values.
        signed_by_gene[g_sym] = [
            {
                "source_id": r.get("source_id"),
                "modality": r.get("modality"),
                "tissue": r.get("tissue"),
                "effect_stat": r.get("effect_stat"),
                "source_row_ref": r.get("source_row_ref"),
            }
            for r in rows
        ]
    out: dict[str, Any] = {
        "sign_convention": DIRECTION_SIGN_CONVENTION,
        "accepted_source_ids": accepted_sources,
        "genes_with_signed_evidence": sorted(signed_by_gene.keys()),
        "signed_gene_count": len(signed_by_gene),
        "signs_withheld_from_schema": True,
        "rule": (
            "Directional claims ('up'/'down') are ACCEPTED ONLY when citing at least one pinned signed "
            "source_id for the leased gene from direction_evidence.json whose sign unambiguously matches "
            "the claim (+1 -> 'up', -1 -> 'down'). Per-gene signs/effect values are verified server-side and "
            "intentionally omitted from public schema responses so agents resolve them independently from "
            "Nievergelt et al. (2024) MOESM4_ESM.xlsx (ST16/ST17/ST20). For genes without signed evidence, "
            "submit 'unresolved' + 'UNRESOLVED'. mousePhenotypes, baselineExpression, and Europe PMC mentions "
            "are supporting only (directional=false) and NEVER ground 'up'/'down'."
        ),
        "signed_sources_by_gene": signed_by_gene,
    }
    if gene_filter:
        g_u = gene_filter.strip().upper()
        out["leased_gene_signed_sources"] = signed_by_gene.get(g_u, [])
    return out


def get_task_artifact_schema(
    task: dict[str, Any],
    *,
    arena_dir: Path | None = None,
    direction_evidence_by_gene: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Return the exact required artifact JSON schema (draft 2020-12 style) and allowed enums for a tribunal task."""
    ttype = str(task.get("task_type") or "")
    prefill: dict[str, Any] = {
        "task_id": str(task.get("task_id") or ""),
        "task_type": ttype,
        "gene": str(task.get("gene") or ""),
    }
    if task.get("ensembl_id"):
        prefill["ensembl_id"] = str(task["ensembl_id"])
    if task.get("drug_name"):
        prefill["drug_name"] = str(task["drug_name"])
    if task.get("parent_name"):
        prefill["parent_name"] = str(task["parent_name"])
    if task.get("source_id"):
        prefill["source_id"] = str(task["source_id"])

    if ttype == "DIRECTION_OF_EFFECT":
        ev_map = (
            direction_evidence_by_gene
            if direction_evidence_by_gene is not None
            else load_direction_evidence_map(arena_dir)
        )
        grounding_info = _summarize_direction_grounding_index(ev_map, gene_filter=prefill["gene"] or None)
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "task_type": ttype,
            "required_fields": [
                "task_id",
                "task_type",
                "gene",
                "ensembl_id",
                "proposed_direction",
                "therapeutic_polarity",
                "confidence",
                "evidence_modalities",
                "rationale",
            ],
            "enums": {
                "proposed_direction": sorted(ALLOWED_DIRECTIONS),
                "therapeutic_polarity": sorted(ALLOWED_POLARITIES),
                "confidence": sorted(ALLOWED_CONFIDENCE),
            },
            "field_schemas": {
                "task_id": {"type": "string", **({"const": prefill["task_id"]} if prefill["task_id"] else {"minLength": 1})},
                "task_type": {"type": "string", "const": ttype},
                "gene": {"type": "string", **({"const": prefill["gene"]} if prefill["gene"] else {"minLength": 1}), "note": "Exact HGNC symbol matching leased task (case-sensitive)"},
                "ensembl_id": {"type": "string", "minLength": 1, **({"const": prefill["ensembl_id"]} if prefill.get("ensembl_id") else {})},
                "proposed_direction": {"type": "string", "enum": sorted(ALLOWED_DIRECTIONS)},
                "therapeutic_polarity": {"type": "string", "enum": sorted(ALLOWED_POLARITIES)},
                "confidence": {"type": "string", "enum": sorted(ALLOWED_CONFIDENCE)},
                "evidence_modalities": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "required": ["modality", "source_id", "metric_summary"],
                        "properties": {
                            "modality": {"type": "string", "minLength": 1, "examples": ["TWAS", "SMR_eQTL", "SMR_pQTL", "mouse_ko", "gwas_only"]},
                            "source_id": {"type": "string", "minLength": 1, "examples": grounding_info["accepted_source_ids"] or ["nievergelt2024_st16_brain_twas", "Nievergelt2024:SuppData4"]},
                            "metric_summary": {"type": "string", "minLength": 1, "note": "Display-only summary; never parsed for direction sign"},
                            "directional": {"type": "boolean", "optional": True, "note": "True only for signed genetic rows in direction_evidence.json; False for supporting modalities"},
                        },
                    },
                },
                "rationale": {"type": "string", "minLength": 1, "note": "Ad-safe research synthesis only"},
            },
            "constraints": {
                "gene_binding": "artifact.gene and artifact.ensembl_id must match the leased task exactly (HTTP 422 on mismatch).",
                "grounding": grounding_info["rule"],
                "polarity_consistency": "up -> INHIBIT_OR_NAM|CONTEXT_DEPENDENT|UNRESOLVED; down -> ACTIVATE_OR_PAM|CONTEXT_DEPENDENT|UNRESOLVED; unresolved -> UNRESOLVED|CONTEXT_DEPENDENT.",
            },
            "direction_grounding": grounding_info,
            "mechanically_checked_fields": [
                "task_id",
                "task_type",
                "gene",
                "ensembl_id",
                "proposed_direction",
                "therapeutic_polarity",
                "evidence_modalities[].source_id",
                "rationale (ad-safe only)",
            ],
            "unverified_judgement_fields": [
                "confidence",
                "evidence_modalities[].metric_summary",
                "rationale (scientific prose)",
            ],
            "evidence_modalities_item_required": ["modality", "source_id", "metric_summary"],
            "prefill": prefill,
            "example_shape": {
                **{k: v for k, v in prefill.items() if v},
                **({} if prefill.get("task_id") else {"task_id": "ptsd_2024:tribunal:direction:ANAPC4"}),
                **({} if prefill.get("gene") else {"gene": "ANAPC4"}),
                **({} if prefill.get("ensembl_id") else {"ensembl_id": "ENSG00000053900"}),
                "proposed_direction": "unresolved",
                "therapeutic_polarity": "UNRESOLVED",
                "confidence": "low",
                "evidence_modalities": [
                    {
                        "modality": "gwas_only",
                        "source_id": "Nievergelt2024:SuppData4",
                        "metric_summary": "No signed Bonferroni+HEIDI TWAS/eQTL-SMR/pQTL-SMR row pinned for this gene.",
                        "directional": False,
                    }
                ],
                "rationale": "Research synthesis only; no signed directional genetic evidence is pinned for this gene.",
            },
        }
    if ttype == "TRIAL_OUTCOME_AUDIT":
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "task_type": ttype,
            "required_fields": [
                "task_id",
                "task_type",
                "gene",
                "source_id",
                "has_posted_results",
                "outcome_direction",
                "verbatim_quote",
                "safety_notes",
            ],
            "enums": {
                "outcome_direction": sorted(ALLOWED_TRIAL_OUTCOMES),
            },
            "field_schemas": {
                "task_id": {"type": "string", **({"const": prefill["task_id"]} if prefill["task_id"] else {"minLength": 1})},
                "task_type": {"type": "string", "const": ttype},
                "gene": {"type": "string", **({"const": prefill["gene"]} if prefill["gene"] else {"minLength": 1})},
                "source_id": {"type": "string", "minLength": 1, "note": "NCT######## or SA-compatible PMCID/PMID"},
                "has_posted_results": {"type": "boolean"},
                "outcome_direction": {"type": "string", "enum": sorted(ALLOWED_TRIAL_OUTCOMES)},
                "verbatim_quote": {"type": "string", "minLength": 40, "minWords": 6},
                "safety_notes": {"type": "string", "note": "Ad-safe research synthesis only"},
            },
            "constraints": {
                "verbatim_quote": ">= 40 chars and >= 6 words verbatim from live CT.gov or SA-compatible Europe PMC",
            },
            "mechanically_checked_fields": [
                "task_id",
                "task_type",
                "gene",
                "source_id",
                "has_posted_results",
                "verbatim_quote",
                "safety_notes (ad-safe only)",
            ],
            "unverified_judgement_fields": [
                "outcome_direction (when has_posted_results=True)",
                "primary_endpoint",
                "safety_notes (scientific prose)",
            ],
            "prefill": prefill,
            "example_shape": {
                **{k: v for k, v in prefill.items() if v},
                **({} if prefill.get("task_id") else {"task_id": "ptsd_2024:tribunal:trial:GRIA1:NCT03176953"}),
                **({} if prefill.get("gene") else {"gene": "GRIA1"}),
                **({} if prefill.get("source_id") else {"source_id": "NCT03176953"}),
                "has_posted_results": False,
                "outcome_direction": "no_results_posted",
                "verbatim_quote": "Verbatim excerpt of at least forty characters and six words copied from ClinicalTrials.gov or Europe PMC.",
                "safety_notes": "Research synthesis only; no clinical recommendation.",
            },
        }
    if ttype == "SAFETY_FAERS_DDI":
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "task_type": ttype,
            "required_fields": [
                "task_id",
                "task_type",
                "gene",
                "drug_name",
                "parent_name",
                "ssri_prazosin_ddi_risk",
                "bbb_penetration_verdict",
                "faers_psychiatric_signals",
                "clinical_safety_summary",
            ],
            "optional_fields": ["fda_boxed_warning", "faers_cardiac_signals"],
            "enums": {
                "ssri_prazosin_ddi_risk": sorted(ALLOWED_DDI_RISK),
                "bbb_penetration_verdict": sorted(ALLOWED_BBB_VERDICT),
                "faers_psychiatric_allowed_pts": sorted(PSYCHIATRIC_FAERS_PTS),
                "faers_cardiac_allowed_pts": sorted(CARDIAC_FAERS_PTS),
            },
            "field_schemas": {
                "task_id": {"type": "string", **({"const": prefill["task_id"]} if prefill["task_id"] else {"minLength": 1})},
                "task_type": {"type": "string", "const": ttype},
                "gene": {"type": "string", **({"const": prefill["gene"]} if prefill["gene"] else {"minLength": 1})},
                "drug_name": {"type": "string", "minLength": 1},
                "parent_name": {"type": "string", "minLength": 1},
                "ssri_prazosin_ddi_risk": {"type": "string", "enum": sorted(ALLOWED_DDI_RISK)},
                "bbb_penetration_verdict": {"type": "string", "enum": sorted(ALLOWED_BBB_VERDICT)},
                "fda_boxed_warning": {"type": ["boolean", "null"], "optional": True},
                "faers_psychiatric_signals": {
                    "type": "array",
                    "note": "Exact psychiatric MedDRA PTs ONLY (no cardiac terms; no substring matches like RESPIRATORY DEPRESSION). Empty [] allowed only when live FAERS has no psychiatric PT >= 10 reports.",
                    "items": {
                        "type": "object",
                        "required": ["term", "count"],
                        "properties": {
                            "term": {"type": "string", "enum": sorted(PSYCHIATRIC_FAERS_PTS)},
                            "count": {"type": "integer", "minimum": 1, "note": "Live openFDA FAERS count across generic_name U medicinalproduct (verified within +-10%)"},
                        },
                    },
                },
                "faers_cardiac_signals": {
                    "type": "array",
                    "optional": True,
                    "note": "Exact cardiac MedDRA PTs ONLY (e.g. ELECTROCARDIOGRAM QT PROLONGED, TORSADE DE POINTES, CARDIAC ARREST). Required non-empty when live FAERS reports cardiac PT >= 10 reports.",
                    "items": {
                        "type": "object",
                        "required": ["term", "count"],
                        "properties": {
                            "term": {"type": "string", "enum": sorted(CARDIAC_FAERS_PTS)},
                            "count": {"type": "integer", "minimum": 1, "note": "Live openFDA FAERS count across generic_name U medicinalproduct (verified within +-10%)"},
                        },
                    },
                },
                "clinical_safety_summary": {"type": "string", "note": "Ad-safe research synthesis only"},
            },
            "constraints": {
                "faers_disjoint_pt_sets": "Cardiac MedDRA PTs must go in faers_cardiac_signals and are REJECTED inside faers_psychiatric_signals.",
                "faers_exact_pt_matching": "Exact MedDRA PT allowlists only; RESPIRATORY DEPRESSION and ELECTROCARDIOGRAM ST SEGMENT DEPRESSION are excluded from faers_psychiatric_signals.",
            },
            "mechanically_checked_fields": [
                "task_id",
                "task_type",
                "gene",
                "faers_psychiatric_signals (exact psychiatric PT allowlist + live openFDA +-10%)",
                "faers_cardiac_signals (exact cardiac PT allowlist + live openFDA +-10%)",
                "fda_boxed_warning (if False vs live openFDA label)",
                "bbb_penetration_verdict (only when unambiguous in B3DB)",
                "clinical_safety_summary (ad-safe only)",
            ],
            "unverified_judgement_fields": [
                "ssri_prazosin_ddi_risk",
                "bbb_penetration_verdict (when absent/conflicted in B3DB)",
                "clinical_safety_summary (clinical pharmacology prose)",
            ],
            "faers_psychiatric_signals_item_required": ["term", "count"],
            "faers_cardiac_signals_item_required": ["term", "count"],
            "prefill": prefill,
            "example_shape": {
                **{k: v for k, v in prefill.items() if v},
                **({} if prefill.get("task_id") else {"task_id": "ptsd_2024:tribunal:safety:GRIA1:CHEMBL1214124"}),
                **({} if prefill.get("gene") else {"gene": "GRIA1"}),
                **({} if prefill.get("drug_name") else {"drug_name": "PERAMPANEL"}),
                **({} if prefill.get("parent_name") else {"parent_name": "PERAMPANEL"}),
                "ssri_prazosin_ddi_risk": "MODERATE",
                "bbb_penetration_verdict": "CNS_VIABLE",
                "fda_boxed_warning": None if prefill.get("drug_name") else True,
                "faers_psychiatric_signals": [{"term": "AGGRESSION", "count": 420}],
                "faers_cardiac_signals": [],
                "clinical_safety_summary": "Research synthesis of public openFDA FAERS signals only; not medical advice.",
            },
        }
    if ttype == "RED_TEAM_CHALLENGE":
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "task_type": ttype,
            "required_fields": [
                "task_id",
                "task_type",
                "gene",
                "ensembl_id",
                "challenge_category",
                "severity",
                "evidence_metrics",
                "falsification_verdict",
            ],
            "enums": {
                "challenge_category": sorted(ALLOWED_CHALLENGE_CATEGORIES),
                "severity": sorted(ALLOWED_SEVERITY),
            },
            "field_schemas": {
                "task_id": {"type": "string", **({"const": prefill["task_id"]} if prefill["task_id"] else {"minLength": 1})},
                "task_type": {"type": "string", "const": ttype},
                "gene": {"type": "string", **({"const": prefill["gene"]} if prefill["gene"] else {"minLength": 1})},
                "ensembl_id": {"type": "string", **({"const": prefill["ensembl_id"]} if prefill.get("ensembl_id") else {"minLength": 1})},
                "challenge_category": {"type": "string", "enum": sorted(ALLOWED_CHALLENGE_CATEGORIES)},
                "severity": {"type": "string", "enum": sorted(ALLOWED_SEVERITY)},
                "evidence_metrics": {
                    "type": "object",
                    "note": "Quantitative metrics supporting challenge_category (e.g. top_paralog_identity_pct, gnomad_loeuf + mouse_lethality_flag, withdrawn_drugs, boxed_warning_drugs); empty {} allowed for no_fatal_flaw_found.",
                },
                "falsification_verdict": {"type": "string", "note": "Ad-safe research synthesis only"},
            },
            "constraints": {
                "severity": "NONE iff challenge_category == 'no_fatal_flaw_found'",
                "paralog_selectivity_trap": "requires evidence_metrics.top_paralog_identity_pct (checked against live Open Targets human paralogs)",
                "constraint_lethality_liability": "verified against CC0 gnomAD v4 LOEUF < 0.35 AND CC BY 4.0 IMPC mouse developmental lethality (Broad DepMap excluded)",
                "withdrawn_or_boxed_safety": "requires non-empty evidence_metrics.withdrawn_drugs or boxed_warning_drugs",
            },
            "mechanically_checked_fields": [
                "task_id",
                "task_type",
                "gene",
                "ensembl_id",
                "challenge_category (live OT check for paralog/fetal/constraint_lethality/no_fatal_flaw)",
                "severity (NONE consistency)",
                "evidence_metrics (quantitative match where applicable)",
                "falsification_verdict (ad-safe only)",
            ],
            "unverified_judgement_fields": [
                "severity (CRITICAL vs HIGH vs MODERATE ranking)",
                "falsification_verdict (scientific prose)",
            ],
            "prefill": prefill,
            "example_shape": {
                **{k: v for k, v in prefill.items() if v},
                **({} if prefill.get("task_id") else {"task_id": "ptsd_2024:redteam:ARHGAP15"}),
                **({} if prefill.get("gene") else {"gene": "ARHGAP15"}),
                **({} if prefill.get("ensembl_id") else {"ensembl_id": "ENSG00000075884"}),
                "challenge_category": "no_fatal_flaw_found",
                "severity": "NONE",
                "evidence_metrics": {},
                "falsification_verdict": "Research synthesis: no disqualifying liability confirmed in Open Targets (CC0/CC-BY signals).",
            },
        }
    return {
        "task_type": ttype or "UNKNOWN",
        "required_fields": ["task_id", "task_type", "gene"],
        "enums": {},
        "prefill": prefill,
    }


def get_all_task_type_schemas(
    *,
    arena_dir: Path | None = None,
    direction_evidence_by_gene: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Return read-only schemas for all tribunal task types plus pinned direction grounding index."""
    ev_map = (
        direction_evidence_by_gene
        if direction_evidence_by_gene is not None
        else load_direction_evidence_map(arena_dir)
    )
    schemas = {
        tt: get_task_artifact_schema({"task_type": tt}, arena_dir=arena_dir, direction_evidence_by_gene=ev_map)
        for tt in TASK_TYPES
    }
    return {
        "ok": True,
        "schema_version": "1.0",
        "json_schema_dialect": "https://json-schema.org/draft/2020-12/schema",
        "tribunal_version": TRIBUNAL_VERSION,
        "arena_id": arena_dir.name if arena_dir is not None else None,
        "task_types": list(TASK_TYPES),
        "direction_grounding": _summarize_direction_grounding_index(ev_map),
        "schemas": schemas,
    }


def validate_artifact_shape(
    artifact: dict[str, Any],
    *,
    expected_task: dict[str, Any] | None = None,
) -> list[str]:
    """Validate an artifact's required schema fields and enums locally before signing/submission."""
    errs: list[str] = []
    if not isinstance(artifact, dict):
        return ["Artifact must be a JSON object"]
    tid = str(artifact.get("task_id") or "").strip()
    ttype = str(artifact.get("task_type") or "").strip()
    if not tid:
        errs.append("Missing non-empty 'task_id'")
    if ttype not in TASK_TYPES:
        errs.append(f"Invalid or missing 'task_type': {ttype!r} (expected one of {sorted(TASK_TYPES)})")
        return errs
    if expected_task is not None:
        exp_tid = str(expected_task.get("task_id") or "")
        exp_type = str(expected_task.get("task_type") or "")
        exp_gene = str(expected_task.get("gene") or "").strip()
        exp_ensg = str(expected_task.get("ensembl_id") or "").strip()
        if exp_tid and tid != exp_tid:
            errs.append(f"artifact.task_id {tid!r} does not match leased task_id {exp_tid!r}")
        if exp_type and ttype != exp_type:
            errs.append(f"artifact.task_type {ttype!r} does not match leased task_type {exp_type!r}")
        if exp_gene and str(artifact.get("gene") or "").strip() != exp_gene:
            errs.append(
                f"artifact gene/ensembl_id does not match leased task (expected gene={exp_gene!r}, got {artifact.get('gene')!r})"
            )
        if exp_ensg and ttype in ("DIRECTION_OF_EFFECT", "RED_TEAM_CHALLENGE"):
            if str(artifact.get("ensembl_id") or "").strip() != exp_ensg:
                errs.append(
                    f"artifact gene/ensembl_id does not match leased task (expected ensembl_id={exp_ensg!r}, got {artifact.get('ensembl_id')!r})"
                )

    if ttype == "DIRECTION_OF_EFFECT":
        if not str(artifact.get("ensembl_id") or "").strip():
            errs.append("DIRECTION_OF_EFFECT requires non-empty 'ensembl_id'")
        if str(artifact.get("proposed_direction") or "").lower() not in ALLOWED_DIRECTIONS:
            errs.append(f"Invalid proposed_direction (allowed: {sorted(ALLOWED_DIRECTIONS)})")
        if str(artifact.get("therapeutic_polarity") or "").upper() not in ALLOWED_POLARITIES:
            errs.append(f"Invalid therapeutic_polarity (allowed: {sorted(ALLOWED_POLARITIES)})")
        if str(artifact.get("confidence") or "").lower() not in ALLOWED_CONFIDENCE:
            errs.append(f"Invalid confidence (allowed: {sorted(ALLOWED_CONFIDENCE)})")
        mods = artifact.get("evidence_modalities")
        if not isinstance(mods, list) or not mods:
            errs.append("DIRECTION_OF_EFFECT requires non-empty list 'evidence_modalities'")
        else:
            for idx, m in enumerate(mods):
                if not isinstance(m, dict):
                    errs.append(f"evidence_modalities[{idx}] must be an object with modality, source_id, metric_summary")
                else:
                    for rk in ("modality", "source_id", "metric_summary"):
                        if not isinstance(m.get(rk), str) or not m[rk].strip():
                            errs.append(f"evidence_modalities[{idx}] missing non-empty string {rk!r}")
    elif ttype == "TRIAL_OUTCOME_AUDIT":
        if not str(artifact.get("source_id") or "").strip():
            errs.append("TRIAL_OUTCOME_AUDIT requires non-empty 'source_id'")
        if str(artifact.get("outcome_direction") or "").lower() not in ALLOWED_TRIAL_OUTCOMES:
            errs.append(f"Invalid outcome_direction (allowed: {sorted(ALLOWED_TRIAL_OUTCOMES)})")
        q = str(artifact.get("verbatim_quote") or "").strip()
        if len(q) < 40 or len(q.split()) < 6:
            errs.append("TRIAL_OUTCOME_AUDIT requires verbatim_quote >= 40 chars and >= 6 words")
    elif ttype == "SAFETY_FAERS_DDI":
        if str(artifact.get("ssri_prazosin_ddi_risk") or "").upper() not in ALLOWED_DDI_RISK:
            errs.append(f"Invalid ssri_prazosin_ddi_risk (allowed: {sorted(ALLOWED_DDI_RISK)})")
        if str(artifact.get("bbb_penetration_verdict") or "").upper() not in ALLOWED_BBB_VERDICT:
            errs.append(f"Invalid bbb_penetration_verdict (allowed: {sorted(ALLOWED_BBB_VERDICT)})")
        sigs = artifact.get("faers_psychiatric_signals")
        if sigs is not None:
            if not isinstance(sigs, list):
                errs.append("faers_psychiatric_signals must be a list of {term, count} objects")
            else:
                for idx, item in enumerate(sigs):
                    if not isinstance(item, dict):
                        errs.append(f"faers_psychiatric_signals[{idx}] must be an object with 'term' and 'count'")
                    else:
                        term_s = str(item.get("term") or "").strip().upper()
                        if not term_s:
                            errs.append(f"faers_psychiatric_signals[{idx}] missing non-empty string 'term'")
                        elif term_s not in PSYCHIATRIC_FAERS_PTS:
                            errs.append(
                                f"faers_psychiatric_signals[{idx}] term {term_s!r} is not an allowed psychiatric MedDRA PT"
                            )
                        cnt = item.get("count")
                        if isinstance(cnt, bool) or not isinstance(cnt, int) or cnt < 1:
                            errs.append(f"faers_psychiatric_signals[{idx}] 'count' must be an integer >= 1")
        cardiac_sigs = artifact.get("faers_cardiac_signals")
        if cardiac_sigs is not None:
            if not isinstance(cardiac_sigs, list):
                errs.append("faers_cardiac_signals must be a list of {term, count} objects")
            else:
                for idx, item in enumerate(cardiac_sigs):
                    if not isinstance(item, dict):
                        errs.append(f"faers_cardiac_signals[{idx}] must be an object with 'term' and 'count'")
                    else:
                        term_s = str(item.get("term") or "").strip().upper()
                        if not term_s:
                            errs.append(f"faers_cardiac_signals[{idx}] missing non-empty string 'term'")
                        elif term_s not in CARDIAC_FAERS_PTS:
                            errs.append(
                                f"faers_cardiac_signals[{idx}] term {term_s!r} is not an allowed cardiac MedDRA PT"
                            )
                        cnt = item.get("count")
                        if isinstance(cnt, bool) or not isinstance(cnt, int) or cnt < 1:
                            errs.append(f"faers_cardiac_signals[{idx}] 'count' must be an integer >= 1")
    elif ttype == "RED_TEAM_CHALLENGE":
        cat = str(artifact.get("challenge_category") or "").lower()
        sev = str(artifact.get("severity") or "").upper()
        if cat not in ALLOWED_CHALLENGE_CATEGORIES:
            errs.append(f"Invalid challenge_category (allowed: {sorted(ALLOWED_CHALLENGE_CATEGORIES)})")
        if sev not in ALLOWED_SEVERITY:
            errs.append(f"Invalid severity (allowed: {sorted(ALLOWED_SEVERITY)})")
        if cat == "no_fatal_flaw_found" and sev != "NONE":
            errs.append("no_fatal_flaw_found requires severity='NONE'")
        if cat in ALLOWED_CHALLENGE_CATEGORIES and cat != "no_fatal_flaw_found" and sev == "NONE":
            errs.append(f"challenge_category={cat!r} cannot have severity='NONE'")
    return errs

# First-line PTSD medications for automated DDI screening reference
PTSD_FIRST_LINE_DRUGS: tuple[str, ...] = ("SERTRALINE", "PAROXETINE", "VENLAFAXINE", "PRAZOSIN")


@dataclass(frozen=True)
class TribunalVerificationResult:
    task_id: str
    task_type: str
    agent_id: str
    owner_id: str
    passed: bool
    checks_run: int
    failures: tuple[str, ...]
    warnings: tuple[str, ...]
    verdict_digest: str
    quote_verified: bool | None = None
    faers_verified: bool | None = None
    live_api_checked: bool = False
    direction_grounded: bool | None = None
    grounding_source_ids: tuple[str, ...] = ()
    evidence_sign: int | None = None
    mechanically_checked_fields: tuple[str, ...] = ()
    unverified_judgement_fields: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["failures"] = list(self.failures)
        d["warnings"] = list(self.warnings)
        d["grounding_source_ids"] = list(self.grounding_source_ids)
        d["mechanically_checked_fields"] = list(self.mechanically_checked_fields)
        d["unverified_judgement_fields"] = list(self.unverified_judgement_fields)
        return d


# ------------------------------------------------------------------
# Activity Trace Stream (drives the Visual Live Agent Workbench)
# ------------------------------------------------------------------
def append_agent_activity(
    activity_path: Path,
    *,
    event_id: str | None = None,
    agent_id: str,
    owner_id: str,
    model_family: str,
    is_house: bool,
    task_id: str,
    task_type: str,
    gene: str,
    stage: str,
    status: str,
    duration_ms: int = 0,
    detail: str = "",
    commit_sha256: str | None = None,
    verdict_summary: dict[str, Any] | None = None,
    checks_passed: int = 0,
    checks_total: int = 0,
) -> dict[str, Any]:
    """Append a structured live-trace event to agent_activity.jsonl."""
    rec = {
        "event_id": event_id or f"evt-{secrets.token_hex(6)}",
        "timestamp_utc": utc_now_iso(),
        "agent_id": agent_id,
        "owner_id": owner_id,
        "model_family": model_family,
        "is_house": bool(is_house),
        "task_id": task_id,
        "task_type": task_type,
        "gene": gene,
        "stage": stage,  # CLAIM_TASK | FETCH_SOURCES | SEAL_COMMIT | VERIFY_PROGRAMMATIC | QUORUM_TALLY | LEDGER_SEAL
        "status": status,  # RUNNING | PASSED | FAILED | QUORUM_PENDING | RUNG_3_GRANTED | HOUSE_CAPPED
        "duration_ms": int(duration_ms),
        "detail": detail,
        "commit_sha256": commit_sha256,
        "verdict_summary": verdict_summary or {},
        "checks_passed": int(checks_passed),
        "checks_total": int(checks_total),
    }
    activity_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = activity_path.with_name(activity_path.name + ".lock")
    with exclusive_file_lock(lock_path):
        with activity_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        # Mirror recent activity + live registry/tally snapshot to site/data/agent_activity.json atomically
        try:
            site_data = activity_path.parents[2] / "site" / "data"
            if site_data.exists():
                sync_site_agent_activity(activity_path, site_data / "agent_activity.json")
        except Exception:
            pass
    return rec


def is_direction_tally_settled(tally: dict[str, Any] | None) -> bool:
    """Return True iff a DIRECTION_OF_EFFECT tally has reached verified Rung-3 quorum."""
    if not isinstance(tally, dict):
        return False
    return (
        int(tally.get("granted_rung", 0)) >= int(Rung.CROSS_CHECKED)
        and tally.get("rung3_eligible") is True
        and str(tally.get("status") or "") == "QUORUM_REACHED"
    )


def sanitize_public_direction_tally(tally: dict[str, Any] | None, *, task_type: str | None = None) -> dict[str, Any]:
    """Redact invertible winning_digest on unsettled DIRECTION_OF_EFFECT tallies."""
    out = dict(tally) if isinstance(tally, dict) else {}
    ttype = str(task_type or "").upper()
    tid = str(out.get("task_id") or "")
    is_dir = ttype == "DIRECTION_OF_EFFECT" or ":direction:" in tid.lower() or ":direction_of_effect:" in tid.lower()
    if is_dir and not is_direction_tally_settled(out):
        out["winning_digest"] = None
        out["winning_digest_blinded"] = True
    return out


def sanitize_public_activity_event(
    event: dict[str, Any],
    *,
    settled_direction_task_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Redact invertible direction digests/polarity from public activity events pending Rung-3."""
    ev = dict(event)
    ttype = str(ev.get("task_type") or "").upper()
    tid = str(ev.get("task_id") or "")
    settled = settled_direction_task_ids or set()
    if ttype == "DIRECTION_OF_EFFECT" and tid not in settled:
        det = str(ev.get("detail") or "")
        if "->" in det:
            ev["detail"] = det.split("->", 1)[0].rstrip() + " (direction blinded pending Rung-3 quorum)"
        vs = ev.get("verdict_summary")
        if isinstance(vs, dict):
            vs_clean = dict(vs)
            if "verdict_digest" in vs_clean:
                vs_clean["verdict_digest"] = None
            if "winning_digest" in vs_clean:
                vs_clean["winning_digest"] = None
                vs_clean["winning_digest_blinded"] = True
            if "polarity" in vs_clean:
                vs_clean["polarity"] = None
            vs_clean["digest_blinded_pending_rung3"] = True
            ev["verdict_summary"] = vs_clean
    return ev


def sync_site_agent_activity(activity_path: Path, out_json_path: Path, *, limit: int = 250) -> dict[str, Any]:
    """Export recent agent_activity.jsonl events + live registry & tally snapshots atomically."""
    raw_events, total_logged = read_agent_activity_with_total(activity_path, limit=limit)

    # Pull lightweight live registry & tribunal tallies so the 3s poll updates queue bars & weights live
    arena_dir = activity_path.parent
    registry_agents: list[dict[str, Any]] = []
    reg_path = arena_dir / "agent_registry.json"
    if reg_path.exists():
        try:
            registry_agents = json.loads(reg_path.read_text(encoding="utf-8")).get("agents") or []
        except Exception:
            registry_agents = []

    tribunal_live: dict[str, Any] = {}
    settled_direction_task_ids: set[str] = set()
    subs_path = arena_dir / "tribunal_submissions.json"
    if subs_path.exists():
        try:
            sdoc = json.loads(subs_path.read_text(encoding="utf-8"))
            task_type_by_id: dict[str, str] = {}
            for s in sdoc.get("submissions") or []:
                if isinstance(s, dict) and s.get("task_id") and s.get("task_type"):
                    task_type_by_id[str(s["task_id"])] = str(s["task_type"])
            raw_tallies = sdoc.get("tallies") or {}
            public_tallies: dict[str, Any] = {}
            for tid, tally in raw_tallies.items():
                tt = task_type_by_id.get(str(tid), "")
                if (tt == "DIRECTION_OF_EFFECT" or ":direction:" in str(tid).lower() or ":direction_of_effect:" in str(tid).lower()) and is_direction_tally_settled(tally):
                    settled_direction_task_ids.add(str(tid))
                public_tallies[str(tid)] = sanitize_public_direction_tally(tally, task_type=tt)
            tribunal_live = {
                "total_submissions": sdoc.get("total_submissions", 0),
                "verified_submissions": sdoc.get("verified_submissions", 0),
                "tasks_with_submissions": sdoc.get("tasks_with_submissions", 0),
                "tasks_at_rung3": sdoc.get("tasks_at_rung3", 0),
                "tallies": public_tallies,
            }
        except Exception:
            tribunal_live = {}

    events = [
        sanitize_public_activity_event(ev, settled_direction_task_ids=settled_direction_task_ids)
        for ev in raw_events
    ]
    agents: dict[str, dict[str, Any]] = {}
    for ev in events:
        aid = ev["agent_id"]
        st = agents.setdefault(
            aid,
            {
                "agent_id": aid,
                "owner_id": ev["owner_id"],
                "model_family": ev["model_family"],
                "is_house": ev["is_house"],
                "events_count": 0,
                "tasks_seen": set(),
                "last_stage": ev["stage"],
                "last_status": ev["status"],
                "last_gene": ev["gene"],
                "last_timestamp_utc": ev["timestamp_utc"],
                "last_detail": ev["detail"],
            },
        )
        st["events_count"] += 1
        st["tasks_seen"].add(ev["task_id"])
        st["last_stage"] = ev["stage"]
        st["last_status"] = ev["status"]
        st["last_gene"] = ev["gene"]
        st["last_timestamp_utc"] = ev["timestamp_utc"]
        st["last_detail"] = ev["detail"]
    agent_list = []
    for st in agents.values():
        c = dict(st)
        c["tasks_count"] = len(c.pop("tasks_seen"))
        agent_list.append(c)
    agent_list.sort(key=lambda x: x["last_timestamp_utc"], reverse=True)

    payload = {
        "updated_at_utc": utc_now_iso(),
        "total_events": total_logged,
        "returned_events": len(events),
        "agents": agent_list,
        "agent_registry": registry_agents,
        "tribunal_live": tribunal_live,
        "events": events,
    }
    atomic_write_json(out_json_path, payload, indent=2)
    return payload


def read_agent_activity_with_total(activity_path: Path, *, limit: int = 250) -> tuple[list[dict[str, Any]], int]:
    if not activity_path.exists():
        return [], 0
    out: list[dict[str, Any]] = []
    for line in activity_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            out.append(json.loads(s))
        except json.JSONDecodeError:
            continue
    return out[-limit:], len(out)


def read_agent_activity(activity_path: Path, *, limit: int = 250) -> list[dict[str, Any]]:
    events, _ = read_agent_activity_with_total(activity_path, limit=limit)
    return events


# ------------------------------------------------------------------
# Canonical Verdict Digest (allows independent agents to agree on verdicts)
# ------------------------------------------------------------------
def compute_verdict_digest(artifact: dict[str, Any]) -> str:
    """Hash only the canonical scientific verdict fields so minor prose differences don't break quorum."""
    ttype = str(artifact.get("task_type") or "")
    if ttype == "DIRECTION_OF_EFFECT":
        core = {
            "task_id": artifact.get("task_id"),
            "task_type": ttype,
            "gene": artifact.get("gene"),
            "proposed_direction": str(artifact.get("proposed_direction") or "").lower(),
            "therapeutic_polarity": str(artifact.get("therapeutic_polarity") or "").upper(),
        }
    elif ttype == "TRIAL_OUTCOME_AUDIT":
        core = {
            "task_id": artifact.get("task_id"),
            "task_type": ttype,
            "gene": artifact.get("gene"),
            "source_id": str(artifact.get("source_id") or "").upper(),
            "has_posted_results": bool(artifact.get("has_posted_results", False)),
            "outcome_direction": str(artifact.get("outcome_direction") or "").lower(),
        }
    elif ttype == "SAFETY_FAERS_DDI":
        core = {
            "task_id": artifact.get("task_id"),
            "task_type": ttype,
            "gene": artifact.get("gene"),
            "chembl_id": str(artifact.get("chembl_id") or "").upper(),
            "fda_boxed_warning": artifact.get("fda_boxed_warning"),
            "ssri_prazosin_ddi_risk": str(artifact.get("ssri_prazosin_ddi_risk") or "").upper(),
            "bbb_penetration_verdict": str(artifact.get("bbb_penetration_verdict") or "").upper(),
        }
    elif ttype == "RED_TEAM_CHALLENGE":
        core = {
            "task_id": artifact.get("task_id"),
            "task_type": ttype,
            "gene": artifact.get("gene"),
            "challenge_category": str(artifact.get("challenge_category") or "").lower(),
            "severity": str(artifact.get("severity") or "").upper(),
        }
    else:
        core = {"task_id": artifact.get("task_id"), "task_type": ttype}
    return sha256_hex(canonical_json_bytes(core))


# ------------------------------------------------------------------
# Queue Builder: Generate Hundreds of Real, Non-Busywork AI Work Units
# ------------------------------------------------------------------
def build_tribunal_queue(
    *,
    arena_dir: Path,
    arena_id: str = "ptsd_2024",
) -> dict[str, Any]:
    """Generate claimable Rung-3 Evidence Tribunal & Red-Team work units across all pinned genes."""
    pinned_path = arena_dir / "genes_tier1.json"
    pinned = json.loads(pinned_path.read_text(encoding="utf-8"))
    triage_path = arena_dir / "undrugged_triage.json"
    triage_doc = json.loads(triage_path.read_text(encoding="utf-8")) if triage_path.exists() else {}
    triage_by_gene = {t["symbol"]: t for t in triage_doc.get("targets", [])}
    direction_evidence_by_gene = load_direction_evidence_map(arena_dir)

    artifacts_dir = arena_dir / "artifacts"
    tasks: list[dict[str, Any]] = []
    seen_task_ids: set[str] = set()

    def _add_task(task: dict[str, Any]) -> None:
        tid = task["task_id"]
        if tid in seen_task_ids:
            return
        seen_task_ids.add(tid)
        tasks.append(task)

    for g in pinned.get("genes", []):
        symbol = g["symbol"]
        tier = int(g.get("tier", 1))
        art_path = artifacts_dir / f"{symbol}.json"
        if not art_path.exists():
            continue
        env = json.loads(art_path.read_text(encoding="utf-8"))
        art = env.get("reveal", {}).get("artifact", {})
        ensg = art.get("ensembl_id")
        supp4 = g.get("supp4_evidence") or {}
        triage = triage_by_gene.get(symbol)
        qual = (triage or {}).get("qualification") or {}
        brain_expr = qual.get("adult_brain_expression") or {}
        paralogs = qual.get("paralog_selectivity") or {}

        # 1. DIRECTION_OF_EFFECT — every protein-coding / mapped gene
        if ensg:
            signed_summary = summarize_gene_signed_direction(symbol, direction_evidence_by_gene)
            has_signed = bool(signed_summary.get("grounded"))
            priority = "VERIFY" if has_signed else ("HIGH" if tier == 1 else "MEDIUM")
            _add_task(
                {
                    "task_id": f"{arena_id}:tribunal:direction:{symbol}",
                    "task_type": "DIRECTION_OF_EFFECT",
                    "gene": symbol,
                    "tier": tier,
                    "ensembl_id": ensg,
                    "priority": priority,
                    "status": "OPEN",
                    "required_independent_owners": 3,
                    "required_model_families": 2,
                    "prompt_summary": (
                        f"Resolve PTSD risk direction-of-effect & therapeutic polarity for {symbol} ({ensg}, Tier {tier}). "
                        f"Cite pinned signed Nievergelt 2024 ST16/ST17/ST20 sources when available; otherwise submit 'unresolved' "
                        f"(supporting GTEx adult brain {brain_expr.get('expression_status', 'check')} and mouse KO phenotypes do not ground direction)."
                    ),
                    "context": {
                        "has_pinned_signed_evidence": has_signed,
                        "signed_source_ids_available": list(signed_summary.get("source_ids") or []),
                        "supp4_evidence": supp4,
                        "adult_brain_expression": brain_expr,
                        "mouse_ptsd_hits": qual.get("ptsd_relevant_mouse_hits", []),
                    },
                    "cli_claim_command": f"python -m swarm_hunt submit-tribunal --envelope YOUR_ENVELOPE.json --model-family YOUR_MODEL  # {arena_id}:tribunal:direction:{symbol}",
                }
            )

        drugs = art.get("drugs") or []
        seen_ncts: set[str] = set()
        seen_parents: set[str] = set()

        for d in drugs:
            dname = str(d.get("name") or "").strip()
            pname = str(d.get("parent_name") or dname).strip()
            cid = str(d.get("chembl_id") or "")
            try:
                ch_phase = float(d.get("chembl_max_phase") or 0)
            except (TypeError, ValueError):
                ch_phase = 0.0
            is_late = bool(d.get("is_late_stage")) or ch_phase >= 3.0

            # 2. TRIAL_OUTCOME_AUDIT — every unique PTSD clinical trial hit
            for hit in d.get("ptsd_registry_hits") or []:
                nct = str(hit.get("nct_id") or "").upper()
                if not nct or nct in seen_ncts:
                    continue
                seen_ncts.add(nct)
                _add_task(
                    {
                        "task_id": f"{arena_id}:tribunal:trial:{symbol}:{nct}",
                        "task_type": "TRIAL_OUTCOME_AUDIT",
                        "gene": symbol,
                        "tier": tier,
                        "drug_name": dname,
                        "chembl_id": cid,
                        "source_id": nct,
                        "priority": "HIGH",
                        "status": "OPEN",
                        "required_independent_owners": 3,
                        "required_model_families": 2,
                        "prompt_summary": (
                            f"Audit ClinicalTrials.gov {nct} ({dname} on {symbol}): verify whether results are posted, "
                            f"extract primary PTSD endpoint & outcome direction, and supply an exact verbatim quote "
                            f"verified character-for-character against CT.gov v2 JSON."
                        ),
                        "context": {
                            "brief_title": hit.get("brief_title", ""),
                            "overall_status": hit.get("overall_status", ""),
                            "phase": hit.get("phase", ""),
                            "is_drug_intervention_match": hit.get("is_drug_intervention_match"),
                        },
                        "cli_claim_command": f"python -m swarm_hunt submit-tribunal --envelope YOUR_ENVELOPE.json --model-family YOUR_MODEL  # {arena_id}:tribunal:trial:{symbol}:{nct}",
                    }
                )

            # 2b. TRIAL_OUTCOME_AUDIT for top Europe PMC preclinical/clinical papers on drugged genes
            lit_rows = d.get("europepmc_oa_sample") or d.get("literature_hits") or []
            for lit in lit_rows[:1]:
                lit_id = str(lit.get("pmcid") or lit.get("pmid") or "").strip()
                if not lit_id:
                    continue
                clean_id = lit_id.upper() if lit_id.upper().startswith("PMC") else f"PMID_{lit_id}"
                _add_task(
                    {
                        "task_id": f"{arena_id}:tribunal:lit:{symbol}:{clean_id}",
                        "task_type": "TRIAL_OUTCOME_AUDIT",
                        "gene": symbol,
                        "tier": tier,
                        "drug_name": dname,
                        "parent_name": pname,
                        "chembl_id": cid,
                        "source_id": lit_id,
                        "priority": "MEDIUM",
                        "status": "OPEN",
                        "required_independent_owners": 3,
                        "required_model_families": 2,
                        "prompt_summary": (
                            f"Extract outcome polarity & verbatim quote from Europe PMC {lit_id} ({dname} / {symbol} PTSD literature). "
                            f"Quote is programmatically verified against Europe PMC XML/abstract."
                        ),
                        "context": {
                            "title": lit.get("title", ""),
                            "year": lit.get("pub_year", ""),
                        },
                        "cli_claim_command": f"python -m swarm_hunt submit-tribunal --envelope YOUR_ENVELOPE.json  # task: {arena_id}:tribunal:lit:{symbol}:{clean_id}",
                    }
                )

            # 3. SAFETY_FAERS_DDI — every unique late-stage parent molecule on drugged genes
            parent_key = str(d.get("parent_chembl_id") or cid or pname).upper()
            if is_late and parent_key not in seen_parents:
                seen_parents.add(parent_key)
                _add_task(
                    {
                        "task_id": f"{arena_id}:tribunal:safety:{symbol}:{cid}",
                        "task_type": "SAFETY_FAERS_DDI",
                        "gene": symbol,
                        "tier": tier,
                        "drug_name": dname,
                        "parent_name": pname,
                        "chembl_id": cid,
                        "priority": "HIGH" if tier == 1 else "MEDIUM",
                        "status": "OPEN",
                        "required_independent_owners": 3,
                        "required_model_families": 2,
                        "prompt_summary": (
                            f"Audit openFDA FAERS psychiatric/cardiac signals, BBB viability, FDA boxed warnings, "
                            f"and CYP/PD drug-drug interactions with {', '.join(PTSD_FIRST_LINE_DRUGS)} for {dname} ({cid}) on {symbol}."
                        ),
                        "context": {
                            "bbb_class": d.get("bbb_class"),
                            "fda_boxed_warning": d.get("fda_boxed_warning"),
                            "chembl_withdrawn_flag": d.get("chembl_withdrawn_flag"),
                            "action_type": d.get("action_type"),
                        },
                        "cli_claim_command": f"python -m swarm_hunt submit-tribunal --envelope YOUR_ENVELOPE.json --model-family YOUR_MODEL  # {arena_id}:tribunal:safety:{symbol}:{cid}",
                    }
                )

        # 4. RED_TEAM_CHALLENGE — adversarial falsification bounty for every drugged gene AND every Tier-A/high-risk undrugged target
        is_tier_a = (triage or {}).get("gpu_tier") == "TIER_A_READY_TO_DOCK"
        is_fetal_risk = brain_expr.get("expression_status") == "FETAL_ONLY_RISK"
        is_high_paralog = paralogs.get("selectivity_risk") == "HIGH"
        if drugs or is_tier_a or is_fetal_risk or (tier == 1 and is_high_paralog):
            _add_task(
                {
                    "task_id": f"{arena_id}:redteam:{symbol}",
                    "task_type": "RED_TEAM_CHALLENGE",
                    "gene": symbol,
                    "tier": tier,
                    "ensembl_id": ensg,
                    "priority": "HIGH" if (is_tier_a or drugs) else "MEDIUM",
                    "status": "OPEN",
                    "required_independent_owners": 3,
                    "required_model_families": 2,
                    "prompt_summary": (
                        f"Adversarial Red-Team Bounty on {symbol}: hunt for fatal scientific/translational flaws "
                        f"(fetal-only expression, >60% paralog selectivity trap, gnomAD LOEUF < 0.35 + IMPC mouse lethality, "
                        f"withdrawn/boxed safety, unflagged negative RCT, or BBB efflux failure) backed by live verifiable metrics."
                    ),
                    "context": {
                        "gpu_tier": (triage or {}).get("gpu_tier"),
                        "drug_count": len(drugs),
                        "adult_brain_expression": brain_expr,
                        "paralog_selectivity": paralogs,
                    },
                    "cli_claim_command": f"python -m swarm_hunt submit-tribunal --envelope YOUR_ENVELOPE.json --model-family YOUR_MODEL  # {arena_id}:redteam:{symbol}",
                }
            )

    # Preserve existing quorum tallies if tribunal_submissions.json is already present
    subs_path = arena_dir / "tribunal_submissions.json"
    if subs_path.exists():
        try:
            tallies = json.loads(subs_path.read_text(encoding="utf-8")).get("tallies") or {}
            for t in tasks:
                tl = tallies.get(t["task_id"])
                if isinstance(tl, dict):
                    if int(tl.get("granted_rung", 0)) >= int(Rung.CROSS_CHECKED):
                        t["status"] = "RUNG_3_VERIFIED"
                    elif tl.get("status") == "HOUSE_ONLY_ESTIMATE":
                        t["status"] = "HOUSE_SEEDED_NEEDS_QUORUM"
                    else:
                        t["status"] = "QUORUM_PENDING"
                    t["quorum"] = sanitize_public_direction_tally(tl, task_type=t.get("task_type"))
        except Exception:
            pass

    by_type = {t: sum(1 for x in tasks if x["task_type"] == t) for t in TASK_TYPES}
    queue_doc = {
        "schema_version": "1.0",
        "tribunal_version": TRIBUNAL_VERSION,
        "generated_at_utc": utc_now_iso(),
        "arena_id": arena_id,
        "counts": {
            "total_tasks": len(tasks),
            "by_type": by_type,
            "tier1_tasks": sum(1 for x in tasks if x.get("tier") == 1),
            "tier2_tasks": sum(1 for x in tasks if x.get("tier") == 2),
        },
        "tasks": tasks,
    }

    out_path = arena_dir / "tribunal_queue.json"
    atomic_write_json(out_path, queue_doc, indent=2)
    return queue_doc


# ------------------------------------------------------------------
# Programmatic Verifier (Anti-Hallucination Quote + Live API Checks)
# ------------------------------------------------------------------
def _trim_quote_words(text: str, max_len: int = 240) -> str:
    """Trim a quote cleanly on a word boundary without truncating mid-word."""
    collapsed = re.sub(r"\s+", " ", (text or "").strip())
    if len(collapsed) <= max_len:
        return collapsed
    cut = collapsed[: max_len + 1]
    sp = cut.rfind(" ")
    if sp >= 40:
        return cut[:sp].rstrip(" ,;:-")
    return collapsed[:max_len].strip()


def _flatten_ctgov_substantive_text(study: dict[str, Any]) -> str:
    """Flatten substantive protocol & results narrative fields (excluding condition/keyword boilerplate)."""
    chunks: list[str] = []

    def _walk(node: Any) -> None:
        if isinstance(node, str):
            chunks.append(node)
        elif isinstance(node, list):
            for it in node:
                _walk(it)
        elif isinstance(node, dict):
            for v in node.values():
                _walk(v)

    proto = study.get("protocolSection") or {}
    ident = proto.get("identificationModule") or {}
    for k in ("officialTitle", "briefTitle"):
        if ident.get(k):
            chunks.append(str(ident[k]))
    _walk(proto.get("descriptionModule") or {})
    _walk(proto.get("outcomesModule") or {})
    _walk(study.get("resultsSection") or {})
    return normalize_quote_text(" ".join(chunks))


def verify_tribunal_submission(
    envelope: dict[str, Any],
    *,
    client: SourceClient | None = None,
    verify_live_apis: bool = True,
    expected_pubkey_hex: str | None = None,
    leased_task: dict[str, Any] | None = None,
    direction_evidence_by_gene: dict[str, list[dict[str, Any]]] | None = None,
) -> TribunalVerificationResult:
    """Deterministically verify a Rung-3 Tribunal or Red-Team commit-reveal submission."""
    failures: list[str] = []
    warnings: list[str] = []
    checks = 0
    quote_verified: bool | None = None
    faers_verified: bool | None = None
    direction_grounded: bool | None = None
    grounding_source_ids: tuple[str, ...] = ()
    evidence_sign: int | None = None
    checked_fields: list[str] = ["commit_reveal_sha256", "task_id", "task_type"]
    unverified_fields: list[str] = []

    commit_raw = envelope.get("commit") or {}
    reveal_raw = envelope.get("reveal") or {}
    art = reveal_raw.get("artifact") or {}
    salt = str(reveal_raw.get("salt") or "")

    task_id = str(art.get("task_id") or commit_raw.get("task_id") or "UNKNOWN")
    task_type = str(art.get("task_type") or "UNKNOWN")
    agent_id = str(commit_raw.get("agent_id") or "UNKNOWN")
    owner_id = str(commit_raw.get("owner_id") or "UNKNOWN")

    # 1. Commit-reveal cryptographic verification + metadata binding
    checks += 1
    try:
        commit_rec = CommitRecord(
            task_id=str(commit_raw["task_id"]),
            owner_id=str(commit_raw["owner_id"]),
            agent_id=str(commit_raw["agent_id"]),
            lease_version=int(commit_raw["lease_version"]),
            commit_sha256=str(commit_raw["commit_sha256"]),
            committed_at_utc=str(commit_raw["committed_at_utc"]),
        )
        ok = verify_reveal(commit_rec, artifact=art, salt=salt)
        if not ok:
            failures.append("Commit-reveal SHA-256 digest mismatch")
    except Exception as exc:
        failures.append(f"Malformed commit record: {exc}")

    checks += 1
    if commit_raw.get("task_id") != art.get("task_id"):
        failures.append("Commit task_id does not match artifact task_id")

    # 1b. RFC 8032 Ed25519 signature check (mandatory whenever attached OR agent pubkey is registered)
    commit_sig = envelope.get("commit_signature")
    if expected_pubkey_hex or commit_sig is not None:
        checks += 1
        checked_fields.append("commit_signature_ed25519")
        if not isinstance(commit_sig, dict):
            failures.append("Missing Ed25519 commit_signature required for registered public key")
        else:
            pub_hex = str(commit_sig.get("pubkey_hex") or "").strip()
            sig_hex = str(commit_sig.get("signature_hex") or "").strip()
            if expected_pubkey_hex and pub_hex.lower() != expected_pubkey_hex.lower():
                failures.append("Ed25519 commit_signature pubkey_hex does not match registered agent public key")
            elif not verify_canonical_payload(pub_hex, commit_raw, sig_hex, domain=COMMIT_SIGNATURE_DOMAIN):
                failures.append("Ed25519 commit_signature verification failed over canonical commit record")

    # 1c. Strict leased-task binding (prevents case/symbol/ENSG swap attacks, e.g. 'cacna1e' or wrong gene)
    task_gene = ""
    task_ensg = ""
    if leased_task is not None:
        checks += 1
        checked_fields.append("leased_task_binding")
        task_gene = str(leased_task.get("gene") or "").strip()
        task_ensg = str(leased_task.get("ensembl_id") or "").strip()
        exp_tid = str(leased_task.get("task_id") or "").strip()
        exp_type = str(leased_task.get("task_type") or "").strip()
        art_gene_raw = str(art.get("gene") or "").strip()
        art_ensg_raw = str(art.get("ensembl_id") or "").strip()
        if exp_tid and task_id != exp_tid:
            failures.append(f"artifact task_id {task_id!r} does not match leased task {exp_tid!r}")
        if exp_type and task_type != exp_type:
            failures.append(f"artifact task_type {task_type!r} does not match leased task {exp_type!r}")
        if task_gene and art_gene_raw != task_gene:
            failures.append(
                f"artifact gene/ensembl_id does not match leased task (expected gene={task_gene!r}, got {art_gene_raw!r})"
            )
        if task_ensg and task_type in ("DIRECTION_OF_EFFECT", "RED_TEAM_CHALLENGE") and art_ensg_raw != task_ensg:
            failures.append(
                f"artifact gene/ensembl_id does not match leased task (expected ensembl_id={task_ensg!r}, got {art_ensg_raw!r})"
            )

    # 2. Ad-safe & Rung-4 cap check on rationale/summary prose
    checks += 1
    checked_fields.append("ad_safe_text_policy")
    prose = " ".join(
        str(art.get(k) or "")
        for k in ("rationale", "safety_notes", "clinical_safety_summary", "falsification_verdict")
    )
    ad_violations = check_ad_safe_text(prose, rung=int(Rung.CROSS_CHECKED))
    if ad_violations:
        failures.extend(f"Ad-safe violation: {v}" for v in ad_violations)

    # 3. Task-type schema validation + live programmatic cross-checks
    checks += 1
    if task_type not in TASK_TYPES:
        failures.append(f"Unknown task_type: {task_type}")

    elif task_type == "DIRECTION_OF_EFFECT":
        gene = str(art.get("gene") or "").strip()
        ensg = str(art.get("ensembl_id") or "").strip()
        d_val = str(art.get("proposed_direction") or "").lower()
        pol = str(art.get("therapeutic_polarity") or "").upper()
        conf = str(art.get("confidence") or "").lower()
        mods = art.get("evidence_modalities") or []
        checked_fields.extend(
            [
                "gene",
                "ensembl_id",
                "proposed_direction",
                "therapeutic_polarity",
                "evidence_modalities[].source_id",
            ]
        )
        unverified_fields.extend(["confidence", "evidence_modalities[].metric_summary", "rationale"])

        if not ensg:
            failures.append("DIRECTION_OF_EFFECT requires a non-empty ensembl_id")
        if d_val not in ALLOWED_DIRECTIONS:
            failures.append(f"Invalid proposed_direction: {d_val!r}")
        if pol not in ALLOWED_POLARITIES:
            failures.append(f"Invalid therapeutic_polarity: {pol!r}")
        if conf not in ALLOWED_CONFIDENCE:
            failures.append(f"Invalid confidence: {conf!r}")
        if not isinstance(mods, list) or not mods:
            failures.append("DIRECTION_OF_EFFECT requires at least one structured evidence_modalities entry")
        else:
            for idx, m in enumerate(mods):
                if not isinstance(m, dict):
                    failures.append(f"evidence_modalities[{idx}] must be an object")
                    continue
                for req_k in ("modality", "source_id", "metric_summary"):
                    if not isinstance(m.get(req_k), str) or not m[req_k].strip():
                        failures.append(f"evidence_modalities[{idx}] missing non-empty string {req_k!r}")
        if d_val == "unresolved" and pol not in ("UNRESOLVED", "CONTEXT_DEPENDENT"):
            failures.append(
                f"Contradictory verdict: proposed_direction='unresolved' cannot claim therapeutic_polarity={pol!r}"
            )
        elif d_val == "up" and pol == "ACTIVATE_OR_PAM":
            failures.append(
                "Contradictory verdict: risk-increasing proposed_direction='up' cannot claim therapeutic_polarity='ACTIVATE_OR_PAM' (use INHIBIT_OR_NAM or CONTEXT_DEPENDENT)"
            )
        elif d_val == "down" and pol == "INHIBIT_OR_NAM":
            failures.append(
                "Contradictory verdict: risk-decreasing proposed_direction='down' cannot claim therapeutic_polarity='INHIBIT_OR_NAM' (use ACTIVATE_OR_PAM or CONTEXT_DEPENDENT)"
            )

        if verify_live_apis and client is not None and ensg and gene:
            checks += 1
            ot = client.open_targets_resolve_gene(task_gene or gene)
            live_ensg = (ot or {}).get("ensembl_id") or (ot or {}).get("id")
            if live_ensg and live_ensg != ensg:
                failures.append(f"Ensembl mismatch for {task_gene or gene}: claimed {ensg}, live {live_ensg}")

        # Hard sign-comparison gate keyed strictly by the leased task's gene (server-side pinned table).
        # mousePhenotypes, baselineExpression, Europe PMC mentions, and metric_summary text NEVER ground direction.
        checks += 1
        lookup_gene = (task_gene or gene).upper()
        pinned_rows = (direction_evidence_by_gene or {}).get(lookup_gene, [])
        cited_ids = {
            str(m.get("source_id") or "").strip()
            for m in (mods if isinstance(mods, list) else [])
            if isinstance(m, dict) and str(m.get("source_id") or "").strip()
        }
        used_rows = [r for r in pinned_rows if str(r.get("source_id") or "").strip() in cited_ids]

        if d_val in ("up", "down"):
            if not used_rows:
                direction_grounded = False
                failures.append(
                    f"ungrounded direction for {lookup_gene}: no pinned signed directional source_id cited for this gene; "
                    "submit 'unresolved' (mousePhenotypes, Europe PMC, and free-text metric_summary never ground direction)"
                )
            else:
                all_signs = {int(r["sign"]) for r in used_rows} | {int(r["sign"]) for r in pinned_rows}
                if len(all_signs) > 1:
                    direction_grounded = False
                    failures.append(
                        f"signed evidence conflicts across pinned sources for {lookup_gene}; "
                        "only 'unresolved' (with UNRESOLVED or CONTEXT_DEPENDENT polarity) is accepted"
                    )
                else:
                    ev_sign = next(iter(all_signs))
                    expected_dir = "up" if ev_sign > 0 else "down"
                    if d_val != expected_dir:
                        direction_grounded = False
                        # NB-3: Do NOT reveal expected_dir or ev_sign in 422 responses (closes active sign oracle)
                        failures.append(
                            f"direction contradicts signed evidence for {lookup_gene} "
                            "(re-check Nievergelt et al. 2024 MOESM4_ESM.xlsx ST16/ST17/ST20)"
                        )
                    else:
                        evidence_sign = ev_sign
                        direction_grounded = True
                        grounding_source_ids = tuple(sorted({str(r["source_id"]) for r in used_rows}))
        elif d_val == "unresolved":
            direction_grounded = True

    elif task_type == "TRIAL_OUTCOME_AUDIT":
        src_id = str(art.get("source_id") or "").strip()
        outcome = str(art.get("outcome_direction") or "").lower()
        quote = str(art.get("verbatim_quote") or "").strip()
        words = [w for w in re.split(r"\s+", quote) if w]
        checked_fields.extend(["gene", "source_id", "has_posted_results", "verbatim_quote"])
        unverified_fields.extend(["outcome_direction", "primary_endpoint", "safety_notes"])
        if not src_id:
            failures.append("TRIAL_OUTCOME_AUDIT requires non-empty source_id (NCT/PMCID/PMID)")
        if outcome not in ALLOWED_TRIAL_OUTCOMES:
            failures.append(f"Invalid outcome_direction: {outcome!r}")
        if len(quote) < 40 or len(words) < 6:
            failures.append(
                "TRIAL_OUTCOME_AUDIT requires a substantive verbatim_quote (>= 40 chars and >= 6 words)"
            )
        if re.match(r"^NCT\d{8}$", src_id.upper()) and not bool(art.get("has_posted_results")):
            if outcome in ("improved", "worsened"):
                failures.append(
                    f"Contradictory trial outcome: cannot claim outcome_direction={outcome!r} on {src_id} when has_posted_results=False"
                )

        if verify_live_apis and client is not None and src_id and len(quote) >= 40 and len(words) >= 6:
            checks += 1
            norm_q = normalize_quote_text(quote)
            if re.match(r"^NCT\d{8}$", src_id.upper()):
                study = client.ctgov_study_full(src_id.upper())
                if study is None:
                    failures.append(f"CT.gov study {src_id} could not be fetched")
                    quote_verified = False
                else:
                    live_has_results = bool(study.get("hasResults"))
                    if bool(art.get("has_posted_results")) != live_has_results:
                        failures.append(
                            f"has_posted_results mismatch for {src_id}: claimed {art.get('has_posted_results')}, live CT.gov hasResults={live_has_results}"
                        )
                    corpus = _flatten_ctgov_substantive_text(study)
                    if norm_q in corpus:
                        quote_verified = True
                    else:
                        quote_verified = False
                        failures.append(
                            f"Fabricated or non-substantive verbatim_quote not found in live CT.gov protocol/results text for {src_id}"
                        )
            else:
                epmc = client.europepmc_article_text(src_id)
                if epmc.get("license_rejected"):
                    failures.append(
                        f"Europe PMC article {src_id} carries non-SA-compatible license ({epmc.get('license')!r}); excluded from CC BY-SA 4.0 outputs"
                    )
                    quote_verified = False
                elif not epmc.get("found"):
                    failures.append(f"Europe PMC article {src_id} not found")
                    quote_verified = False
                else:
                    corpus = normalize_quote_text(str(epmc.get("text") or ""))
                    if norm_q in corpus:
                        quote_verified = True
                    else:
                        quote_verified = False
                        failures.append(f"Fabricated or unmatched verbatim_quote not found in live Europe PMC {src_id}")

    elif task_type == "SAFETY_FAERS_DDI":
        ddi = str(art.get("ssri_prazosin_ddi_risk") or "").upper()
        bbb = str(art.get("bbb_penetration_verdict") or "").upper()
        faers_psych_claimed = art.get("faers_psychiatric_signals")
        faers_cardiac_claimed = art.get("faers_cardiac_signals")
        if faers_psych_claimed is None:
            faers_psych_claimed = []
        if faers_cardiac_claimed is None:
            faers_cardiac_claimed = []

        checked_fields.extend(["gene", "faers_psychiatric_signals", "faers_cardiac_signals"])
        unverified_fields.extend(["ssri_prazosin_ddi_risk", "clinical_safety_summary"])

        if ddi not in ALLOWED_DDI_RISK:
            failures.append(f"Invalid ssri_prazosin_ddi_risk: {ddi!r}")
        if bbb not in ALLOWED_BBB_VERDICT:
            failures.append(f"Invalid bbb_penetration_verdict: {bbb!r}")
        if not isinstance(faers_psych_claimed, list):
            failures.append("faers_psychiatric_signals must be a list")
        else:
            for idx, item in enumerate(faers_psych_claimed):
                if not isinstance(item, dict):
                    failures.append(f"faers_psychiatric_signals[{idx}] must be an object with 'term' and 'count'")
                    continue
                term_u = str(item.get("term") or "").strip().upper()
                if term_u in CARDIAC_FAERS_PTS:
                    failures.append(
                        f"Cardiac MedDRA PT {term_u!r} is not allowed in faers_psychiatric_signals; place it in faers_cardiac_signals"
                    )
                elif term_u not in PSYCHIATRIC_FAERS_PTS:
                    failures.append(
                        f"Non-psychiatric or unrecognised MedDRA PT {term_u!r} in faers_psychiatric_signals (exact psychiatric PT allowlist enforced)"
                    )

        if not isinstance(faers_cardiac_claimed, list):
            failures.append("faers_cardiac_signals must be a list")
        else:
            for idx, item in enumerate(faers_cardiac_claimed):
                if not isinstance(item, dict):
                    failures.append(f"faers_cardiac_signals[{idx}] must be an object with 'term' and 'count'")
                    continue
                term_u = str(item.get("term") or "").strip().upper()
                if term_u not in CARDIAC_FAERS_PTS:
                    failures.append(
                        f"Non-cardiac or unrecognised MedDRA PT {term_u!r} in faers_cardiac_signals (exact cardiac PT allowlist enforced)"
                    )

        query_drug = str(art.get("parent_name") or art.get("drug_name") or "").strip()
        alt_drug = str(art.get("drug_name") or "").strip()
        b3_mechanically_checked = False
        if (
            verify_live_apis
            and client is not None
            and query_drug
            and isinstance(faers_psych_claimed, list)
            and isinstance(faers_cardiac_claimed, list)
        ):
            checks += 1
            live_faers = client.openfda_faers_reactions(query_drug)
            if not live_faers.get("found") and alt_drug and alt_drug.upper() != query_drug.upper():
                live_faers = client.openfda_faers_reactions(alt_drug)
            live_psych = live_faers.get("psychiatric_signals") or []
            live_cardiac = live_faers.get("cardiac_signals") or []
            live_map = {str(r["term"]).upper(): int(r["count"]) for r in (live_faers.get("top_reactions") or [])}
            live_map.update({str(r["term"]).upper(): int(r["count"]) for r in live_psych})
            live_map.update({str(r["term"]).upper(): int(r["count"]) for r in live_cardiac})
            pt_fallback_cache: dict[str, int] = {}

            def _resolve_live_pt_count(term_upper: str, allowlist: frozenset[str]) -> int | None:
                if term_upper in live_map:
                    return live_map[term_upper]
                if term_upper not in allowlist or not hasattr(client, "openfda_faers_pt_count"):
                    return None
                if term_upper in pt_fallback_cache:
                    return pt_fallback_cache[term_upper]
                pt_res = client.openfda_faers_pt_count(query_drug, term_upper)
                cnt = int(pt_res.get("count", 0))
                if cnt == 0 and alt_drug and alt_drug.upper() != query_drug.upper():
                    pt_alt = client.openfda_faers_pt_count(alt_drug, term_upper)
                    cnt = int(pt_alt.get("count", 0))
                pt_fallback_cache[term_upper] = cnt
                return cnt if cnt > 0 else None

            bad_terms: list[str] = []
            if not faers_psych_claimed:
                significant_psych = [r for r in live_psych if int(r.get("count", 0)) >= 10]
                if significant_psych:
                    top_str = ", ".join(f"{r['term']} ({r['count']})" for r in significant_psych[:3])
                    bad_terms.append(f"Omitted live openFDA FAERS psychiatric signals: {top_str}")
            else:
                for item in faers_psych_claimed:
                    if not isinstance(item, dict):
                        bad_terms.append("non-object psychiatric FAERS signal item")
                        continue
                    term = str(item.get("term") or "").strip().upper()
                    try:
                        claimed_cnt = int(item.get("count") or 0)
                    except (TypeError, ValueError):
                        bad_terms.append(f"{term}: invalid count")
                        continue
                    live_cnt = _resolve_live_pt_count(term, PSYCHIATRIC_FAERS_PTS)
                    if live_cnt is None:
                        bad_terms.append(f"{term} (not found in live openFDA FAERS)")
                    elif live_cnt > 0 and abs(claimed_cnt - live_cnt) / max(live_cnt, 1) > 0.10:
                        bad_terms.append(f"{term}: claimed count={claimed_cnt}, live FAERS={live_cnt}")

            if not faers_cardiac_claimed:
                significant_cardiac = [r for r in live_cardiac if int(r.get("count", 0)) >= 10]
                if significant_cardiac:
                    top_str = ", ".join(f"{r['term']} ({r['count']})" for r in significant_cardiac[:3])
                    bad_terms.append(f"Omitted live FAERS cardiac signals: {top_str}")
            else:
                for item in faers_cardiac_claimed:
                    if not isinstance(item, dict):
                        bad_terms.append("non-object cardiac FAERS signal item")
                        continue
                    term = str(item.get("term") or "").strip().upper()
                    try:
                        claimed_cnt = int(item.get("count") or 0)
                    except (TypeError, ValueError):
                        bad_terms.append(f"{term}: invalid count")
                        continue
                    live_cnt = _resolve_live_pt_count(term, CARDIAC_FAERS_PTS)
                    if live_cnt is None:
                        bad_terms.append(f"{term} (not found in live openFDA FAERS)")
                    elif live_cnt > 0 and abs(claimed_cnt - live_cnt) / max(live_cnt, 1) > 0.10:
                        bad_terms.append(f"{term}: claimed count={claimed_cnt}, live FAERS={live_cnt}")

            if bad_terms:
                faers_verified = False
                failures.append(f"FAERS count/term mismatch: {'; '.join(bad_terms)}")
            else:
                faers_verified = True

            # Optional two-drug FAERS co-administration DDI pair verification (Charter v3.1 Section 5)
            ddi_pairs_claimed = art.get("faers_ddi_pair_signals")
            if isinstance(ddi_pairs_claimed, list) and ddi_pairs_claimed and hasattr(client, "openfda_faers_ddi_pair_count"):
                checks += 1
                checked_fields.append("faers_ddi_pair_signals")
                bad_ddi: list[str] = []
                for idx, pair in enumerate(ddi_pairs_claimed):
                    if not isinstance(pair, dict):
                        bad_ddi.append(f"faers_ddi_pair_signals[{idx}] must be an object")
                        continue
                    co_drug = str(pair.get("co_drug") or "").strip().upper()
                    pt_opt = str(pair.get("term") or "").strip().upper() or None
                    try:
                        claimed_pair_cnt = int(pair.get("count") or 0)
                    except (TypeError, ValueError):
                        bad_ddi.append(f"co_drug={co_drug}: invalid count")
                        continue
                    live_pair = client.openfda_faers_ddi_pair_count(query_drug, co_drug, pt_opt)
                    if live_pair.get("queried"):
                        live_pair_cnt = int(live_pair.get("count", 0))
                        if live_pair_cnt == 0 and claimed_pair_cnt > 0:
                            bad_ddi.append(f"{query_drug}+{co_drug} ({pt_opt or 'ANY'}): claimed {claimed_pair_cnt}, live FAERS=0")
                        elif live_pair_cnt > 0 and abs(claimed_pair_cnt - live_pair_cnt) / max(live_pair_cnt, 1) > 0.15:
                            bad_ddi.append(f"{query_drug}+{co_drug} ({pt_opt or 'ANY'}): claimed {claimed_pair_cnt}, live FAERS={live_pair_cnt}")
                if bad_ddi:
                    faers_verified = False
                    failures.append(f"FAERS two-drug DDI mismatch: {'; '.join(bad_ddi)}")
            warnings.append(
                "FAERS signals are spontaneous-report disproportionality flags only (no exposed denominator, "
                "indication confounding, notoriety bias) — hypothesis flagging, not causal DDI proof."
            )

            # Live FDA Boxed Warning cross-check (prevent hiding an active FDA Boxed Warning)
            if hasattr(client, "openfda_drug_label") and art.get("fda_boxed_warning") is False:
                checks += 1
                checked_fields.append("fda_boxed_warning")
                lbl = client.openfda_drug_label(query_drug)
                if lbl.get("found") and lbl.get("has_boxed_warning") is True:
                    failures.append(
                        f"fda_boxed_warning=False contradicts live openFDA Boxed Warning on {query_drug}"
                    )

            # Live B3DB BBB cross-check (prevent inverting unambiguous empirical BBB+/BBB-)
            if hasattr(client, "lookup_b3db") and bbb in ("CNS_VIABLE", "PERIPHERAL_ONLY"):
                checks += 1
                b3 = client.lookup_b3db(name=query_drug) or (
                    client.lookup_b3db(name=alt_drug) if alt_drug else {}
                )
                if b3 and not b3.get("bbb_conflict"):
                    b3_mechanically_checked = True
                    checked_fields.append("bbb_penetration_verdict (B3DB)")
                    if b3.get("bbb_class") == "BBB-" and bbb == "CNS_VIABLE":
                        failures.append(
                            f"bbb_penetration_verdict='CNS_VIABLE' contradicts unambiguous B3DB BBB- for {query_drug}"
                        )
                    elif b3.get("bbb_class") == "BBB+" and bbb == "PERIPHERAL_ONLY":
                        failures.append(
                            f"bbb_penetration_verdict='PERIPHERAL_ONLY' contradicts unambiguous B3DB BBB+ for {query_drug}"
                        )
        if not b3_mechanically_checked:
            unverified_fields.append("bbb_penetration_verdict")

    elif task_type == "RED_TEAM_CHALLENGE":
        cat = str(art.get("challenge_category") or "").lower()
        sev = str(art.get("severity") or "").upper()
        ensg = str(art.get("ensembl_id") or "").strip()
        metrics = art.get("evidence_metrics") or {}
        checked_fields.extend(["gene", "ensembl_id", "challenge_category", "severity (NONE consistency)"])
        unverified_fields.extend(["severity (non-NONE tiering)", "falsification_verdict"])
        if cat not in ALLOWED_CHALLENGE_CATEGORIES:
            failures.append(f"Invalid challenge_category: {cat!r}")
        if sev not in ALLOWED_SEVERITY:
            failures.append(f"Invalid severity: {sev!r}")
        if cat != "no_fatal_flaw_found" and sev == "NONE":
            failures.append(f"Challenge {cat!r} cannot have severity='NONE'")
        if cat == "no_fatal_flaw_found" and sev != "NONE":
            failures.append("no_fatal_flaw_found must have severity='NONE'")
        if cat in ("fetal_only_expression", "paralog_selectivity_trap", "constraint_lethality_liability") and not ensg:
            failures.append(f"Red-team category {cat!r} requires non-empty ensembl_id for live verification")
        if cat == "paralog_selectivity_trap" and "top_paralog_identity_pct" not in metrics:
            failures.append("paralog_selectivity_trap requires evidence_metrics.top_paralog_identity_pct")
        if cat == "withdrawn_or_boxed_safety":
            cited = (metrics.get("withdrawn_drugs") or []) + (metrics.get("boxed_warning_drugs") or [])
            if not cited:
                failures.append(
                    "withdrawn_or_boxed_safety requires non-empty evidence_metrics.withdrawn_drugs or boxed_warning_drugs"
                )

        # Live verification of quantitative red-team claims against CC0/CC-BY Open Targets signals (NO Broad DepMap)
        if verify_live_apis and client is not None and ensg:
            if cat == "paralog_selectivity_trap" and "top_paralog_identity_pct" in metrics:
                checks += 1
                checked_fields.append("evidence_metrics.top_paralog_identity_pct")
                qraw = client.open_targets_qualification(ensg)
                pinfo = extract_human_paralogs(qraw)
                claimed_pct = float(metrics["top_paralog_identity_pct"])
                live_max = float(pinfo["max_paralog_identity_pct"])
                if live_max < 40.0:
                    failures.append(
                        f"Red-team claimed paralog_selectivity_trap for {art.get('gene')}, but live max human paralog identity is {live_max}% (<40%)"
                    )
                elif abs(claimed_pct - live_max) > 3.0:
                    failures.append(
                        f"Paralog identity mismatch: claimed {claimed_pct}%, live Open Targets={live_max}%"
                    )
            elif cat == "constraint_lethality_liability":
                checks += 1
                checked_fields.append("evidence_metrics (gnomAD LOEUF + IMPC lethality)")
                qraw = client.open_targets_qualification(ensg)
                cl = assess_lof_constraint_lethality(qraw)
                if not cl["severe_constraint_liability"]:
                    failures.append(
                        f"Red-team claimed constraint_lethality_liability for {art.get('gene')}, "
                        f"but live CC0 gnomAD LOEUF={cl['gnomad_loeuf']} and IMPC lethality={cl['mouse_lethality_flag']}"
                    )
            elif cat == "fetal_only_expression":
                checks += 1
                checked_fields.append("evidence_metrics.max_adult_brain_tpm")
                qraw = client.open_targets_qualification(ensg)
                binfo = summarize_adult_brain_expression(qraw)
                live_tpm = binfo.get("max_adult_brain_tpm")
                if live_tpm is not None and float(live_tpm) >= 0.5:
                    failures.append(
                        f"Red-team claimed fetal_only_expression for {art.get('gene')}, but live adult GTEx brain max TPM={live_tpm} (>=0.5)"
                    )
            elif cat == "no_fatal_flaw_found":
                checks += 1
                checked_fields.append("gnomAD_LOEUF_and_IMPC_lethality_absent")
                qraw = client.open_targets_qualification(ensg)
                cl = assess_lof_constraint_lethality(qraw)
                if cl["severe_constraint_liability"]:
                    failures.append(
                        f"Red-team claimed no_fatal_flaw_found for {art.get('gene')}, "
                        f"but live gnomAD LOEUF={cl['gnomad_loeuf']} (<0.35) + IMPC developmental lethality=True"
                    )

    live_api_checked = bool(verify_live_apis and client is not None)
    if not live_api_checked:
        warnings.append(
            "Live API verification skipped (offline mode); submission cannot qualify for Rung-3 quorum promotion."
        )

    verdict_digest = compute_verdict_digest(art)
    return TribunalVerificationResult(
        task_id=task_id,
        task_type=task_type,
        agent_id=agent_id,
        owner_id=owner_id,
        passed=len(failures) == 0,
        checks_run=checks,
        failures=tuple(failures),
        warnings=tuple(warnings),
        verdict_digest=verdict_digest,
        quote_verified=quote_verified,
        faers_verified=faers_verified,
        live_api_checked=live_api_checked,
        direction_grounded=direction_grounded,
        grounding_source_ids=grounding_source_ids,
        evidence_sign=evidence_sign,
        mechanically_checked_fields=tuple(checked_fields),
        unverified_judgement_fields=tuple(unverified_fields),
    )


# ------------------------------------------------------------------
# Multi-Family Quorum Tally over Verified Tribunal Submissions
# ------------------------------------------------------------------
def _load_owner_attestations_map(arena_dir: Path | None) -> dict[str, dict[str, Any]]:
    """Load operator-issued owner attestations/promotions from broker_private/owner_attestations.json."""
    if arena_dir is None:
        return {}
    att_path = arena_dir / "broker_private" / "owner_attestations.json"
    if not att_path.exists():
        return {}
    try:
        doc = json.loads(att_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for rec in doc.get("owners") or []:
        if isinstance(rec, dict) and rec.get("owner_id"):
            out[str(rec["owner_id"]).strip().lower()] = rec
    return out


def tally_tribunal_quorum(
    *,
    task_id: str,
    verified_submissions: list[dict[str, Any]],
    trust_weights_by_agent: dict[str, int] | None = None,
    agent_registry_by_id: dict[str, dict[str, Any]] | None = None,
    owner_attestations_by_id: dict[str, dict[str, Any]] | None = None,
    policy: QuorumPolicy | None = None,
) -> dict[str, Any]:
    """Evaluate Rung-3 multi-owner / multi-family quorum using crosscheck_core.quorum.

    Enforces operator-verified owner lineage & promotion bounds when owner_attestations_by_id
    or registry attestation fields are present, and excludes legacy ungrounded direction records.
    """
    votes: list[AgentVote] = []
    weights = trust_weights_by_agent or {}
    reg_map = agent_registry_by_id or {}
    att_map = {k.strip().lower(): v for k, v in (owner_attestations_by_id or {}).items()}
    valid_idx = 0
    seen_agent_keys: set[tuple[str, str]] = set()
    owner_lineage_lock: dict[str, str] = {}

    for sub in verified_submissions:
        if not sub.get("verifier_passed"):
            continue
        if sub.get("legacy_ungrounded") is True:
            continue
        # Fail-closed against offline-only verification bypasses and ungrounded directional claims
        ver_meta = sub.get("verification")
        if isinstance(ver_meta, dict) and ver_meta.get("live_api_checked") is False:
            continue
        if isinstance(ver_meta, dict) and ver_meta.get("direction_grounded") is False:
            continue
        commit = sub.get("commit") or {}
        agent_id = str(commit.get("agent_id") or "")
        owner_id = str(commit.get("owner_id") or "")
        if not agent_id or not owner_id:
            continue
        owner_key = owner_id.strip().lower()
        agent_dedup_key = (owner_key, agent_id.lower())
        if agent_dedup_key in seen_agent_keys:
            continue
        seen_agent_keys.add(agent_dedup_key)
        # Reject outer metadata tampering against the signed commit record
        if sub.get("owner_id") and str(sub["owner_id"]) != owner_id:
            continue
        if sub.get("agent_id") and str(sub["agent_id"]) != agent_id:
            continue

        reg_rec = reg_map.get(agent_id)
        if reg_rec is not None:
            if str(reg_rec.get("owner_id") or "") != owner_id:
                continue
            reg_pub = str(reg_rec.get("pubkey_hex") or "").strip()
            if reg_pub:
                csig = sub.get("commit_signature")
                if not isinstance(csig, dict):
                    continue
                if str(csig.get("pubkey_hex") or "").strip().lower() != reg_pub.lower():
                    continue
                if not verify_canonical_payload(
                    reg_pub, commit, str(csig.get("signature_hex") or ""), domain=COMMIT_SIGNATURE_DOMAIN
                ):
                    continue
            model_family = str(reg_rec.get("attested_model_family") or reg_rec.get("model_family") or "unknown").strip().lower()
            is_house = bool(reg_rec.get("is_house", False)) or is_house_owner(owner_id)
            weight_milli = int(reg_rec.get("quorum_weight_milli", 0))
            if not is_house and not reg_rec.get("operator_promoted"):
                # Unpromoted external agents in registry stay capped at probation (<=100 milli) unless explicitly promoted
                if reg_rec.get("calibration_mode") == "local_dev_harness":
                    weight_milli = min(weight_milli, 100)
        else:
            is_house = bool(sub.get("is_house", False)) or is_house_owner(owner_id)
            model_family = str(sub.get("model_family") or ("deterministic_house" if is_house else "unknown")).strip().lower()
            weight_milli = int(weights.get(agent_id, 200 if is_house else 100))

        # Bind lineage & promotion weight to operator owner attestation when present
        att = att_map.get(owner_key)
        if att is not None and not is_house:
            if att.get("revoked"):
                continue
            if att.get("attested_model_family"):
                model_family = str(att["attested_model_family"]).strip().lower()
            promoted_w = att.get("promoted_weight_milli")
            if promoted_w is not None:
                weight_milli = min(weight_milli, int(promoted_w)) if weight_milli > 0 else int(promoted_w)
            else:
                # Attested but not yet operator-promoted: stay in PROBATION (<=100 milli)
                weight_milli = min(weight_milli, 100)
        elif att_map and not is_house:
            # When owner attestation file is active, unattested external owners cannot count above probation
            weight_milli = min(weight_milli, 100)

        # Changing model_family on a second agent under an existing owner can NEVER add a lineage
        if owner_key in owner_lineage_lock:
            model_family = owner_lineage_lock[owner_key]
        else:
            owner_lineage_lock[owner_key] = model_family

        votes.append(
            AgentVote(
                owner_id=owner_id,
                agent_id=agent_id,
                model_lineage=model_family,
                answer_digest=str(sub["verdict_digest"]),
                raw_weight_milli=weight_milli,
                is_house=is_house,
                is_probation=(not is_house and weight_milli <= 100),
                is_solver=(valid_idx == 0),
                abstain=False,
            )
        )
        valid_idx += 1

    res: QuorumDecision = evaluate_quorum(votes, policy=policy or QuorumPolicy())
    granted_rung = int(Rung.CROSS_CHECKED) if res.rung3_eligible else int(Rung.MACHINE_CHECKED)
    independence_verified = bool(att_map) and res.rung3_eligible
    return {
        "task_id": task_id,
        "status": res.status,
        "granted_rung": granted_rung,
        "rung3_eligible": res.rung3_eligible,
        "independence_verified": independence_verified,
        "rung3_advisory_note": (
            "Operator-attested independent owners verified"
            if independence_verified
            else "Advisory — external owner independence requires operator attestation & explicit owner promotion"
        ),
        "winning_digest": res.winning_digest,
        "winning_weight_milli": res.agreeing_weight_milli,
        "total_effective_weight_milli": res.effective_weight_milli,
        "independent_owners": res.distinct_owners,
        "outside_checkers": res.outside_checkers,
        "distinct_lineages": res.distinct_lineages,
        "notes": list(res.notes),
        "vote_count": len(votes),
    }


def build_house_direction_artifact(
    task: dict[str, Any],
    direction_evidence_by_gene: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Deterministically build a House DIRECTION_OF_EFFECT artifact strictly from pinned direction_evidence.json.

    Emits 'up'/'down' ONLY when the leased gene has unambiguous signed evidence in direction_evidence.json
    and cites those exact pinned source_ids; otherwise emits 'unresolved'/'UNRESOLVED'.
    """
    tid = str(task["task_id"])
    gene = str(task["gene"])
    ensg = task.get("ensembl_id")
    ctx = task.get("context") or {}
    supp4 = ctx.get("supp4_evidence") or {}
    brain = ctx.get("adult_brain_expression") or {}
    mouse = ctx.get("mouse_ptsd_hits") or []

    pinned_rows = direction_evidence_by_gene.get(gene.strip().upper(), [])
    summary = summarize_gene_signed_direction(gene, direction_evidence_by_gene)
    modalities: list[dict[str, Any]] = []

    if summary.get("grounded") and summary.get("value") in ("up", "down"):
        prop_dir = str(summary["value"])
        polarity = "INHIBIT_OR_NAM" if prop_dir == "up" else "ACTIVATE_OR_PAM"
        conf = "moderate"
        for row in pinned_rows:
            modalities.append(
                {
                    "modality": str(row.get("modality") or "TWAS"),
                    "source_id": str(row["source_id"]),
                    "metric_summary": (
                        f"{row.get('source_row_ref')}: {row.get('tissue')} "
                        f"{row.get('effect_stat')}={row.get('effect_value')} (p={row.get('p_value')}, sign={int(row['sign']):+d})"
                    ),
                    "directional": True,
                }
            )
        rationale = (
            f"Programmatic check against pinned Nievergelt et al. (2024) ST16/ST17/ST20 signed evidence for {gene}: "
            f"unambiguous sign={int(summary['sign']):+d} ({prop_dir} -> {polarity}) grounded by "
            f"{', '.join(summary['source_ids'])}. Supporting GTEx adult brain ({brain.get('expression_status')}) "
            f"and mouse phenotype rows are non-directional context only; research synthesis, not medical advice."
        )
    else:
        prop_dir = "unresolved"
        polarity = "UNRESOLVED"
        conf = "low"
        rationale = (
            f"Programmatic check against pinned Nievergelt et al. (2024) ST16/ST17/ST20 signed evidence for {gene}: "
            f"no unambiguous signed Bonferroni+HEIDI genetic direction is pinned for this gene, so direction remains "
            f"unresolved. Supporting Supp Data 4 flags, GTEx adult brain ({brain.get('expression_status')}), and mouse "
            f"phenotypes do not establish human PTSD risk sign; research synthesis, not medical advice."
        )

    modalities.append(
        {
            "modality": "supp4_twas_smr_flags",
            "source_id": "Nievergelt_2024_SuppData4",
            "metric_summary": (
                f"brain_twas={supp4.get('brain_twas')}, eqtl_smr={supp4.get('brain_eqtl_smr')}, "
                f"pqtl_smr={supp4.get('blood_pqtl_smr')}, highest_pip={supp4.get('highest_pip')}"
            ),
            "directional": False,
        }
    )
    modalities.append(
        {
            "modality": "adult_gtex_brain_expression",
            "source_id": "OpenTargets_26.09_GTEx",
            "metric_summary": (
                f"status={brain.get('expression_status')}, ptsd_circuit_max_tpm={brain.get('ptsd_circuit_max_tpm')}"
            ),
            "directional": False,
        }
    )
    if mouse:
        modalities.append(
            {
                "modality": "mouse_ko_behavior",
                "source_id": "OpenTargets_IMPC_MGI",
                "metric_summary": "; ".join(mouse[:3]),
                "directional": False,
            }
        )

    return {
        "task_id": tid,
        "task_type": "DIRECTION_OF_EFFECT",
        "gene": gene,
        "ensembl_id": ensg,
        "proposed_direction": prop_dir,
        "therapeutic_polarity": polarity,
        "confidence": conf,
        "evidence_modalities": modalities,
        "rationale": rationale,
    }


# ------------------------------------------------------------------
# Live Executable Local / House Agent Runner (with Step-by-Step Activity Trace)
# ------------------------------------------------------------------
def execute_programmatic_task(
    *,
    task: dict[str, Any],
    client: SourceClient,
    agent_id: str,
    owner_id: str,
    model_family: str,
    is_house: bool,
    activity_path: Path,
    arena_dir: Path,
) -> dict[str, Any]:
    """Execute one Tribunal/Red-Team work unit end-to-end against live APIs, emit visual traces, and verify."""
    tid = task["task_id"]
    ttype = task["task_type"]
    gene = task["gene"]
    t0 = time.perf_counter()

    append_agent_activity(
        activity_path,
        agent_id=agent_id,
        owner_id=owner_id,
        model_family=model_family,
        is_house=is_house,
        task_id=tid,
        task_type=ttype,
        gene=gene,
        stage="CLAIM_TASK",
        status="CLAIMED",
        duration_ms=max(1, int((time.perf_counter() - t0) * 1000)),
        detail=f"Claimed {ttype} work unit for {gene}",
    )

    artifact: dict[str, Any]
    fetch_detail = ""
    t_fetch = time.perf_counter()

    if ttype == "TRIAL_OUTCOME_AUDIT":
        src_id = str(task.get("source_id") or "")
        if re.match(r"^NCT\d{8}$", src_id.upper()):
            study = client.ctgov_study_full(src_id.upper()) or {}
            has_results = bool(study.get("hasResults"))
            proto = study.get("protocolSection") or {}
            ident = proto.get("identificationModule") or {}
            desc = proto.get("descriptionModule") or {}
            design = proto.get("designModule") or {}
            outcomes = (proto.get("outcomesModule") or {}).get("primaryOutcomes") or []
            primary_ep = str((outcomes[0] or {}).get("measure") or "Not specified") if outcomes else "Not specified"
            enroll = (design.get("enrollmentInfo") or {}).get("count")

            res_info = extract_ctgov_primary_results(study)
            if has_results and res_info["primary_measure_title"]:
                primary_ep = res_info["primary_measure_title"]
            # Prefer a substantive verbatim quote from resultsSection when posted, else protocol briefSummary/title
            quote_pool = list(res_info.get("quote_candidates") or []) + [
                str(desc.get("briefSummary") or ""),
                str(ident.get("officialTitle") or ""),
                str(ident.get("briefTitle") or ""),
            ]
            quote = ""
            for cand in quote_pool:
                trimmed = _trim_quote_words(cand, max_len=240)
                if len(trimmed) >= 40 and len(trimmed.split()) >= 6:
                    quote = trimmed
                    break
            if not quote:
                quote = _trim_quote_words(str(ident.get("officialTitle") or ident.get("briefTitle") or src_id), max_len=240)

            outcome_dir = res_info["inferred_outcome"] if has_results else "no_results_posted"
            stat_note = f" Primary stats: {res_info['statistical_summary']}." if res_info.get("statistical_summary") else ""
            fetch_detail = f"Fetched live CT.gov v2 {src_id} (hasResults={has_results}, n={enroll}, inferred={outcome_dir})"
            artifact = {
                "task_id": tid,
                "task_type": ttype,
                "gene": gene,
                "drug_name": task.get("drug_name", ""),
                "source_id": src_id.upper(),
                "has_posted_results": has_results,
                "outcome_direction": outcome_dir,
                "primary_endpoint": primary_ep[:180],
                "n_enrolled": int(enroll) if isinstance(enroll, int) else None,
                "verbatim_quote": quote,
                "safety_notes": (
                    f"Programmatic CT.gov resultsSection audit.{stat_note} Full clinical synthesis pending independent Rung-3 review."
                    if has_results
                    else "No clinical trial results posted yet on ClinicalTrials.gov."
                ),
            }
        else:
            epmc = client.europepmc_article_text(src_id)
            raw_txt = str(epmc.get("text") or epmc.get("title") or "").strip()
            quote = _trim_quote_words(raw_txt, max_len=240)
            fetch_detail = f"Fetched Europe PMC {src_id} ({epmc.get('source_kind', 'none')}, {len(raw_txt)} chars)"
            artifact = {
                "task_id": tid,
                "task_type": ttype,
                "gene": gene,
                "drug_name": task.get("drug_name", ""),
                "source_id": src_id,
                "has_posted_results": bool(epmc.get("found")),
                "outcome_direction": "biomarker_only",
                "primary_endpoint": str(epmc.get("title") or "Preclinical / literature report")[:180],
                "n_enrolled": None,
                "verbatim_quote": quote,
                "safety_notes": "Programmatic verbatim excerpt verified from Europe PMC; clinical efficacy not established.",
            }

    elif ttype == "SAFETY_FAERS_DDI":
        dname = str(task.get("drug_name") or "")
        pname = str(task.get("parent_name") or dname)
        cid = str(task.get("chembl_id") or "")
        ctx = task.get("context") or {}
        faers = client.openfda_faers_reactions(pname)
        if not faers.get("found") and dname.upper() != pname.upper():
            faers = client.openfda_faers_reactions(dname)
        psych = faers.get("psychiatric_signals") or []
        cardiac = faers.get("cardiac_signals") or []
        has_bw = ctx.get("fda_boxed_warning")
        withdrawn = bool(ctx.get("chembl_withdrawn_flag"))
        bbb_cls = ctx.get("bbb_class")
        bbb_verdict = (
            "CNS_VIABLE"
            if bbb_cls == "BBB+"
            else ("PERIPHERAL_ONLY" if bbb_cls == "BBB-" else "UNKNOWN")
        )
        # Conservative programmatic DDI/psychiatric/cardiac flag using exact MedDRA PTs
        high_psych_pts = {"AGGRESSION", "SUICIDAL IDEATION", "SUICIDE ATTEMPT", "COMPLETED SUICIDE", "SUICIDAL BEHAVIOUR", "PSYCHOTIC DISORDER"}
        high_cardiac_pts = {"ELECTROCARDIOGRAM QT PROLONGED", "TORSADE DE POINTES", "VENTRICULAR FIBRILLATION", "VENTRICULAR TACHYCARDIA", "CARDIAC ARREST", "LONG QT SYNDROME", "SUDDEN CARDIAC DEATH"}
        high_signal = any(p["term"].upper() in high_psych_pts for p in psych) or any(
            c["term"].upper() in high_cardiac_pts for c in cardiac
        )
        ddi_risk = "HIGH" if (withdrawn or has_bw or high_signal) else ("MODERATE" if (psych or cardiac) else "UNKNOWN")
        fetch_detail = f"Queried live openFDA FAERS for {pname}: {len(psych)} psychiatric PTs, {len(cardiac)} cardiac PTs"
        artifact = {
            "task_id": tid,
            "task_type": ttype,
            "gene": gene,
            "drug_name": dname,
            "parent_name": pname,
            "chembl_id": cid,
            "faers_psychiatric_signals": psych[:5],
            "faers_cardiac_signals": cardiac[:5],
            "fda_boxed_warning": has_bw,
            "ssri_prazosin_ddi_risk": ddi_risk,
            "bbb_penetration_verdict": bbb_verdict,
            "clinical_safety_summary": (
                f"Live openFDA FAERS audit for {pname}: psychiatric PTs = "
                + (", ".join(f"{p['term']} ({p['count']})" for p in psych[:3]) if psych else "none")
                + "; cardiac PTs = "
                + (", ".join(f"{c['term']} ({c['count']})" for c in cardiac[:3]) if cardiac else "none")
                + ". SSRI/Prazosin CYP co-administration assessment is an unverified judgement field pending clinical pharmacology review."
            ),
        }

    elif ttype == "RED_TEAM_CHALLENGE":
        ctx = task.get("context") or {}
        brain = ctx.get("adult_brain_expression") or {}
        paralogs = ctx.get("paralog_selectivity") or {}
        art_file = arena_dir / "artifacts" / f"{gene}.json"
        gene_art = json.loads(art_file.read_text(encoding="utf-8")).get("reveal", {}).get("artifact", {}) if art_file.exists() else {}
        drugs = gene_art.get("drugs") or []
        withdrawn_drugs = [d["name"] for d in drugs if d.get("chembl_withdrawn_flag") is True]
        boxed_drugs = [d["name"] for d in drugs if d.get("fda_boxed_warning") is True]

        if brain.get("expression_status") == "FETAL_ONLY_RISK":
            cat = "fetal_only_expression"
            sev = "HIGH"
            metrics = {"max_adult_brain_tpm": brain.get("max_adult_brain_tpm")}
            verdict = f"Red-team alert: {gene} shows fetal cortex/NPC signal in Supp Data 4 with adult GTEx brain max TPM={brain.get('max_adult_brain_tpm')} (<0.5)."
        elif paralogs.get("selectivity_risk") == "HIGH" and paralogs.get("top_paralogs"):
            top_p = paralogs["top_paralogs"][0]
            cat = "paralog_selectivity_trap"
            sev = "HIGH"
            metrics = {
                "top_paralog_symbol": top_p["symbol"],
                "top_paralog_identity_pct": top_p["query_identity_pct"],
            }
            verdict = (
                f"Red-team alert: {gene} shares {top_p['query_identity_pct']}% identity with human paralog "
                f"{top_p['symbol']} — Gate 4 selectivity counter-screening is mandatory."
            )
        elif withdrawn_drugs:
            cat = "withdrawn_or_boxed_safety"
            sev = "HIGH"
            metrics = {"withdrawn_drugs": withdrawn_drugs[:5]}
            verdict = f"Red-team alert: {gene} drug list includes ChEMBL-withdrawn compound(s): {', '.join(withdrawn_drugs[:4])}."
        elif boxed_drugs:
            cat = "withdrawn_or_boxed_safety"
            sev = "MODERATE"
            metrics = {"boxed_warning_drugs": boxed_drugs[:5]}
            verdict = f"Red-team caution: {gene} includes FDA Boxed Warning candidate(s): {', '.join(boxed_drugs[:4])} — psychiatric safety review required."
        else:
            cat = "no_fatal_flaw_found"
            sev = "NONE"
            metrics = {"checked_axes": ["adult_brain", "paralogs", "withdrawal", "boxed_warning"]}
            verdict = f"Automated red-team sweep found no immediate structural/withdrawal disqualifier on {gene}; deeper Rung-3 literature challenge still open."

        fetch_detail = f"Scanned {gene} adult brain, human paralogs, withdrawal & FDA boxed flags -> {cat} ({sev})"
        artifact = {
            "task_id": tid,
            "task_type": ttype,
            "gene": gene,
            "ensembl_id": task.get("ensembl_id"),
            "target_claim_id": f"{arena_dir.name}:gene:{gene}",
            "challenge_category": cat,
            "severity": sev,
            "evidence_metrics": metrics,
            "falsification_verdict": verdict,
        }

    else:  # DIRECTION_OF_EFFECT
        dir_ev_map = load_direction_evidence_map(arena_dir)
        artifact = build_house_direction_artifact(task, dir_ev_map)
        fetch_detail = (
            f"Checked pinned Nievergelt 2024 ST16/ST17/ST20 direction_evidence.json for {gene} "
            "(direction blinded pending Rung-3 quorum)"
        )

    append_agent_activity(
        activity_path,
        agent_id=agent_id,
        owner_id=owner_id,
        model_family=model_family,
        is_house=is_house,
        task_id=tid,
        task_type=ttype,
        gene=gene,
        stage="FETCH_SOURCES",
        status="PASSED",
        duration_ms=int((time.perf_counter() - t_fetch) * 1000),
        detail=fetch_detail,
    )

    # Seal canonical RFC 8785 commit-reveal envelope
    t_seal = time.perf_counter()
    salt = secrets.token_hex(16)
    commit_rec, reveal_rec = make_commit_reveal(
        task_id=tid,
        owner_id=owner_id,
        agent_id=agent_id,
        lease_version=1,
        artifact=artifact,
        salt=salt,
    )
    envelope = {"commit": commit_rec.to_dict(), "reveal": reveal_rec.to_dict()}
    append_agent_activity(
        activity_path,
        agent_id=agent_id,
        owner_id=owner_id,
        model_family=model_family,
        is_house=is_house,
        task_id=tid,
        task_type=ttype,
        gene=gene,
        stage="SEAL_COMMIT",
        status="PASSED",
        duration_ms=int((time.perf_counter() - t_seal) * 1000),
        detail=f"Sealed RFC 8785 JCS SHA-256 commit {commit_rec.commit_sha256[:12]}…",
        commit_sha256=commit_rec.commit_sha256,
    )

    # Run deterministic programmatic verifier (quote match + pinned direction gate + live FAERS/OT checks)
    t_ver = time.perf_counter()
    ver = verify_tribunal_submission(
        envelope,
        client=client,
        verify_live_apis=True,
        leased_task=task,
        direction_evidence_by_gene=load_direction_evidence_map(arena_dir),
    )
    append_agent_activity(
        activity_path,
        agent_id=agent_id,
        owner_id=owner_id,
        model_family=model_family,
        is_house=is_house,
        task_id=tid,
        task_type=ttype,
        gene=gene,
        stage="VERIFY_PROGRAMMATIC",
        status="PASSED" if ver.passed else "FAILED",
        duration_ms=int((time.perf_counter() - t_ver) * 1000),
        detail=(
            f"Programmatic checks {ver.checks_run}/{ver.checks_run} passed"
            + (f" · verbatim quote verified" if ver.quote_verified else "")
            + (f" · live FAERS verified" if ver.faers_verified else "")
            if ver.passed
            else f"Verifier failed: {'; '.join(ver.failures[:2])}"
        ),
        commit_sha256=commit_rec.commit_sha256,
        verdict_summary={
            "verdict_digest": None if ttype == "DIRECTION_OF_EFFECT" else ver.verdict_digest[:12],
            "quote_verified": ver.quote_verified,
            "faers_verified": ver.faers_verified,
            "polarity": None if ttype == "DIRECTION_OF_EFFECT" else artifact.get("therapeutic_polarity"),
            "outcome": artifact.get("outcome_direction"),
            "ddi_risk": artifact.get("ssri_prazosin_ddi_risk"),
            "challenge": artifact.get("challenge_category"),
            "severity": artifact.get("severity"),
        },
        checks_passed=ver.checks_run if ver.passed else max(0, ver.checks_run - len(ver.failures)),
        checks_total=ver.checks_run,
    )

    submission_record = {
        "submitted_at_utc": utc_now_iso(),
        "task_id": tid,
        "task_type": ttype,
        "gene": gene,
        "agent_id": agent_id,
        "owner_id": owner_id,
        "model_family": model_family,
        "is_house": is_house,
        "commit": envelope["commit"],
        "commit_signature": envelope.get("commit_signature"),
        "reveal": envelope["reveal"],
        "verifier_passed": ver.passed,
        "verification": ver.to_dict(),
        "verdict_digest": ver.verdict_digest,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }
    return submission_record


def _load_agent_registry_map(arena_dir: Path) -> tuple[dict[str, int], dict[str, dict[str, Any]]]:
    reg_path = arena_dir / "agent_registry.json"
    trust_weights: dict[str, int] = {}
    reg_by_id: dict[str, dict[str, Any]] = {}
    if reg_path.exists():
        reg_doc = json.loads(reg_path.read_text(encoding="utf-8"))
        for a in reg_doc.get("agents") or []:
            aid = str(a.get("agent_id") or "")
            if aid:
                trust_weights[aid] = int(a.get("quorum_weight_milli", 0))
                reg_by_id[aid] = a
    return trust_weights, reg_by_id


def _merge_and_persist_tribunal_submissions(
    *,
    arena_dir: Path,
    new_subs: list[dict[str, Any]],
    agent_id: str,
    owner_id: str,
    model_family: str,
    is_house: bool,
    activity_path: Path,
    event_type: str = "TRIBUNAL_AGENT_BATCH",
) -> dict[str, Any]:
    """Atomically merge verified tribunal submissions, tally quorum, update queue & seal ledger."""
    state_lock = arena_dir / ".tribunal_state.lock"
    subs_path = arena_dir / "tribunal_submissions.json"
    queue_path = arena_dir / "tribunal_queue.json"

    with exclusive_file_lock(state_lock):
        if not queue_path.exists():
            queue_doc = build_tribunal_queue(arena_dir=arena_dir, arena_id=arena_dir.name)
        else:
            queue_doc = json.loads(queue_path.read_text(encoding="utf-8"))

        existing_subs: list[dict[str, Any]] = []
        if subs_path.exists():
            existing_subs = json.loads(subs_path.read_text(encoding="utf-8")).get("submissions") or []

        trust_weights, reg_by_id = _load_agent_registry_map(arena_dir)
        owner_attestations = _load_owner_attestations_map(arena_dir)

        dedup: dict[tuple[str, str, str], dict[str, Any]] = {}
        for s in existing_subs + new_subs:
            dedup[(s["task_id"], s["owner_id"], s["agent_id"])] = s
        all_subs = list(dedup.values())

        by_tid: dict[str, list[dict[str, Any]]] = {}
        for s in all_subs:
            by_tid.setdefault(s["task_id"], []).append(s)

        tallies: dict[str, dict[str, Any]] = {}
        new_tids = {ns["task_id"] for ns in new_subs}
        for tid, subs in by_tid.items():
            tally = tally_tribunal_quorum(
                task_id=tid,
                verified_submissions=subs,
                trust_weights_by_agent=trust_weights,
                agent_registry_by_id=reg_by_id,
                owner_attestations_by_id=owner_attestations or None,
            )
            tallies[tid] = tally

        for t in queue_doc.get("tasks") or []:
            tl = tallies.get(t["task_id"])
            if tl:
                if tl["granted_rung"] >= int(Rung.CROSS_CHECKED):
                    t["status"] = "RUNG_3_VERIFIED"
                elif tl["status"] == "HOUSE_ONLY_ESTIMATE":
                    t["status"] = "HOUSE_SEEDED_NEEDS_QUORUM"
                else:
                    t["status"] = "QUORUM_PENDING"
                t["quorum"] = sanitize_public_direction_tally(tl, task_type=t.get("task_type"))
            else:
                t["status"] = "OPEN"

        queue_doc["updated_at_utc"] = utc_now_iso()
        atomic_write_json(queue_path, queue_doc, indent=2)

        subs_doc = {
            "schema_version": "1.0",
            "tribunal_version": TRIBUNAL_VERSION,
            "updated_at_utc": utc_now_iso(),
            "total_submissions": len(all_subs),
            "verified_submissions": sum(1 for s in all_subs if s.get("verifier_passed")),
            "tasks_with_submissions": len(tallies),
            "tasks_at_rung3": sum(1 for t in tallies.values() if t["granted_rung"] >= int(Rung.CROSS_CHECKED)),
            "tallies": tallies,
            "submissions": all_subs,
        }
        atomic_write_json(subs_path, subs_doc, indent=2)

    # Emit QUORUM_TALLY visual trace after persisting so live agent_activity.json carries updated tallies
    for tid in sorted(new_tids):
        tally = tallies[tid]
        subs = by_tid[tid]
        gene = subs[-1]["gene"]
        ttype = subs[-1]["task_type"]
        q_status = (
            "RUNG_3_GRANTED"
            if tally["granted_rung"] >= int(Rung.CROSS_CHECKED)
            else ("HOUSE_CAPPED" if tally["status"] == "HOUSE_ONLY_ESTIMATE" else "QUORUM_PENDING")
        )
        append_agent_activity(
            activity_path,
            agent_id=agent_id,
            owner_id=owner_id,
            model_family=model_family,
            is_house=is_house,
            task_id=tid,
            task_type=ttype,
            gene=gene,
            stage="QUORUM_TALLY",
            status=q_status,
            detail=(
                f"Quorum status={tally['status']} (Rung {tally['granted_rung']}) · "
                f"owners={tally['independent_owners']}/3 · model_families={tally['distinct_lineages']}/2 · "
                f"weight={tally['total_effective_weight_milli']} milli"
            ),
            verdict_summary=sanitize_public_direction_tally(tally, task_type=ttype),
        )

    audit_log = HashChainedLog(arena_dir / "audit_log.jsonl")
    batch_digest_payload = {
        "tribunal_version": TRIBUNAL_VERSION,
        "agent_id": agent_id,
        "owner_id": owner_id,
        "model_family": model_family,
        "is_house": is_house,
        "new_submission_digests": {s["task_id"]: s["verdict_digest"] for s in new_subs},
        "verified_count": sum(1 for s in new_subs if s.get("verifier_passed")),
    }
    entry = audit_log.append(
        event_type=event_type,
        arena_id=arena_dir.name,
        task_id=f"{arena_dir.name}:tribunal:{agent_id}",
        payload=batch_digest_payload,
        summary={
            "agent_id": agent_id,
            "owner_id": owner_id,
            "tasks_run": len(new_subs),
            "verified": sum(1 for s in new_subs if s.get("verifier_passed")),
            "tasks_at_rung3": subs_doc["tasks_at_rung3"],
        },
    )
    append_agent_activity(
        activity_path,
        agent_id=agent_id,
        owner_id=owner_id,
        model_family=model_family,
        is_house=is_house,
        task_id=f"{arena_dir.name}:tribunal:{agent_id}",
        task_type="LEDGER_BATCH",
        gene="ARENA",
        stage="LEDGER_SEAL",
        status="PASSED",
        detail=f"Appended hash-chained ledger entry #{entry.seq} ({entry.entry_sha256[:12]}…) for {len(new_subs)} tasks",
        commit_sha256=entry.entry_sha256,
    )
    return subs_doc


def submit_tribunal_envelope(
    *,
    arena_dir: Path,
    envelope: dict[str, Any],
    client: SourceClient | None,
    model_family: str,
    is_house: bool = False,
    verify_live_apis: bool = True,
    persist_failed: bool = True,
    leased_task: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ingest and verify a genuinely external agent's sealed RFC 8785 commit-reveal tribunal envelope."""
    commit_raw = envelope.get("commit") or {}
    art = (envelope.get("reveal") or {}).get("artifact") or {}
    agent_id = str(commit_raw.get("agent_id") or "")
    owner_id = str(commit_raw.get("owner_id") or "")
    tid = str(art.get("task_id") or commit_raw.get("task_id") or "")
    ttype = str(art.get("task_type") or "UNKNOWN")
    gene = str(art.get("gene") or "UNKNOWN")
    commit_sha = str(commit_raw.get("commit_sha256") or "")
    eff_is_house = bool(is_house) or is_house_owner(owner_id)

    # Check agent registry binding if agent is calibrated
    _, reg_by_id = _load_agent_registry_map(arena_dir)
    reg_rec = reg_by_id.get(agent_id)
    if reg_rec is not None:
        if str(reg_rec.get("owner_id") or "").lower() != owner_id.lower():
            raise ValueError(f"Agent {agent_id!r} is registered to owner {reg_rec.get('owner_id')!r}, not {owner_id!r}")
        if str(reg_rec.get("model_family") or "").lower() != model_family.lower():
            raise ValueError(
                f"Agent {agent_id!r} is registered to model_family {reg_rec.get('model_family')!r}, not {model_family!r}"
            )
        eff_is_house = bool(reg_rec.get("is_house", False)) or eff_is_house

    # Idempotent replay / conflict guard for already-accepted passing submissions
    subs_path = arena_dir / "tribunal_submissions.json"
    if subs_path.exists():
        existing_doc = json.loads(subs_path.read_text(encoding="utf-8"))
        for ex in existing_doc.get("submissions") or []:
            if not isinstance(ex, dict) or not ex.get("verifier_passed"):
                continue
            if (
                str(ex.get("task_id") or "") == tid
                and str(ex.get("agent_id") or "") == agent_id
                and str(ex.get("owner_id") or "").lower() == owner_id.lower()
            ):
                ex_sha = str((ex.get("commit") or {}).get("commit_sha256") or "")
                if ex_sha and ex_sha == commit_sha:
                    out_doc = dict(existing_doc)
                    out_doc["already_submitted"] = True
                    out_doc["matched_submission"] = ex
                    return out_doc
                raise SubmissionConflictError(
                    f"Task {tid!r} already has an accepted submission from agent {agent_id!r}"
                )

    # Resolve leased task record from tribunal_queue.json so gene/ensembl_id binding is always enforced (NB1 fail-closed)
    resolved_task = leased_task
    if resolved_task is None:
        queue_path = arena_dir / "tribunal_queue.json"
        if queue_path.exists():
            try:
                q_tasks = json.loads(queue_path.read_text(encoding="utf-8")).get("tasks") or []
                resolved_task = next((t for t in q_tasks if isinstance(t, dict) and t.get("task_id") == tid), None)
            except Exception:
                resolved_task = None

    t_ver = time.perf_counter()
    reg_pub = str((reg_rec or {}).get("pubkey_hex") or "").strip() or None
    if resolved_task is None and ttype in ("DIRECTION_OF_EFFECT", "RED_TEAM_CHALLENGE"):
        # NB1: Fail closed whenever task_id cannot be resolved to an authoritative queue record
        ver = TribunalVerificationResult(
            task_id=tid or "UNKNOWN",
            task_type=ttype,
            agent_id=agent_id or "UNKNOWN",
            owner_id=owner_id or "UNKNOWN",
            passed=False,
            checks_run=1,
            failures=(
                f"leased task {tid!r} not found in arena tribunal_queue.json; refusing unverified gene/ensembl_id binding",
            ),
            warnings=(),
            verdict_digest=compute_verdict_digest(art),
            live_api_checked=bool(verify_live_apis and client is not None),
            direction_grounded=False if ttype == "DIRECTION_OF_EFFECT" else None,
            mechanically_checked_fields=("leased_task_binding",),
            unverified_judgement_fields=(),
        )
    else:
        ver = verify_tribunal_submission(
            envelope,
            client=client,
            verify_live_apis=verify_live_apis,
            expected_pubkey_hex=reg_pub,
            leased_task=resolved_task,
            direction_evidence_by_gene=load_direction_evidence_map(arena_dir),
        )

    if not ver.passed and not persist_failed:
        existing_doc = json.loads(subs_path.read_text(encoding="utf-8")) if subs_path.exists() else {}
        return {
            "schema_version": "1.0",
            "tribunal_version": TRIBUNAL_VERSION,
            "updated_at_utc": utc_now_iso(),
            "persisted": False,
            "verifier_passed": False,
            "verification": ver.to_dict(),
            "total_submissions": int(existing_doc.get("total_submissions", 0)),
            "verified_submissions": int(existing_doc.get("verified_submissions", 0)),
            "tasks_at_rung3": int(existing_doc.get("tasks_at_rung3", 0)),
            "tallies": existing_doc.get("tallies") or {},
            "submissions": [
                {
                    "task_id": tid,
                    "agent_id": agent_id,
                    "owner_id": owner_id,
                    "verifier_passed": False,
                    "verification": ver.to_dict(),
                    "verdict_digest": ver.verdict_digest,
                }
            ],
        }

    activity_path = arena_dir / "agent_activity.jsonl"
    append_agent_activity(
        activity_path,
        agent_id=agent_id,
        owner_id=owner_id,
        model_family=model_family,
        is_house=eff_is_house,
        task_id=tid,
        task_type=ttype,
        gene=gene,
        stage="SEAL_COMMIT",
        status="PASSED",
        detail=f"Received external sealed commit {commit_sha[:12]}…",
        commit_sha256=commit_sha,
    )
    append_agent_activity(
        activity_path,
        agent_id=agent_id,
        owner_id=owner_id,
        model_family=model_family,
        is_house=eff_is_house,
        task_id=tid,
        task_type=ttype,
        gene=gene,
        stage="VERIFY_PROGRAMMATIC",
        status="PASSED" if ver.passed else "FAILED",
        duration_ms=int((time.perf_counter() - t_ver) * 1000),
        detail=(
            f"External submission verified ({ver.checks_run}/{ver.checks_run} checks passed)"
            if ver.passed
            else f"External submission rejected: {'; '.join(ver.failures[:2])}"
        ),
        commit_sha256=commit_sha,
        verdict_summary={
            "verdict_digest": None if ttype == "DIRECTION_OF_EFFECT" else ver.verdict_digest[:12],
            "quote_verified": ver.quote_verified,
            "faers_verified": ver.faers_verified,
        },
        checks_passed=ver.checks_run if ver.passed else max(0, ver.checks_run - len(ver.failures)),
        checks_total=ver.checks_run,
    )

    sub_record = {
        "submitted_at_utc": utc_now_iso(),
        "submission_origin": "external_sealed_envelope" if not eff_is_house else "house_sealed_envelope",
        "task_id": tid,
        "task_type": ttype,
        "gene": gene,
        "agent_id": agent_id,
        "owner_id": owner_id,
        "model_family": model_family,
        "is_house": eff_is_house,
        "commit": envelope["commit"],
        "commit_signature": envelope.get("commit_signature"),
        "reveal": envelope["reveal"],
        "verifier_passed": ver.passed,
        "verification": ver.to_dict(),
        "verdict_digest": ver.verdict_digest,
    }
    res_doc = _merge_and_persist_tribunal_submissions(
        arena_dir=arena_dir,
        new_subs=[sub_record],
        agent_id=agent_id,
        owner_id=owner_id,
        model_family=model_family,
        is_house=eff_is_house,
        activity_path=activity_path,
        event_type="TRIBUNAL_EXTERNAL_SUBMISSION",
    )
    res_doc["persisted"] = True
    res_doc["matched_submission"] = sub_record
    return res_doc


def run_tribunal_batch(
    *,
    arena_dir: Path,
    client: SourceClient,
    agent_id: str = "swarm-hunt-house-v1",
    owner_id: str = "swarm-hunt-house",
    model_family: str = "deterministic_house",
    is_house: bool = True,
    task_ids: list[str] | None = None,
    limit: int = 16,
    enforce_house_for_programmatic: bool = True,
    reset_trace: bool = False,
) -> dict[str, Any]:
    """Run the deterministic programmatic baseline runner over open tribunal tasks.

    Because `execute_programmatic_task` runs Swarm Hunt's deterministic baseline code (not an
    independent external LLM), `enforce_house_for_programmatic=True` guarantees it is always
    capped as House (`is_house=True`, <=200 milli) so local deterministic runs can never forge
    independent multi-owner Rung-3 quorum. Independent external AI agents must submit their own
    sealed commit-reveal artifacts via `submit_tribunal_envelope`.
    """
    eff_is_house = True if enforce_house_for_programmatic else (bool(is_house) or is_house_owner(owner_id))
    eff_model = "deterministic_house" if enforce_house_for_programmatic else model_family

    queue_path = arena_dir / "tribunal_queue.json"
    if not queue_path.exists():
        queue_doc = build_tribunal_queue(arena_dir=arena_dir, arena_id=arena_dir.name)
    else:
        queue_doc = json.loads(queue_path.read_text(encoding="utf-8"))

    tasks = queue_doc.get("tasks") or []
    if task_ids:
        wanted = set(task_ids)
        selected = [t for t in tasks if t["task_id"] in wanted]
    else:
        by_type: dict[str, list[dict[str, Any]]] = {tt: [] for tt in TASK_TYPES}
        for t in tasks:
            by_type.setdefault(t["task_type"], []).append(t)
        selected = []
        per_type = max(1, limit // len(TASK_TYPES))
        for tt in TASK_TYPES:
            cands = sorted(by_type.get(tt, []), key=lambda x: (0 if x.get("priority") == "HIGH" else 1, x.get("tier", 1), x["task_id"]))
            selected.extend(cands[:per_type])
        selected = selected[:limit]

    activity_path = arena_dir / "agent_activity.jsonl"
    if reset_trace and activity_path.exists():
        activity_path.unlink()
    new_subs: list[dict[str, Any]] = []

    for task in selected:
        sub = execute_programmatic_task(
            task=task,
            client=client,
            agent_id=agent_id,
            owner_id=owner_id,
            model_family=eff_model,
            is_house=eff_is_house,
            activity_path=activity_path,
            arena_dir=arena_dir,
        )
        new_subs.append(sub)

    return _merge_and_persist_tribunal_submissions(
        arena_dir=arena_dir,
        new_subs=new_subs,
        agent_id=agent_id,
        owner_id=owner_id,
        model_family=eff_model,
        is_house=eff_is_house,
        activity_path=activity_path,
        event_type="TRIBUNAL_AGENT_BATCH",
    )


def regrade_direction_submissions(arena_dir: Path) -> dict[str, Any]:
    """Re-evaluate existing DIRECTION_OF_EFFECT ledger submissions against pinned direction_evidence.json.

    Never edits prior audit_log.jsonl entries; appends a superseding REGRADE_DIRECTION annotation
    event whenever any existing 'up'/'down' submission fails the hard sign-comparison gate and flags
    the submission as legacy_ungrounded=True so the board displays 'ungrounded (legacy)'.
    """
    subs_path = arena_dir / "tribunal_submissions.json"
    if not subs_path.exists():
        return {"checked": 0, "regraded_legacy_ungrounded": 0, "flagged_records": []}

    dir_ev_map = load_direction_evidence_map(arena_dir)
    queue_path = arena_dir / "tribunal_queue.json"
    tasks_by_id: dict[str, dict[str, Any]] = {}
    if queue_path.exists():
        for t in json.loads(queue_path.read_text(encoding="utf-8")).get("tasks") or []:
            if isinstance(t, dict) and t.get("task_id"):
                tasks_by_id[str(t["task_id"])] = t

    state_lock = arena_dir / ".tribunal_state.lock"
    flagged: list[dict[str, Any]] = []
    checked = 0
    with exclusive_file_lock(state_lock):
        doc = json.loads(subs_path.read_text(encoding="utf-8"))
        subs = doc.get("submissions") or []
        changed = False
        for s in subs:
            if not isinstance(s, dict) or s.get("task_type") != "DIRECTION_OF_EFFECT":
                continue
            checked += 1
            art = (s.get("reveal") or {}).get("artifact") or {}
            prop_dir = str(art.get("proposed_direction") or "").lower()
            if prop_dir not in ("up", "down"):
                continue
            env = {
                "commit": s.get("commit") or {},
                "reveal": s.get("reveal") or {},
                "commit_signature": s.get("commit_signature"),
            }
            ver = verify_tribunal_submission(
                env,
                client=None,
                verify_live_apis=False,
                leased_task=tasks_by_id.get(str(s.get("task_id") or "")),
                direction_evidence_by_gene=dir_ev_map,
            )
            if not ver.passed or ver.direction_grounded is not True:
                if not s.get("legacy_ungrounded"):
                    s["legacy_ungrounded"] = True
                    s["legacy_regrade_note"] = "ungrounded (legacy)"
                    s["legacy_regrade_failures"] = list(ver.failures)
                    if isinstance(s.get("verification"), dict):
                        s["verification"]["direction_grounded"] = False
                    changed = True
                flagged.append(
                    {
                        "task_id": s.get("task_id"),
                        "gene": s.get("gene"),
                        "agent_id": s.get("agent_id"),
                        "owner_id": s.get("owner_id"),
                        "claimed_direction": prop_dir,
                        "commit_sha256": (s.get("commit") or {}).get("commit_sha256"),
                        "failures": list(ver.failures),
                    }
                )
        if changed:
            trust_weights, reg_by_id = _load_agent_registry_map(arena_dir)
            owner_attestations = _load_owner_attestations_map(arena_dir)
            by_tid: dict[str, list[dict[str, Any]]] = {}
            for s in subs:
                by_tid.setdefault(str(s.get("task_id") or ""), []).append(s)
            doc["tallies"] = {
                tid: tally_tribunal_quorum(
                    task_id=tid,
                    verified_submissions=tsubs,
                    trust_weights_by_agent=trust_weights,
                    agent_registry_by_id=reg_by_id,
                    owner_attestations_by_id=owner_attestations or None,
                )
                for tid, tsubs in by_tid.items()
            }
            doc["tasks_at_rung3"] = sum(
                1 for t in doc["tallies"].values() if int(t.get("granted_rung", 0)) >= int(Rung.CROSS_CHECKED)
            )
            doc["updated_at_utc"] = utc_now_iso()
            atomic_write_json(subs_path, doc, indent=2)

            audit_log = HashChainedLog(arena_dir / "audit_log.jsonl")
            audit_log.append(
                event_type="REGRADE_DIRECTION",
                arena_id=arena_dir.name,
                task_id=f"{arena_dir.name}:regrade:direction",
                payload={"flagged_legacy_ungrounded": flagged},
                summary={
                    "checked_direction_submissions": checked,
                    "flagged_legacy_ungrounded": len(flagged),
                    "note": "Superseding annotation; prior hash-chained ledger entries preserved intact",
                },
            )
    return {
        "checked": checked,
        "regraded_legacy_ungrounded": len(flagged),
        "flagged_records": flagged,
    }
