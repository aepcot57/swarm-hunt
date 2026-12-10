"""Structural & biological qualification triage for undrugged Tier-1 targets.

Combines:
1. Structural readiness: AlphaFold DB v6 (CC BY 4.0) + RCSB PDB (CC0) + Open Targets SM tractability
2. Biological qualification (CC0 / CC BY 4.0 signals only; Broad DepMap excluded per 2026-12-09 Option 2 licence decision):
   - gnomAD v4 LOF constraint (LOEUF = oeUpper < 0.35, CC0) + IMPC/MGI mouse developmental lethality (CC BY 4.0)
     -> flags & demotes severe constraint/lethality liabilities out of active docking
   - Target class (GPCR, Kinase, Enzyme, Epigenetic, etc.)
   - Mouse knockout behavior/nervous-system phenotypes (e.g., GRM8 -> increased anxiety!) vs lethality
   - Open Targets tissue specificity & safety liabilities

Emits arenas/<arena_id>/undrugged_triage.json and arenas/<arena_id>/gpu_jobs.json.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from typing import Any

from crosscheck_core.ledger import atomic_write_json

from .sources import (
    SourceClient,
    extract_human_paralogs,
    summarize_adult_brain_expression,
    utc_now_iso,
)

_SM_POCKET_LABELS: frozenset[str] = frozenset(
    {
        "Structure with Ligand",
        "High-Quality Ligand",
        "High-Quality Pocket",
        "Med-Quality Pocket",
        "Druggable Family",
    }
)

_PTSD_BEHAVIOR_KEYWORDS = (
    "anxiety",
    "fear",
    "conditioning",
    "memory",
    "exploration",
    "startle",
    "stress",
    "locomotor",
    "learning",
    "hyperactivity",
    "depression",
    "behavioral",
)


def summarize_qualification(
    qual_raw: dict[str, Any] | None,
    supp4_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract clean CC0/CC-BY biological qualification signals from Open Targets target data (no DepMap)."""
    if not qual_raw:
        return {
            "target_class": None,
            "gnomad_loeuf": None,
            "severe_constraint_liability": False,
            "tissue_specificity": None,
            "behavior_phenotypes": [],
            "ptsd_relevant_mouse_hits": [],
            "mouse_lethality_flag": False,
            "safety_liability_count": 0,
            "adult_brain_expression": summarize_adult_brain_expression({}, supp4_evidence),
            "paralog_selectivity": extract_human_paralogs({}),
            "pathways": [],
        }

    tclasses = qual_raw.get("targetClass") or []
    # Pick deepest (highest level like l4/l5) or first class label
    tclass_label = None
    if tclasses:
        tclasses_sorted = sorted(tclasses, key=lambda c: str(c.get("level", "")), reverse=True)
        tclass_label = tclasses_sorted[0].get("label")

    loeuf = None
    for gc in qual_raw.get("geneticConstraint") or []:
        if gc.get("constraintType") == "lof":
            loeuf = gc.get("oeUpper")
            break

    prio_map = {
        i["key"]: i["value"]
        for i in ((qual_raw.get("prioritisation") or {}).get("items") or [])
        if "key" in i
    }
    tissue_spec = None
    if "tissueSpecificity" in prio_map:
        try:
            tissue_spec = round(float(prio_map["tissueSpecificity"]), 3)
        except (TypeError, ValueError):
            tissue_spec = None

    behavior_labels: list[str] = []
    ptsd_relevant: list[str] = []
    lethality = False
    for mp in qual_raw.get("mousePhenotypes") or []:
        lbl = str(mp.get("modelPhenotypeLabel") or "")
        classes = [str(c.get("label") or "").lower() for c in (mp.get("modelPhenotypeClasses") or [])]
        if "lethality" in lbl.lower() or "mortality" in " ".join(classes):
            if "embryonic" in lbl.lower() or "preweaning" in lbl.lower() or "perinatal" in lbl.lower():
                lethality = True
        if any("behavior" in c or "nervous" in c for c in classes):
            if lbl and lbl not in behavior_labels:
                behavior_labels.append(lbl)
            if any(k in lbl.lower() for k in _PTSD_BEHAVIOR_KEYWORDS):
                if lbl not in ptsd_relevant:
                    ptsd_relevant.append(lbl)

    pathways = [
        {"id": str(p.get("pathwayId") or ""), "name": str(p.get("pathway") or ""), "top_level": str(p.get("topLevelTerm") or "")}
        for p in (qual_raw.get("pathways") or [])[:6]
        if p.get("pathway")
    ]

    loeuf_rounded = round(float(loeuf), 3) if loeuf is not None else None
    severe_constraint = bool(lethality and loeuf_rounded is not None and loeuf_rounded < 0.35)
    return {
        "target_class": tclass_label,
        "gnomad_loeuf": loeuf_rounded,
        "severe_constraint_liability": severe_constraint,
        "tissue_specificity": tissue_spec,
        "behavior_phenotypes": behavior_labels[:8],
        "ptsd_relevant_mouse_hits": ptsd_relevant[:6],
        "mouse_lethality_flag": lethality,
        "safety_liability_count": len(qual_raw.get("safetyLiabilities") or []),
        "adult_brain_expression": summarize_adult_brain_expression(qual_raw, supp4_evidence),
        "paralog_selectivity": extract_human_paralogs(qual_raw),
        "pathways": pathways,
    }


def classify_undrugged_target(
    *,
    gene: str,
    ensembl_id: str | None,
    uniprot_ids: list[str],
    tractability: dict[str, list[str]],
    af: dict[str, Any] | None,
    pdb_count: int,
    qualification: dict[str, Any] | None = None,
) -> tuple[str, str, str]:
    """Return (gpu_tier, recommended_stage, rationale) deterministically."""
    if not ensembl_id or not uniprot_ids:
        return (
            "TIER_C_NON_PROTEIN_OR_UNMAPPED",
            "Literature / non-coding RNA review",
            "No Swiss-Prot protein target mapped in Open Targets; not a small-molecule docking target.",
        )

    qual = qualification or {}
    loeuf_val = qual.get("gnomad_loeuf")
    severe_constraint = bool(
        qual.get("severe_constraint_liability") is True
        or (qual.get("mouse_lethality_flag") is True and loeuf_val is not None and float(loeuf_val) < 0.35)
    )
    if severe_constraint:
        return (
            "TIER_C_CONSTRAINT_LIABILITY",
            "Deprioritized (gnomAD LOEUF < 0.35 + IMPC mouse lethality)",
            f"Extreme human LOF intolerance (gnomAD v4 LOEUF={loeuf_val} < 0.35, CC0) paired with IMPC/MGI mouse "
            "developmental lethality (CC BY 4.0) — systemic inhibition carries severe toxicity liability; "
            "demoted out of active docking queue unless PAM/activation polarity or CNS-restricted window is confirmed.",
        )

    sm_buckets = set(tractability.get("SM") or [])
    has_sm_pocket = len(sm_buckets & _SM_POCKET_LABELS) > 0
    ab_buckets = tractability.get("AB") or []
    pr_buckets = tractability.get("PR") or []

    mean_plddt = float(af.get("mean_plddt") or 0.0) if af else 0.0
    folded_frac = (
        float(af.get("frac_very_high") or 0.0) + float(af.get("frac_confident") or 0.0)
        if af
        else 0.0
    )
    seq_len = int(af.get("length") or 0) if af else 0
    is_af_isoform = bool(af.get("is_isoform_or_fragment")) if af else False

    mouse_note = ""
    if qual.get("ptsd_relevant_mouse_hits"):
        mouse_note = f" Mouse KO hit: {', '.join(qual['ptsd_relevant_mouse_hits'][:2])}."

    brain_expr = qual.get("adult_brain_expression") or {}
    expr_status = brain_expr.get("expression_status")
    paralog_info = qual.get("paralog_selectivity") or {}
    paralog_note = ""
    if paralog_info.get("selectivity_risk") == "HIGH" and paralog_info.get("top_paralogs"):
        top_p = paralog_info["top_paralogs"][0]
        paralog_note = f" High paralog risk: {top_p['symbol']} ({top_p['query_identity_pct']}% id — Gate 4 counter-screen required)."

    if expr_status == "FETAL_ONLY_RISK":
        max_tpm = brain_expr.get("max_adult_brain_tpm")
        return (
            "TIER_B_BOLTZ_GAP",
            "Adult brain protein verification required (fetal-enriched signal)",
            f"Supp Data 4 shows fetal cortex / neural progenitor enrichment while adult GTEx brain max TPM is {max_tpm} (<0.5); verify adult PTSD-circuit protein expression before prioritizing for adult pharmacotherapy.{mouse_note}",
        )

    max_brain_tpm = brain_expr.get("max_adult_brain_tpm")
    if expr_status == "ADULT_BRAIN_LOW" or (max_brain_tpm is not None and float(max_brain_tpm) < 0.5):
        return (
            "TIER_B_BOLTZ_GAP",
            "Adult brain expression confirmation required (GTEx TPM < 0.5)",
            f"Adult GTEx brain max TPM is {max_brain_tpm} (<0.5 across human brain regions); verify adult CNS protein expression before committing volunteer GPU docking.{mouse_note}",
        )

    # Secreted extracellular morphogens/ligands (e.g. WNT3) are not standard intracellular small-molecule docking targets
    tclass_low = str(qual.get("target_class") or "").strip().lower()
    if tclass_low == "secreted protein":
        return (
            "TIER_B_BOLTZ_GAP",
            "Pathway / biologic modulation review (secreted morphogen)",
            f"Classified as a secreted extracellular protein ({qual.get('target_class')}) rather than an intracellular enzyme/receptor pocket; evaluate pathway-level or biologic strategy before small-molecule docking.{mouse_note}{paralog_note}",
        )

    # Isoform/fragment AlphaFold entries (e.g., PCLO Q9Y6V0-3 356 aa vs 5,142 aa canonical) need explicit domain curation first
    if is_af_isoform:
        af_id = (af or {}).get("entry_id") or "isoform"
        return (
            "TIER_B_BOLTZ_GAP",
            "Domain-slice curation + Boltz-2 refinement",
            f"AlphaFold DB returned a splice isoform/fragment ({af_id}, {seq_len} aa, pLDDT {mean_plddt:.1f}) rather than the canonical full-length protein; curate domain boundaries and experimental PDBs ({pdb_count}) before docking.{mouse_note}{paralog_note}",
        )

    high_conf_sm = len(sm_buckets & {"Structure with Ligand", "High-Quality Ligand", "Druggable Family"}) > 0
    # Tier A: Constraint-cleared + SM pocket + (well-folded structure OR high-confidence ligand/family pocket with experimental PDB)
    if has_sm_pocket and (
        (pdb_count > 0 and (mean_plddt >= 70.0 or high_conf_sm))
        or (mean_plddt >= 70.0 and folded_frac >= 0.50)
    ):
        if pdb_count > 0 and mean_plddt < 70.0:
            struct_note = (
                f"{pdb_count} experimental PDB structure(s) (dock experimental domain PDB / domain slice; "
                f"full-length AF pLDDT {mean_plddt:.1f})"
            )
        elif pdb_count > 0:
            struct_note = f"{pdb_count} experimental PDB structure(s) (AF pLDDT {mean_plddt:.1f})"
        else:
            struct_note = f"AlphaFold mean pLDDT {mean_plddt:.1f} ({folded_frac * 100:.0f}% folded)"
        return (
            "TIER_A_READY_TO_DOCK",
            "Triple-Gate: GNINA+DiffDock -> Boltz-2 -> OpenMM MD",
            f"Constraint-cleared SM-tractable target ({', '.join(sorted(sm_buckets & _SM_POCKET_LABELS))}) with {struct_note}.{mouse_note}{paralog_note}",
        )

    # Tier B: Non-essential protein target needing Boltz-2 / pocket detection first
    if has_sm_pocket or pdb_count > 0 or folded_frac >= 0.45:
        if seq_len > 1500:
            reason = (
                f"Large multidomain protein ({seq_len} aa, AF pLDDT {mean_plddt:.1f}); "
                f"slice functional domains and co-fold pockets with Boltz-2 before docking.{mouse_note}"
            )
        elif mean_plddt < 70.0:
            reason = (
                f"Low global AlphaFold confidence (pLDDT {mean_plddt:.1f}, {folded_frac * 100:.0f}% folded); "
                f"run Boltz-2 / Chai-1 on conserved domains or complexes before docking.{mouse_note}"
            )
        else:
            reason = (
                f"Well-folded AlphaFold structure (pLDDT {mean_plddt:.1f}, {pdb_count} PDB entries) "
                f"without an Open Targets SM pocket label yet; run fpocket/P2Rank + Boltz-2.{mouse_note}"
            )
        return ("TIER_B_BOLTZ_GAP", "Pocket scan + Boltz-2 domain refinement", reason)

    alt_mods = []
    if ab_buckets:
        alt_mods.append("Antibody")
    if pr_buckets:
        alt_mods.append("PROTAC")
    alt_str = f" Alternative modality hints: {', '.join(alt_mods)}." if alt_mods else ""
    return (
        "TIER_C_LOW_SMALL_MOL_TRACTABILITY",
        "Literature / alternative modality scout",
        f"Low folded fraction ({folded_frac * 100:.0f}%, AF pLDDT {mean_plddt:.1f}) and no SM pocket bucket.{alt_str}{mouse_note}",
    )


def triage_undrugged_arena(
    *,
    arena_dir: Path,
    client: SourceClient,
) -> dict[str, Any]:
    """Triage all undrugged Tier-1 genes via AlphaFold DB, RCSB PDB, and Open Targets qualification."""
    artifacts_dir = arena_dir / "artifacts"
    undrugged_arts: list[dict[str, Any]] = []

    for art_file in sorted(artifacts_dir.glob("*.json")):
        env = json.loads(art_file.read_text(encoding="utf-8"))
        art = env.get("reveal", {}).get("artifact", {})
        if (art.get("summary") or {}).get("unique_molecules", 0) == 0:
            undrugged_arts.append(art)

    uniprots = sorted({(a.get("uniprot_ids") or [None])[0] for a in undrugged_arts if a.get("uniprot_ids")})
    ensembls = sorted({a["ensembl_id"] for a in undrugged_arts if a.get("ensembl_id")})

    af_map: dict[str, dict[str, Any] | None] = {}
    pdb_map: dict[str, int] = {}
    pdb_ids_map: dict[str, list[str]] = {}
    qual_map: dict[str, dict[str, Any]] = {}

    if uniprots:
        def _lookup_struct(uid: str) -> tuple[str, dict[str, Any] | None, int, list[str]]:
            cnt = client.rcsb_pdb_count(uid)
            ids = client.rcsb_pdb_entries(uid, limit=8) if cnt > 0 else []
            return uid, client.alphafold_prediction(uid), cnt, ids

        with ThreadPoolExecutor(max_workers=6) as pool:
            for uid, af_rec, pdb_cnt, pdb_ids in pool.map(_lookup_struct, uniprots):
                af_map[uid] = af_rec
                pdb_map[uid] = pdb_cnt
                pdb_ids_map[uid] = pdb_ids

    # Also fetch pinned supp4_evidence by gene symbol for fetal-vs-adult expression classification
    pinned_path = arena_dir / "genes_tier1.json"
    supp4_by_gene: dict[str, dict[str, Any]] = {}
    if pinned_path.exists():
        pinned_doc = json.loads(pinned_path.read_text(encoding="utf-8"))
        for g in pinned_doc.get("genes") or []:
            supp4_by_gene[str(g.get("symbol") or "")] = g.get("supp4_evidence") or {}

    if ensembls:
        raw_qual_map: dict[str, dict[str, Any]] = {}

        def _lookup_qual(ensg: str) -> tuple[str, dict[str, Any]]:
            return ensg, client.open_targets_qualification(ensg)

        with ThreadPoolExecutor(max_workers=6) as pool:
            for ensg, qraw in pool.map(_lookup_qual, ensembls):
                raw_qual_map[ensg] = qraw

        for art in undrugged_arts:
            ensg = art.get("ensembl_id")
            if ensg:
                qual_map[art["gene"]] = summarize_qualification(
                    raw_qual_map.get(ensg),
                    supp4_evidence=supp4_by_gene.get(art["gene"]),
                )

    tier_order = {
        "TIER_A_READY_TO_DOCK": 0,
        "TIER_B_BOLTZ_GAP": 1,
        "TIER_C_CONSTRAINT_LIABILITY": 2,
        "TIER_C_LOW_SMALL_MOL_TRACTABILITY": 3,
        "TIER_C_NON_PROTEIN_OR_UNMAPPED": 4,
    }

    targets_out: list[dict[str, Any]] = []
    gpu_jobs: list[dict[str, Any]] = []

    for art in undrugged_arts:
        uids = art.get("uniprot_ids") or []
        primary_uid = uids[0] if uids else None
        af = af_map.get(primary_uid) if primary_uid else None
        pdb_cnt = pdb_map.get(primary_uid, 0) if primary_uid else 0
        pdb_ids = pdb_ids_map.get(primary_uid, []) if primary_uid else []
        ensg = art.get("ensembl_id")
        qual = qual_map.get(art["gene"], summarize_qualification(None, supp4_by_gene.get(art["gene"])))
        tract = art.get("tractability") or {}

        gpu_tier, recommended_stage, rationale = classify_undrugged_target(
            gene=art["gene"],
            ensembl_id=ensg,
            uniprot_ids=uids,
            tractability=tract,
            af=af,
            pdb_count=pdb_cnt,
            qualification=qual,
        )

        entry = {
            "symbol": art["gene"],
            "approved_symbol": art.get("approved_symbol", art["gene"]),
            "approved_name": art.get("approved_name", ""),
            "locus": art.get("locus", ""),
            "band": art.get("band", ""),
            "tier": int(art.get("tier", 1)),
            "paper_score": art.get("paper_score", 0),
            "ensembl_id": ensg,
            "primary_uniprot": primary_uid,
            "uniprot_ids": uids,
            "tractability": tract,
            "sm_tractability": tract.get("SM") or [],
            "chemical_probes": art.get("chemical_probes") or [],
            "rcsb_pdb_count": pdb_cnt,
            "rcsb_pdb_ids": pdb_ids,
            "alphafold": af,
            "qualification": qual,
            "gpu_tier": gpu_tier,
            "recommended_stage": recommended_stage,
            "rationale": rationale,
        }
        targets_out.append(entry)

        if gpu_tier in ("TIER_A_READY_TO_DOCK", "TIER_B_BOLTZ_GAP") and primary_uid:
            gpu_jobs.append(
                {
                    "job_id": f"{art['arena_id']}:gpu:{art['gene']}",
                    "gene": art["gene"],
                    "approved_symbol": art.get("approved_symbol", art["gene"]),
                    "uniprot": primary_uid,
                    "ensembl_id": ensg,
                    "paper_score": art.get("paper_score", 0),
                    "gpu_tier": gpu_tier,
                    "min_vram_gb": 12 if gpu_tier == "TIER_A_READY_TO_DOCK" else 24,
                    "pipeline_stage": (
                        "triple_gate_dock_cofold_md"
                        if gpu_tier == "TIER_A_READY_TO_DOCK"
                        else "boltz2_domain_and_pocket_refinement"
                    ),
                    "target_class": qual.get("target_class"),
                    "ptsd_relevant_mouse_hits": qual.get("ptsd_relevant_mouse_hits", []),
                    "structure_source": {
                        "alphafold_entry": (af or {}).get("entry_id"),
                        "alphafold_is_isoform": bool((af or {}).get("is_isoform_or_fragment", False)),
                        "alphafold_pdb_url": (af or {}).get("pdb_url"),
                        "alphafold_cif_url": (af or {}).get("cif_url"),
                        "rcsb_pdb_count": pdb_cnt,
                        "experimental_pdb_ids": pdb_ids,
                        "mean_plddt": (af or {}).get("mean_plddt"),
                        "sequence_length": (af or {}).get("length"),
                    },
                    "ligand_library": "CNS_REPURPOSING_LIBRARY_V1",
                    "docking_tools": ["gnina", "diffdock", "boltz2", "openmm"],
                    "consensus_rule": (
                        "Gate 0 EF1% >= 3.0 -> Gate 1 GNINA+DiffDock (<4A) -> "
                        "Gate 2 Boltz-2 (ipTM >= 0.70, strain < 5 kcal/mol, polar PLIF) -> "
                        "Gate 3 10ns OpenMM MD (RMSD < 2.5A) + independent 2nd GPU verification."
                    ),
                }
            )

    # Sort: Tier A first, prioritize mouse PTSD-behavior hits & target class & PDB & paper score
    targets_out.sort(
        key=lambda t: (
            tier_order.get(t["gpu_tier"], 9),
            -int(bool((t.get("qualification") or {}).get("ptsd_relevant_mouse_hits"))),
            -int(t["rcsb_pdb_count"] > 0),
            -float(t["paper_score"] or 0),
            t["symbol"],
        )
    )
    gpu_jobs.sort(
        key=lambda j: (
            tier_order.get(j["gpu_tier"], 9),
            -int(bool(j.get("ptsd_relevant_mouse_hits"))),
            -float(j["paper_score"] or 0),
            j["gene"],
        )
    )

    counts = {
        "total_undrugged": len(targets_out),
        "tier_a_ready_to_dock": sum(1 for t in targets_out if t["gpu_tier"] == "TIER_A_READY_TO_DOCK"),
        "tier_b_boltz_gap": sum(1 for t in targets_out if t["gpu_tier"] == "TIER_B_BOLTZ_GAP"),
        "tier_c_constraint_liability": sum(1 for t in targets_out if t["gpu_tier"] == "TIER_C_CONSTRAINT_LIABILITY"),
        "tier_c_low_tractability": sum(
            1
            for t in targets_out
            if t["gpu_tier"] in ("TIER_C_LOW_SMALL_MOL_TRACTABILITY", "TIER_C_NON_PROTEIN_OR_UNMAPPED")
        ),
        "with_experimental_pdb": sum(1 for t in targets_out if t["rcsb_pdb_count"] > 0),
        "with_alphafold_model": sum(1 for t in targets_out if t["alphafold"] is not None),
        "with_mouse_behavior_hit": sum(
            1 for t in targets_out if bool((t.get("qualification") or {}).get("ptsd_relevant_mouse_hits"))
        ),
        "adult_ptsd_circuit_expressed": sum(
            1
            for t in targets_out
            if ((t.get("qualification") or {}).get("adult_brain_expression") or {}).get("expression_status")
            == "ADULT_PTSD_CIRCUIT_EXPRESSED"
        ),
        "fetal_only_risk": sum(
            1
            for t in targets_out
            if ((t.get("qualification") or {}).get("adult_brain_expression") or {}).get("expression_status")
            == "FETAL_ONLY_RISK"
        ),
        "adult_brain_low_gated": sum(
            1
            for t in targets_out
            if ((t.get("qualification") or {}).get("adult_brain_expression") or {}).get("expression_status")
            == "ADULT_BRAIN_LOW"
        ),
        "lethality_constraint_gated": sum(
            1 for t in targets_out if t["gpu_tier"] == "TIER_C_CONSTRAINT_LIABILITY"
        ),
        "high_paralog_selectivity_risk": sum(
            1
            for t in targets_out
            if ((t.get("qualification") or {}).get("paralog_selectivity") or {}).get("selectivity_risk") == "HIGH"
        ),
    }

    triage_payload = {
        "triaged_at_utc": utc_now_iso(),
        "sources": {
            "alphafold_db": "AlphaFold Protein Structure Database API v6 (CC BY 4.0)",
            "rcsb_pdb": "RCSB PDB Search API v2 (CC0 1.0)",
            "open_targets": "Open Targets 26.09 Tractability, Homologues & Target Qualification (CC0 1.0; Broad DepMap excluded)",
            "gtex": "GTEx Portal Adult Human Brain Baseline Expression TPM (via Open Targets 26.09)",
            "gnomad": "gnomAD v4 Loss-of-Function Constraint LOEUF (CC0 1.0 via Open Targets 26.09)",
            "impc_mgi": "IMPC / MGI Mouse Knockout Behavior & Lethality Phenotypes (CC BY 4.0 via Open Targets 26.09)",
        },
        "counts": counts,
        "targets": targets_out,
    }

    jobs_payload = {
        "generated_at_utc": utc_now_iso(),
        "arena_id": arena_dir.name,
        "positive_controls_required_first": [
            {"gene": "GRIA1", "uniprot": "P42261", "known_active": "PERAMPANEL", "chembl_id": "CHEMBL1214124"},
            {"gene": "SLC6A4", "uniprot": "P31645", "known_active": "SERTRALINE", "chembl_id": "CHEMBL809"},
            {"gene": "PDE4B", "uniprot": "Q07343", "known_active": "ROFLUMILAST", "chembl_id": "CHEMBL193240"},
        ],
        "total_jobs": len(gpu_jobs),
        "jobs": gpu_jobs,
    }

    atomic_write_json(arena_dir / "undrugged_triage.json", triage_payload, indent=2)
    atomic_write_json(arena_dir / "gpu_jobs.json", jobs_payload, indent=2)
    return triage_payload
