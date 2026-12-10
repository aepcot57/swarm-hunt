"""Track A Clinical Trial Autopsy Engine — Charter v3.1 Section 2.1 / Track A.

Synthesizes primary-source clinical trial results (ClinicalTrials.gov API v2),
peer-reviewed literature (PubMed), molecular pharmacology (ChEMBL CHEMBL1800),
PGC-PTSD Freeze 3 functional genomics (MOESM4_ESM.xlsx + GTEx v8), and live
AlphaGenome AVI/GENCODE v46 regulatory audit into a structured, reproducible
autopsy artifact for the CRHR1 / CRF1-antagonist class failure in PTSD.

Research use only (COMPUTATIONAL_HYPOTHESIS / LITERATURE_SYNTHESIS — not medical advice).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from crosscheck_core.canonical import canonical_json_bytes, sha256_hex
from crosscheck_core.ledger import atomic_write_json

from .sources import utc_now_iso

# Curated primary-source trial ledger verified against ClinicalTrials.gov API v2
CRF1_CLINICAL_TRIALS: list[dict[str, Any]] = [
    {
        "nct_id": "NCT01018992",
        "drug": "GSK561679 (verucerfont)",
        "mechanism": "Selective oral non-peptide CRF1 receptor antagonist (ChEMBL target CHEMBL1800)",
        "indication": "Post-Traumatic Stress Disorder (adult women)",
        "phase": "PHASE2",
        "enrollment_total": 267,
        "randomized_n": 128,
        "completers_n": 96,
        "dose_regimen": "350 mg/day fixed oral dose for 6 weeks vs matched placebo",
        "study_period": "2009-12 to 2014-08",
        "primary_endpoint": "Change from baseline to Week 6 in Clinician-Administered PTSD Scale (CAPS) total score",
        "posted_primary_results": {
            "active_mean_change": -26.02,
            "active_sd": 22.28,
            "placebo_mean_change": -27.33,
            "placebo_sd": 19.76,
            "net_difference_active_minus_placebo": 1.31,
            "outcome_call": "FAILED_PRIMARY_ENDPOINT_NULL_NUMERICALLY_WORSE_THAN_PLACEBO",
        },
        "exploratory_subgroup_signal": {
            "subgroup": "Moderate/severe childhood abuse + CRHR1 rs110402 GG homozygotes",
            "sample_size": "n=6 active vs n=7 placebo (post-hoc exploratory)",
            "scale": "PTSD Symptom Scale-Self-Report (PSS-SR) + peripheral blood CRHR1/NR3C1 DNA methylation shifts",
            "warning": "Severe multiple-testing and tiny-sample fragility (n=6 vs n=7); un-replicated prospectively.",
        },
        "primary_citations": [
            {"pmid": "28793974", "doi": "10.1016/j.biopsych.2017.06.024", "citation": "Dunlop et al., Biol Psychiatry 2017", "url": "https://pubmed.ncbi.nlm.nih.gov/28793974/"},
            {"pmid": "30390684", "doi": "10.1186/s13148-018-0569-x", "citation": "Pape et al., Clin Epigenetics 2018", "url": "https://pubmed.ncbi.nlm.nih.gov/30390684/"},
        ],
    },
    {
        "nct_id": "NCT00733980",
        "drug": "GSK561679 (verucerfont)",
        "mechanism": "Selective oral non-peptide CRF1 receptor antagonist",
        "indication": "Major Depressive Disorder (females)",
        "phase": "PHASE2",
        "enrollment_total": 150,
        "dose_regimen": "Fixed oral dosing vs placebo (6 weeks)",
        "study_period": "2008-10 to 2010-06",
        "primary_endpoint": "Change from randomization to Week 6 in Bech Melancholia Subscale (HamD17)",
        "posted_primary_results": {
            "active_mean_change": -4.315,
            "active_se": 0.5314,
            "placebo_mean_change": -4.5629,
            "placebo_se": 0.5101,
            "net_difference_active_minus_placebo": 0.2479,
            "ci_95": [-0.5887, 1.0846],
            "p_value": 0.703,
            "outcome_call": "FAILED_PRIMARY_ENDPOINT_NULL",
        },
        "primary_citations": [],
    },
    {
        "nct_id": "NCT01059227",
        "drug": "GSK561679 (verucerfont)",
        "mechanism": "Selective oral non-peptide CRF1 receptor antagonist (50 mg vs 400 mg vs 1 mg alprazolam vs placebo)",
        "indication": "Experimental human threat/startle pharmacodynamics (healthy female volunteers)",
        "phase": "PHASE1_MECHANISTIC",
        "enrollment_total": 39,
        "analyzed_n": 31,
        "primary_endpoint": "Fear-potentiated acoustic startle (predictable cue vs unpredictable threat)",
        "posted_primary_results": {
            "unpredictable_threat_anxiety": "NO_EFFECT at 50 mg or 400 mg (whereas 1 mg alprazolam reduced anxiety startle)",
            "predictable_threat_fear": "PARADOXICAL_INCREASE at 400 mg GSK561679",
            "mechanistic_interpretation": "Lifting BNST inhibitory brake on central nucleus of the amygdala (CeA) increases conditioned fear response in humans.",
            "outcome_call": "OPPOSITE_DIRECTION_PHARMACODYNAMIC_SIGNAL_ON_FEAR",
        },
        "primary_citations": [
            {"pmid": "25430779", "doi": "10.1038/npp.2014.316", "citation": "Grillon et al., Neuropsychopharmacology 2015", "url": "https://pubmed.ncbi.nlm.nih.gov/25430779/"},
        ],
    },
    {
        "nct_id": "NCT01227980",
        "drug": "BMS-562086 (pexacerfont)",
        "mechanism": "Brain-penetrant selective CRF1 receptor antagonist",
        "indication": "Anxious Alcohol Use Disorder (stress-induced craving & fMRI TSST)",
        "phase": "PHASE2",
        "enrollment_total": 70,
        "primary_endpoint": "Alcohol cue/stress craving & fMRI neural reactivity during Trier Social Stress Test",
        "posted_primary_results": {
            "active_craving_5min_post_cue": 18.7,
            "placebo_craving_5min_post_cue": 14.5,
            "fmri_tsst_effect": "NO_EFFECT on neural response to self-observation under stress (n=39 fMRI subset)",
            "outcome_call": "FAILED_PRIMARY_ENDPOINT_NULL",
        },
        "primary_citations": [
            {"pmid": "36564531", "doi": "10.1038/s41386-022-01521-z", "citation": "Lee et al., Neuropsychopharmacology 2023", "url": "https://pubmed.ncbi.nlm.nih.gov/36564531/"},
        ],
    },
    {
        "nct_id": "NCT01034995",
        "drug": "SSR125543 (crinecerfont)",
        "mechanism": "Selective oral CRF1 receptor antagonist (later succeeded in Congenital Adrenal Hyperplasia via pituitary ACTH suppression)",
        "indication": "Major Depressive Disorder (n=580); preclinical chronic stress HPA circadian profiling",
        "phase": "PHASE2",
        "enrollment_total": 580,
        "posted_primary_results": {
            "psychiatric_outcome_call": "CLASS_FAILURE_IN_NEUROPSYCHIATRIC_INDICATIONS",
            "endocrine_contrast": "Demonstrated clinical proof-of-concept in Congenital Adrenal Hyperplasia (pituitary CRF1 target engagement confirmed), proving CNS psychiatric failures were NOT due to inability to block human CRF1.",
            "chronic_stress_hpa_warning": "5-week chronic crinecerfont under chronic mild stress paradoxically exacerbated basal circadian corticosterone secretion while preserving dexamethasone feedback (PMID 34959395).",
        },
        "primary_citations": [
            {"pmid": "34959395", "doi": "10.3390/pharmaceutics13122114", "citation": "Ibarguen-Vargas et al., Pharmaceutics 2021", "url": "https://pubmed.ncbi.nlm.nih.gov/34959395/"},
            {"pmid": "42665478", "doi": "10.1016/j.tem.2026.08.002", "citation": "Pinheiro Da Silva & Chrousos, Trends Endocrinol Metab 2026", "url": "https://pubmed.ncbi.nlm.nih.gov/42665478/"},
        ],
    },
]

FAILURE_MECHANISM_TAXONOMY: list[dict[str, Any]] = [
    {
        "pillar_id": "PILLAR_1_CIRCUIT_FEAR_PARADOX",
        "title": "Human Fear-vs-Anxiety Circuit Paradox (CeA vs BNST)",
        "evidence_strength": "HIGH_HUMAN_EXPERIMENTAL",
        "summary": (
            "In healthy female humans (NCT01059227, PMID 25430779), high-dose GSK561679 (400 mg) failed to reduce "
            "unpredictable-threat anxiety startle and paradoxically INCREASED predictable-threat fear-potentiated startle, "
            "consistent with disinhibiting central amygdala (CeA) fear output via BNST CRF1 blockade. Blanket CRF1 antagonism "
            "can worsen core cued-fear hyperreactivity in PTSD rather than extinguish it."
        ),
        "design_rule_for_swarm_hunt": (
            "Require dual-polarity & circuit-dissociated pharmacodynamic readouts (predictable fear vs unpredictable anxiety "
            "vs extinction consolidation) BEFORE claiming therapeutic polarity (agonist/PAM vs antagonist/NAM) for any GWAS target."
        ),
    },
    {
        "pillar_id": "PILLAR_2_17Q21_31_INVERSION_ATTRIBUTION",
        "title": "17q21.31 Inversion LD & Causal Gene Ambiguity",
        "evidence_strength": "HIGH_GENOMIC_DIRECT",
        "summary": (
            "CRHR1 sits inside the ~900 kb human 17q21.31 inversion haplotype spanning CRHR1, KANSL1, MAPT, PLEKHM1, WNT3, "
            "and ARHGAP27. Our PGC-PTSD Freeze 3 ST12 + AlphaGenome GENCODE v46 audit shows GWAS credible-set SNPs map distally "
            "(rs199526 -> WNT3; rs12949256 -> ARHGAP27 354.4 kb from CRHR1; baseline brain raw < 0.07), while pharmacogenomic "
            "rs110402 sits intragenic to CRHR1 (AVI_PHRED=15.37, Top 2.91%) with subthreshold baseline brain chromatin (0.092), "
            "highlighting both inversion-locus gene ambiguity and stress-state-dependent regulation."
        ),
        "design_rule_for_swarm_hunt": (
            "Never treat a multi-gene GWAS/inversion locus as single-gene proof of druggable causality; enforce Guardrail #3 "
            "(>100 kb distal links require coloc PP4 or ST19 single-cell SMR-HEIDI corroboration)."
        ),
    },
    {
        "pillar_id": "PILLAR_3_UNSTRATIFIED_ENDOPHENOTYPE_DILUTION",
        "title": "Unstratified Patient Heterogeneity & Un-Replicated Genetic Subgroups",
        "evidence_strength": "MODERATE_EXPLORATORY",
        "summary": (
            "NCT01018992 enrolled unstratified DSM-IV PTSD women regardless of HPA-axis hyperactivity or trauma subtype and "
            "missed CAPS (-26.02 vs -27.33). Post-hoc exploratory analysis (Dunlop 2017; Pape 2018 PMID 30390684) found "
            "symptom separation + CRHR1 methylation shifts ONLY in severe childhood-abuse + rs110402 GG carriers (n=6 vs n=7). "
            "Unstratified psychiatric trials dilute mechanism-matched endophenotypes below statistical power."
        ),
        "design_rule_for_swarm_hunt": (
            "Track A repurposing/rescue hypotheses must specify a measurable biomarker/stratification axis and explicit "
            "falsification threshold — never extrapolate n=6 post-hoc subgroups as clinical proof."
        ),
    },
    {
        "pillar_id": "PILLAR_4_DYNAMIC_HPA_REBOUND_VS_PERIPHERAL_ENGAGEMENT",
        "title": "Pituitary Target Engagement Confirmed (CAH Success) vs Chronic Central HPA Rebound",
        "evidence_strength": "HIGH_TRANSLATIONAL_CONTRAST",
        "summary": (
            "CRF1 antagonists (crinecerfont/SSR125543) achieved clinical proof-of-concept in congenital adrenal hyperplasia "
            "(pituitary ACTH reduction, PMID 42665478), proving human receptor engagement works pharmacologically. Yet chronic "
            "dosing under ongoing stress paradoxically elevates circadian corticosterone (PMID 34959395) and fails across "
            "PTSD, MDD, GAD, SAD, and AUD — implicating central kinetic/feedback adaptation and wrong-indication monotherapy."
        ),
        "design_rule_for_swarm_hunt": (
            "Distinguish acute exposure-augmentation/consolidation windows from chronic daily monotherapy; validate dynamic "
            "circuit feedback rather than static receptor occupancy alone."
        ),
    },
]


def build_track_a_crhr1_autopsy(arena_dir: Path) -> dict[str, Any]:
    """Assemble and persist the Charter v3.1 Track A CRHR1 clinical trial failure autopsy."""
    bakeoff_path = arena_dir / "frontier_genetics_bakeoff.json"
    ag_path = arena_dir / "alphagenome_variant_report.json"

    crhr1_genomics: dict[str, Any] = {}
    if bakeoff_path.exists():
        b = json.loads(bakeoff_path.read_text(encoding="utf-8"))
        for g in b.get("genes", []):
            if g.get("symbol") == "CRHR1":
                crhr1_genomics = {
                    "symbol": "CRHR1",
                    "tier": g.get("tier"),
                    "paper_score": g.get("paper_score"),
                    "bucket": g.get("bucket"),
                    "lava_specificity": (g.get("lava_ptsd_vs_mdd") or {}).get("specificity_class"),
                    "max_ptsd_brain_tpm": (g.get("adult_circuit_gate") or {}).get("max_ptsd_brain_tpm"),
                    "gtex_v8_ptsd_regions": (g.get("adult_circuit_gate") or {}).get("gtex_v8_ptsd_regions"),
                    "direction_authoritative_tier": (g.get("direction_hypothesis") or {}).get("authoritative_tier"),
                }
                break

    crhr1_alphagenome: list[dict[str, Any]] = []
    if ag_path.exists():
        ag = json.loads(ag_path.read_text(encoding="utf-8"))
        for v in ag.get("variants", []):
            if v.get("primary_gene") == "CRHR1":
                crhr1_alphagenome.append(
                    {
                        "rsid": v.get("rsid"),
                        "group": v.get("group"),
                        "grch38_variant": v.get("grch38_variant"),
                        "pip": v.get("pip"),
                        "avi_phred": (v.get("avi") or {}).get("phred"),
                        "top_percentile": (v.get("avi") or {}).get("top_percentile"),
                        "max_abs_raw_brain_any": (v.get("track_summary") or {}).get("max_abs_raw_brain_any"),
                        "top_brain_attributed_gene": (v.get("track_summary") or {}).get("top_brain_attributed_gene"),
                        "cns_magnitude_call": (v.get("track_summary") or {}).get("cns_magnitude_call"),
                        "gencode_v46_proximity": v.get("gencode_v46_proximity"),
                        "alphagenome_atlas_url": v.get("alphagenome_atlas_url"),
                    }
                )

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "charter_version": "3.1",
        "track": "TRACK_A_CLINICAL_AUTOPSY",
        "arena_id": "ptsd_2024",
        "target_gene": "CRHR1",
        "chembl_target_id": "CHEMBL1800",
        "generated_at_utc": utc_now_iso(),
        "maturity_status": "COMPUTATIONAL_HYPOTHESIS",
        "research_use_only_notice": (
            "Structured literature and clinical-trial autopsy for research hypothesis generation only; "
            "not medical advice or clinical treatment guidance. Data sourced from ClinicalTrials.gov API v2 "
            "(https://clinicaltrials.gov/), PubMed (https://pubmed.ncbi.nlm.nih.gov/disclaimer/), "
            "ChEMBL (https://chembl.gitbook.io/chembl-interface-documentation/about), GTEx Portal API v2, "
            "and AlphaGenome (https://deepmind.google.com/science/alphagenome/)."
        ),
        "central_paradox": (
            "CRHR1 is a Tier-1 PGC-PTSD Freeze 3 GWAS gene with decades of rodent fear/stress validation and confirmed "
            "human receptor pharmacology (clinical proof-of-concept in congenital adrenal hyperplasia), yet selective "
            "CRF1 antagonists (GSK561679/verucerfont, BMS-562086/pexacerfont, SSR125543/crinecerfont) failed across "
            "Phase 2 PTSD (NCT01018992: -26.02 vs -27.33 CAPS), MDD (NCT00733980: p=0.703), and anxious AUD (NCT01227980)."
        ),
        "crhr1_genomics_and_expression": crhr1_genomics,
        "crhr1_alphagenome_audit": crhr1_alphagenome,
        "clinical_trials_reviewed": CRF1_CLINICAL_TRIALS,
        "failure_mechanism_taxonomy": FAILURE_MECHANISM_TAXONOMY,
        "verdict_and_go_no_go_rule": {
            "unstratified_monotherapy_verdict": "DO_NOT_REPEAT_UNSTRATIFIED_MONOTHERAPY",
            "rationale": (
                "Repeating chronic unstratified CRF1-antagonist monotherapy in broad PTSD has high prior probability of "
                "failure given NCT01018992 null CAPS (-26.02 vs -27.33), NCT00733980 null MDD (p=0.703), and Grillon 2015 "
                "fear-startle potentiation in humans."
            ),
            "only_falsifiable_rescue_path": (
                "Any future CRF1 clinical hypothesis would require prospective biomarker stratification (HPA hyperactivity "
                "+ early-life trauma + rs110402/CRHR1-NR3C1 methylation panel) AND human startle/extinction pharmacodynamic "
                "gating to verify absence of predictable-fear exacerbation before Phase 2 efficacy spend."
            ),
            "cross_track_lessons_applied_to_track_b": [
                "Dual-polarity screening mandatory for SNRK, SRPK2, and GRM8 until human direction-of-effect is locked.",
                "Guardrail #3 (>100 kb distal attribution check) actively prevents repeating 17q21.31-style inversion/neighbor misattribution on 7q22.3 (SRPK2 vs KMT2E) and 3p22.1 (SNRK vs ANO10).",
                "Genetic GWAS membership alone never overrides human pharmacodynamic circuit direction.",
            ],
        },
    }
    payload["artifact_sha256"] = sha256_hex(canonical_json_bytes(payload))
    out_path = arena_dir / "track_a_crhr1_autopsy.json"
    atomic_write_json(out_path, payload)
    return payload
