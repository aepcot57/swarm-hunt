# Swarm Hunt (`ptsd_2024`) — Converged Frontier PTSD Research Charter v3.1

> **Approval Status:** **Mutually Approved (`APPROVE`)** by Antigravity (Gemini) and Grok Bot (xAI) across four adversarial review rounds (`res-20261209-161831-0f9c.md` → `res-20261209-162542-a561.md` → `res-20261209-171227-0b66.md` → `res-20261209-171923-e85e.md`), integrating Dave's external scientific review (`PTSD_Charter_v2.1_Scientific_Review.md` Parts A–F) and Grok Bot's final pre-registration polish (`NB-a`–`NB-e`).  
> **Central Thesis:** *"An open, falsifiable, closed-loop discovery system for psychiatric genetics that makes signed predictions before the data exist, and is scored by the world."*  
> **Scope & Safety:** Research synthesis and computational/experimental hypothesis-testing platform — **never medical advice or treatment claims**. Every public dossier carries an explicit maturity status (`COMPUTATIONAL_HYPOTHESIS` / `ASSAY_VALIDATED` / `HUMAN_TESTED`), plain-language patient-safe framing, and side-by-side reporting of negative results and calibration scores. Contains zero secrets, zero registration tokens, and zero blinded control/decoy identities or numeric scores.

---

## 1. Scientific Foundation & Ground Truth (`ptsd_2024`)
- **Primary GWAS anchor:** Nievergelt et al. (*Nat Genet* 56:792–808, 2024; `95` risk loci, `43` prioritized Tier-1 genes in paper abstract).
- **Exact working-set reconciliation (`MOESM8_ESM.xlsx`, `"All Genes"`, `413` total rows vs. `~415` headline: `47` Tier-1 + `82` Tier-2 + `284` unprioritized = `129`-gene working set):**
  - Empirical Tier-1 breakdown accounting for the `43` abstract vs. `47` supplement-row delta: `2` chrX genes (`IGSF1`, `MTM1`), `4` shared-locus Tier-1 gene pairs (`locus 28: EFNA5/FBXL17`, `locus 67: NOS1/PEBP1`, `locus 68: PEBP1/SUDS3`, `locus 83: C17orf58/BPTF`), and `7` HGNC-verified legacy aliases (`C10orf11 → LRMDA`, `C6orf100 → LINC01556`, `HIST1H1B → H1-5`, `HIST1H2AL → H2AC16`, `HIST1H2BN → H2BC15`, `HIST1H3I → H3C11`, `HIST1H4L → H4C13`).
- **Pinned supplementary tables verified in `MOESM4_ESM.xlsx`:** `ST6` (EUR GWS loci), `ST7` (Freeze-3 novelty vs. prior PTSD GWAS), `ST12` (fine-mapping PIP credible sets), `ST16` (brain TWAS), `ST17` (brain eQTL SMR), `ST18`/`ST19` (dlPFC single-cell MAGMA & **eQTL SMR**), `ST20` (blood pQTL SMR), `ST24`–`ST26` (PTSD-MDD `r_g` and **locus-level LAVA**), and `ST31` (gene prioritization scoring).
- **Ancestry disclosure (explicit on all outputs):** Fine-mapping (`ST12`), TWAS/SMR (`ST16`, `ST17`, `ST19`), and LAVA (`ST26`) derive primarily from **European-ancestry (EUR)** GWAS/QTL panels, whereas the overall Nievergelt 2024 GWAS is multi-ancestry. Every target dossier explicitly flags EUR-QTL provenance and transferability limits. Independent multi-ancestry / Million Veteran Program (MVP) replication is framed strictly as **conditional on summary-statistic access / collaborator agreements** (never implied as secured).
- **Locus-to-gene discipline (`prioritized ≠ causal`):** Nearest/prioritized GWAS gene labels are starting candidates, never settled causal genes. Mis-assigned locus-to-gene calls are audited via `ST12` fine-mapped credible sets (`SuSiE`/PIP), `ST17`/`ST19` SMR-HEIDI, `coloc` PP4, and AlphaGenome regulatory annotations — **with locus-to-gene re-assignment strictly contingent on `coloc`/SMR corroboration, never AlphaGenome distal enhancer-gene linking alone** (§3.2).

---

## 2. Core Epistemic Engine — Signed Prediction Ledger & Leakage-Clean Retrodiction

### 2.1 Signed Public Prediction Ledger (with Anti-Gaming Controls)
Built directly on `crosscheck_core` (RFC 8785 canonical JSON + RFC 8032 Ed25519 commit-reveal + hash-chained audit ledger). Every registered prediction carries `p ∈ [0, 1]`, timestamp, provenance, and machine-checkable falsification criteria, enforced by **four mandatory anti-gaming controls**:
1. **Pre-registered prediction universe:** The exact set of claims/targets/trials to be scored is fixed and signed *before* outcomes are observed — preventing cherry-picking easy high-confidence calls.
2. **Per-class base-rate reference & Brier Skill Score (`BSS`):** Every Brier score is reported alongside a **prediction-class-specific** base-rate/climatology reference (`BS_ref`) as **`BSS = 1 − (BS / BS_ref)`** plus calibration curves (never a single blended global base rate):
   - *Genetics retrodiction class:* historical sub-threshold → genome-wide-significant replication base rate;
   - *Clinical trial forecast class:* Phase 2/3 psychiatric RCT primary-endpoint success base rate;
   - *Wet-lab assay class:* empirical primary screening hit base rate for the assay family.
3. **No selective resolution:** Every registered prediction must resolve (`TRUE` / `FALSE`) or be permanently and publicly marked `UNRESOLVED` with an audited reason — zero silent dropping.
4. **Pre-committed resolution source & adjudication rule:** Every entry names its exact authoritative resolution source (e.g., specific ClinicalTrials.gov NCT primary endpoint readout, CRO blinded assay CSV + `Z'`, or specific GWAS replication table column) and tie-breaking/ambiguity adjudication rule *at registration time*.

### 2.2 Leakage-Clean Time-Frozen Retrodiction Benchmark (Explicit Gate)
- **Strict zero-leakage rule:** Historical retrodiction **strictly excludes ALL models whose training data postdate the freeze cutoff** — explicitly banning **both LLM memory recall AND AlphaGenome (*Nature* 2026, trained on post-2019 ENCODE/GTEx tracks)** from historical retrodiction features/models!
- **Explicit dual-cutoff & pre-registered input specification:**
  1. *GWAS data freeze cutoff:* **2019-10-08** (PGC-PTSD Freeze 2, Nievergelt et al., *Nat Commun* 2019, `s41467-019-12576-w`). Before execution, pre-register the exact Freeze-2 summary-statistics file version/SHA-256 and PGC/dbGaP access path.
  2. *Feature & annotation cutoff:* Every feature, QTL panel, or annotation model used in historical retrodiction must have a documented release/training cutoff strictly **predating the Freeze-2/pre-Freeze-3 horizon** (e.g., GTEx v7/v8-era tracks `<= 2019–2020`, named explicitly with version and release date in the pre-registration manifest so compliance is mechanically auditable).
  3. *Held-out outcome label:* Pre-register the exact `ST6`/`ST7` column(s) in `MOESM4_ESM.xlsx` operationalizing binary Freeze-3 GWS replication, plus the frozen feature list, model family, and hyperparameters (evaluated strictly out-of-fold / held-out).
  4. *Structural binding retrodiction:* Evaluate only complexes/ligands strictly postdating docking/co-folding training cutoffs (or explicitly flag overlap and evaluate on property-matched decoy enrichment rather than claiming out-of-time novelty).
  5. *Prospective-only scope for LLMs & AlphaGenome:* **AlphaGenome** and **multi-model LLM agents** are used strictly for **present-day target triage (§3) and prospective, pre-registered future predictions** (unreported ClinicalTrials.gov PTSD trials, upcoming CRO wet-lab assays, future GWAS releases) — never scored on historical retrodiction.
- **Explicit Retrodiction Gate:** Forward-calibration claims for the swarm are **explicitly gated** on completing a verified leakage-clean retrodiction benchmark. If a strictly pre-cutoff retrodiction dataset cannot be assembled cleanly without leakage, forward-calibration claims pause (logged publicly as `RETRODICTION_UNAVAILABLE`) rather than proceeding on contaminated scores.

### 2.3 Adversarial Multi-Model Red Team (with Explicit Go/No-Go Rule)
- Independent model families/roles argue every hypothesis with a standing mandate to falsify the top 3 picks; disagreement is published directly as epistemic uncertainty.
- **Advance / Halt Go-No-Go Rule on Unresolved Disagreement:**
  - *Bounded disagreement (`|p_max − p_min| <= 0.20`, provisional heuristic to be recalibrated once ledger calibration data accumulate, and zero blocking causality/methodology objection):* Publish full probability interval `[p_min, p_max]` in the Prediction Ledger; target may proceed with an explicit uncertainty flag.
  - *Material disagreement (`|p_max − p_min| > 0.20` OR an unresolved blocking objection on locus causality, polarity, or assay validity):* **Halt downstream MD/CRO spend** on that hypothesis until resolved by either (a) a pre-registered discriminating experiment (e.g., dual-polarity assay or orthogonal QTL check) or (b) documented human-expert adjudication recorded in the audit log — never silently greenlight, never permanently deadlock.

### 2.4 Human-Expert Calibration & Reproducible Code
- Benchmark agent extraction/audit accuracy against a **human-expert gold-standard sample (`n >= 15–20` floor)** and **always report the exact 95% Wilson confidence interval**; automatically expand sample size if the 95% CI straddles any quality/decision threshold. All quantitative analyses (SMR, LAVA, MR, FAERS, enrichment) execute via reproducible deterministic Python scripts — zero unverified LLM arithmetic.

---

## 3. Target Selection, Directionality & Adult-Circuit Modifiability (Unified Rubric)

### 3.1 Authoritative Tissue & Cell-Type Hierarchy
When directional evidence disagrees across tissues:
1. **Tier 1 (Authoritative):** Adult human PTSD-relevant CNS region & cell-type QTLs (amygdala, mPFC/vmPFC, dlPFC, hippocampus; excitatory/inhibitory neuronal & glial subtypes — e.g., `ST19` dlPFC single-cell eQTL SMR, PsychENCODE sn-eQTL, Daskalakis 2024 / Girgenti 2021 cell-type context).
2. **Tier 2 (Supportive):** Bulk adult human brain tissue eQTL/TWAS (`ST16`, `ST17`, GTEx adult brain regions).
3. **Tier 3 (Peripheral Proxy Only):** Blood pQTL (`ST20`). Cannot override a discordant adult CNS brain eQTL; explicitly tagged as peripheral proxy.

### 3.2 Direction of Effect, PTSD-vs-MDD Specificity & AlphaGenome Guardrails
- **Expanded pinned direction inputs:** Integrate `ST19` (dlPFC single-cell eQTL SMR) alongside `ST16`/`ST17`/`ST20` (`27` rows / `20` genes), plus `ST12` fine-mapped credible sets scored with AlphaGenome and formal two-sample MR.
- **PTSD-vs-MDD specificity (`LAVA` primary, `MVMR` supportive):** Because PTSD and MDD share `r_g ≈ 0.70–0.80`, multivariable MR (MVMR-MDD) is prone to weak conditional instruments and unstable estimates. Therefore:
  - Treat Nievergelt 2024's locus-level **LAVA local genetic correlation (`ST26`)** as the **primary** locus-level PTSD-vs-MDD specificity partition;
  - Run **IVW + MR-Egger (pleiotropy intercept) + weighted median + Steiger directionality + MVMR-MDD** as supportive sensitivity checks, **mandatorily reporting conditional F-statistics** (flagging `F_cond < 10` as weak-instrument / underpowered rather than overclaiming PTSD specificity).
- **Tightened multiple-testing thresholds (unified across Charter):**
  - SMR: `p_SMR < 0.05 / N_tested` (exact `N_tested` logged per table/cell type) AND `p_HEIDI >= 0.05`.
  - Colocalization: `coloc PP4 >= 0.75`.
  - MR: **FDR `q < 0.05`** across tested genes, concordant IVW / weighted-median sign, MR-Egger intercept `p >= 0.05`, and Steiger directionality `p < 0.05`.
- **Five mandatory AlphaGenome guardrails (present-day triage & prospective predictions only):**
  1. *Molecular regulatory sign only:* Predicts expression/splicing/chromatin/eQTL sign — **never** disease-risk direction, **never** therapeutic polarity (PAM/NAM), and **never** modality choice (PROTAC/ASO).
  2. *Training circularity control:* Trained on ENCODE/GTEx tracks; concordance with GTEx/`ST17` is partially self-confirming, so weight corroboration from **held-out / non-training QTL cohorts** higher than training-overlapping tissues.
  3. *Distal linking limit (`> 100 kb`):* Distal enhancer-gene linking beyond `100 kb` is a documented weak spot — **never** re-assign a GWAS locus to a distal gene on AlphaGenome alone; require `coloc` PP4 or SMR-HEIDI corroboration.
  4. *Cell-type uncertainty:* PTSD-relevant CNS cell types (amygdala exc/inh, vmPFC) are under-represented relative to bulk tracks — attach explicit elevated uncertainty to cell-type-resolved predictions.
  5. *Sign, not calibrated magnitude:* Use predicted regulatory **sign** with reported uncertainty, not raw track deltas as calibrated effect sizes.
- **Provenance-tagged polarity rule:** Every target carries explicit provenance (`GWAS_LOCUS`, `ALPHAGENOME_REGULATORY`, `EQTL_COLOC_PP4`, `SC_EQTL_SMR`, `PQTL_MR`, `LAVA_PTSD_SPECIFIC`, `MVMR_MDD_SUPPORTIVE`, `CASE_CONTROL_DEG`, `FUNCTIONAL_PERTURBATION`). Reserve **`SETTLED`** strictly for concordant **MR (with sensitivity) + `coloc`/SMR-HEIDI + orthogonal functional perturbation**. All other targets remain **`HYPOTHESIS`** → ranked for **dual-polarity assays** within explicit CRO budget caps.

### 3.3 Adult-Circuit & Developmental-Timing Gate (*Before* Chemistry Spend)
1. **Developmental timing:** Audit fetal vs. adolescent vs. adult brain expression & QTL activity (BrainSpan / PsychENCODE / GTEx) to flag fetal-only developmental genes.
2. **Adult CNS expression threshold:** Median `TPM >= 1.0` (GTEx v8/v10) in at least one PTSD-relevant adult brain region (Amygdala, Anterior cingulate cortex BA24, Frontal cortex BA9, Hippocampus) or confirmed adult single-nucleus expression.
3. **Human/circuit perturbation evidence:** Audit gnomAD/UKB rare adult-onset LoF phenotypes, drug-target MR, and adult fear-extinction / circuit-perturbation literature.

### 3.4 Scored 3-Bucket Target Rubric (Countering Annotation Circularity)
- **Bucket 1 — `RULED_OUT_BIOLOGY_OR_LD`:** Extended-MHC/LD hitchhikers without independent fine-mapping (`BTN2A1`, `BTN3A3`), core essential housekeeping / spliceosomal / ribosomal / rRNA / chaperone complexes (`LSM4` [Tier-1 — explicitly illustrating GWAS tier ≠ tractability], `UTP6`, `DIMT1`, `PFDN1`, `MAPRE3`, `RBM5`), or peripheral-only non-CNS metabolic targets (`KHK` unless CNS causal evidence emerges).
- **Bucket 2 — `EVIDENCE_PENDING`:** Biologically plausible CNS genes (including under-annotated dark targets and `TIER_B_BOLTZ_GAP` candidates) lacking current QTL colocalization, adult-circuit proof, or experimental structures — preserved for AlphaGenome, developmental timing, and Phase-2 functional genomics.
- **Bucket 3 — `BAKEOFF_ELIGIBLE` (Scored 0–100 across 5 pre-registered axes):**
  1. Fine-mapped genetic causality & LAVA/MVMR PTSD specificity (`30` pts)
  2. Adult-circuit & developmental reversibility (`25` pts)
  3. Directional clarity or clean dual-polarity testability (`15` pts)
  4. Structural & pocket readiness (`15` pts)
  5. Quote-verified assayability & CNS paralog counter-screen feasibility (`15` pts)

---

## 4. Computational Physics Pipeline (Triage, Uncertainty & Controls — NOT Functional Proof)
- **Strict boundary:** Docking, Boltz-2 co-folding, and MD are **pose/stability triage ONLY — strictly non-predictive of functional polarity (PAM vs. NAM or kinase activation vs. inhibition)**. The wet-lab functional assay (§6) is the functional decision gate.
- **Structure & pocket quality gate (replaces raw `<= 3.2 Å` cutoff):** Specify PDB/cryo-EM source, conformational state (active/inactive, holo/apo, metal/cofactor coordination), local binding-site resolution/density fit (complete pocket side-chains, no unresolved active-site loops), and cavity druggability. Unvalidated AlphaFold metal/IP active sites (`IP6K1`) fail structural readiness unless backed by an experimental structure or validated `IP6K2`-template model.
- **Gate-1 (GNINA CUDA docking + orthogonal scoring cross-check):**
  - Pair GNINA `CNNaffinity` with at least one **orthogonal scoring function** (e.g., Vina/smina empirical score / conformational ensemble) with uncertainty intervals as a **scientific-validity check**.
  - *Known-ligand targets:* Require DUD-E/DEKOIS property-matched decoys + PAINS/aggregator filtering; **go/no-go cutoff: `ROC-AUC >= 0.75` AND (`EF1% >= 5.0` OR `EF10% >= 3.0`)**. Failing targets halt before virtual screening and loop back to pocket/state re-curation.
  - *Ligand-less dark targets (explicit fallback):* Cross-target CNS decoy background Z-score (rejects frequent-flyers) + Boltz-2 negative-control separation + orthogonal scoring consensus + cavity druggability.
- **Gate-2 (Boltz-2 co-folding + mandatory negative controls + MMFF94s strain):** Run **≥ 5 property-matched known non-binders / shuffled-ligand negative controls per target** to calibrate Boltz-2's false-positive `ipTM` floor before trusting any candidate `ipTM`.
- **Gate-3 (Explicit-solvent MD — capped & properly equilibrated):** **No 10 ns toy MD.** Run **≥ 100 ns × ≥ 3 replicas** (POPC lipid bilayer for GPCRs; aqueous for soluble enzymes) strictly as a pose-stability filter, capped at **≤ 5–8 candidates/target** (~`\$75–\$150`/target compute ceiling). Reserve **RBFE/FEP** strictly for a short, pocket-validated congeneric series *after* an experimentally confirmed active exists.
- **Gate-4 (Broadened paralog & CNS/cardiac counter-screens):** CNS paralogs (**`GRM4` and `GRM7`** for `GRM8`, dropping retinal `GRM6`; closest CNS paralogs + kinome panel for kinases) + broadened safety panel (**Nav1.5, Cav1.2, hERG**, **5-HT2B, D2, H1, M1, α1A**, 6-param CNS-MPO with real pKa, PAINS/aggregator checks).
- **Repurposing screen framing:** `CNS_REPURPOSING_LIBRARY_V1` (`1,054` approved CNS drugs) is framed explicitly as **pipeline validation + fast (`~\$2–\$5`/target) repurposing check** (expected selective hit rate ~0–5%; an honest null does NOT falsify the target). When advancing to wet lab, include a blinded **top/mid/bottom docking-ranked calibration sample** where feasible to empirically test docking predictiveness.

---

## 5. Balanced Flagship Slate (No Pre-Locked Exceptions)
- **Track A — Drugged PTSD Genes (Systematic Trial Autopsy & Prospective Trial Forecasting):**
  - Primary: **`CRHR1`** (CRF1 antagonist *class* autopsy: **verucerfont [GSK561679]** incl. Dunlop 2017 women-with-PTSD null + **pexacerfont [BMS-562086]**), **`PDE4B`**, **`GABBR1`**; secondary: `GRIA1`, `CACNA2D2`; deprioritize `CACNA1E`.
  - Pre-specified search (ClinicalTrials.gov v2, Europe PMC OA, FDA NDA reviews), Phase 2/3 PTSD RCT inclusion, structured bias & failure taxonomy (PET target engagement, BBB, sex/biomarker stratification, placebo response, tolerability).
  - FAERS outputs strictly labeled as **spontaneous-report disproportionality flags** (disclosing single-drug-only `openfda_faers_pt_count` / unverified `ssri_prazosin_ddi_risk` gap until patched).
- **Track B — Undrugged Bake-Off (`GRM8` Un-Locked & Scored Equally):**
  - Evaluate **`GRM8`**, **`SNRK`**, **`TAOK3`**, **`SRPK2`**, **`IP6K1`** (gated on structural readiness), PLUS top 2–3 CNS targets surfaced by the full 129-gene `ST12`/`ST19`/`ST26`/AlphaGenome/developmental-timing screen on the exact same 0–100 rubric. **`PEBP1` archived** out of flagship track.
  - **Exploratory Tier-B / Non-Classical Modality Reserve (1 slot):** Analysis/partner-pitch slot (zero premature chemistry burn) for the highest-scoring adult-circuit-reversible `TIER_B_BOLTZ_GAP` target meriting PROTAC/molecular glue/ASO/regulatory approaches.
  - **Null-bakeoff contingency:** If zero candidates cross the top threshold, publish the honest null without post-hoc threshold relaxation, route candidates to `EVIDENCE_PENDING`, and focus on genetics/developmental dissection + Track A prospective predictions.

---

## 6. Quantitative Wet-Lab Validation Bar, Assay Specs & Honest Budget
- Dossiers ship as `COMPUTATIONAL_HYPOTHESIS`. Promotion to `ASSAY_VALIDATED` requires:
  - **Assay design:** Gi-appropriate readout for mGluR8 (**forskolin-stimulated cAMP inhibition**, or **GIRK / IP-one / TGFα-shedding**, explicit PAM vs. NAM windows), blinded compounds, `n >= 3` independent replicates, positive/negative reference controls **strictly disjoint from hidden Gate-0 computational controls**, **`Z' >= 0.5`**, S/B `>= 3×`.
  - **Hit confirmation & orthogonal gate:** Dose-response potency (`EC50`/`IC50 <= 1 µM` lead-like or `<= 10 µM` repurposing/tool starting point, Hill slope `0.7–1.5`), **mandatory orthogonal confirmation** (SPR/NanoDSF binding or second functional readout; biochemical + cellular engagement for kinases), and **`>= 10×` CNS paralog selectivity** (`GRM4`/`GRM7` or closest kinase paralogs) with detergent/aggregation controls.
  - **Quantified kill criteria:** Fail `Z'`, fail orthogonal confirmation, show aggregation/PAINS, or `< 3×` paralog selectivity without SAR vector → publicly log `FAIL` and update Brier score.
- **Quote-verified CRO budget:** Obtain real quotes (Eurofins / DiscoverX / Reaction Biology) upfront — distinguishing primary single-concentration screening (`~\$3k–\$6k`/target) from full blinded dual-polarity dose-response + paralog + orthogonal confirmation (`~\$10k–\$25k`/target). All wet-lab spend and production writes remain behind Stephen's explicit approval.

---

## 7. Phased 90-Day Plan (Phase 1) & Partner-Lab Horizon (Phase 2)

- **Stage 1 — Weeks 1–4 (Epistemic Engine & Integrity Gate):**
  1. Build **Signed Public Prediction Ledger** on `crosscheck_core` with all 4 anti-gaming controls (universe, per-class `BSS`, no selective resolution, pre-committed resolution rules).
  2. Pre-register and run **strictly pre-cutoff Freeze-2 (`2019-10-08`) → Freeze-3 (`ST6`/`ST7`) genetics retrodiction** (zero LLM recall, zero AlphaGenome/post-cutoff models). **GATE:** verify leakage-clean retrodiction completes before making forward-calibration claims.
  3. Close the single remaining infra integrity gap (**server-side spot re-dock / orthogonal scoring check**) + flag/patch FAERS two-drug DDI gap.
- **Stage 2 — Weeks 4–8 (Biological Triage & Track A Autopsy):**
  1. Parse `ST12`, `ST18`, `ST19`, `ST26` from pinned `MOESM4_ESM.xlsx`; run **AlphaGenome** (under all 5 §3.2 guardrails) + **GTEx/BrainSpan developmental timing** + **LAVA (`ST26`) + MVMR-MDD (reporting conditional F-stats)** across the 129 genes.
  2. Score all eligible targets on the 0–100 rubric (`RULED_OUT` / `EVIDENCE_PENDING` / `BAKEOFF_ELIGIBLE`, with `GRM8` un-locked); lock ≤ 3 bake-off winners + 1 exploratory Tier-B slot.
  3. Deliver Track A **`CRHR1` CRF1-class trial autopsy** and register prospective predictions for ongoing ClinicalTrials.gov PTSD trials.
  4. Calibrate agent error rate on `n >= 15–20` human-expert gold sample (with 95% Wilson CI).
- **Stage 3 — Weeks 8–12 (Decoy-Controlled Triage, CRO Quotes & Public Release):**
  1. Curate pockets, DUD-E decoys, and **Boltz-2 negative controls** for ≤ 3 winners; run decoy-controlled repurposing pipeline validation (Branch 1 / Branch 2 honest null; MD only if hits clear all gates, capped at ≤ 5–8 ligands/target).
  2. Register first **prospective signed forward predictions** in the Prediction Ledger and obtain real CRO quotes + blinded assay/orthogonal-confirmation specs.
  3. Publish **Retrodiction Benchmark + First Status-Labeled Dossiers (`COMPUTATIONAL_HYPOTHESIS`)** with plain-language summaries; recruit external clinician, lived-experience advisor, and academic PTSD wet-lab partner.
- **Phase 2 — Partner-Lab Funded Horizon (Months 4–18+):** Focused **15–25 gene pooled CRISPRi/a (Perturb-seq)** in human iPSC neurons/glia/interneurons under glucocorticoid/activity paradigms (pre-registered predictions scored in ledger before sequencing); funded CRO primary + orthogonal confirmation; exploratory non-classical modality arm; conditional multi-ancestry/MVP replication and clinical experimental-medicine collaboration.

---

## Appendix A — Engineering & Security Governance Summary
- RFC 8785 JCS canonical JSON, RFC 8032 Ed25519 commit-reveal signing, hash-chained `audit_log.jsonl`, `0` numeric leaks on public `board.json` (`score_withheld: true` verified live), hidden Gate-0 controls strictly disjoint from public benchmarks.
- Hardened digest-pinned RunPod CUDA worker (`runpod_gpu_worker.py` commit `9b1a704`), hash-pinned wheels (`rdkit==2026.9.2` `--no-deps` requiring base-image `numpy` + `Pillow`), GNINA `v1.3.3` SHA-256 verification, scrubbed subprocess env, zero SSH/ports/volumes, hard wall-clock abort under lease TTL.
- Honest quorum boundary: same-operator runs remain `PROBATION` (`100` milli, `NO_QUORUM`); deterministic GNINA `rescore` proves pipeline determinism only; server-side spot re-dock / orthogonal rescoring closes compute-trust gap.
