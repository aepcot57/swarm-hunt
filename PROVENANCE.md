# Swarm Hunt — Data Provenance & Licence Decision Record

## Licence Decision Record (2026-12-09)

- **Decision date:** 2026-12-09
- **Issue:** Broad DepMap / Project Score `isEssential` (25Q2+ terms: Non-Commercial research only; excludes commercial product incorporation and external AI/ML training) conflicted with publishing combined Swarm Hunt board artifacts under **CC BY-SA 4.0** (required by ChEMBL **CC BY-SA 3.0** ShareAlike, which prohibits adding Non-Commercial restrictions).
- **Option chosen:** **Option 2 — Drop Broad DepMap `isEssential` completely.**
- **Implementation:**
  1. Removed `isEssential` from the Open Targets GraphQL query in `src/swarm_hunt/sources.py` (`open_targets_qualification`, cache bumped to `opentargets_qual_v3`).
  2. Replaced `TIER_C_ESSENTIAL_LIABILITY` and red-team `essentiality_liability` with **CC0 gnomAD v4 LOF constraint (`LOEUF < 0.35`) paired with CC BY 4.0 IMPC/MGI mouse developmental lethality** (`TIER_C_CONSTRAINT_LIABILITY` and `constraint_lethality_liability`).
  3. Rebuilt `arenas/ptsd_2024/undrugged_triage.json`, `arenas/ptsd_2024/pilot_targets/index.json`, `arenas/ptsd_2024/tribunal_queue.json`, and `site/data/board.json` with zero DepMap fields or routing flags.
- **Resulting output licence:** All Swarm Hunt derived board outputs (`arenas/`, `site/data/`) are cleanly licensed under **CC BY-SA 4.0** with **zero Non-Commercial restriction**. Source code (`src/`, `gpu_worker/`, `site/*.html|css|js`, `tests/`) remains **MIT**.

---

## Pinned Signed Direction-of-Effect Provenance (`arenas/ptsd_2024/direction_evidence.json`)

- **Primary source:** Nievergelt et al., *Nature Genetics* 56:792–808 (2024), `DOI: 10.1038/s41588-024-01707-9` — Supplementary Tables 1–31 workbook `41588_2024_1707_MOESM4_ESM.xlsx` (US Government work; Public Domain in the US). No Psychiatric Genomics Consortium (PGC) GWAS summary statistics are hosted or redistributed.
- **File SHA-256:** `028bffae8a8d3f7a33ab87f340f34c5541577db321bfd22e6cd821d2b90cbdf3`
- **Parsed tables & published Bonferroni + HEIDI thresholds:**
  - `nievergelt2024_st16_brain_twas` (Sheet `ST16`, Brain tissue TWAS): column `Z score`, `p-valuea < 3.35e-6` (Bonferroni for 14,935 genes tested).
  - `nievergelt2024_st17_brain_eqtl_smr` (Sheet `ST17`, Brain eQTL SMR): column `Beta SMR` (`Beta GWAS / Beta eQTL`), `p-value SMRb < 5.55e-6` (Bonferroni for 9,003 genes) AND `p-value HEIDI >= 0.05`.
  - `nievergelt2024_st20_blood_pqtl_smr` (Sheet `ST20`, Blood pQTL SMR): column `Beta SMR` (`Beta GWAS / Beta pQTL`), `p-value SMRb < 3.42e-5` (Bonferroni for 1,463 genes) AND `p-value HEIDI >= 0.05`.
- **Harmonized sign convention:** `+1` (`up`) = higher predicted expression/protein level → higher PTSD risk; `-1` (`down`) = higher predicted expression/protein level → lower PTSD risk.
- **Non-directional supporting modalities:** `mousePhenotypes`, GTEx `baselineExpression`, and Europe PMC mentions are tagged `"directional": false` and NEVER ground `up`/`down` direction verdicts. Genes without unambiguous signed rows in `direction_evidence.json` (~109 of 129 genes) remain `"unresolved"`.

---

## Upstream Open Data Sources & Licences

| Source | Licence | Usage & Required Notices |
|---|---|---|
| Nievergelt et al. (2024) Supp Data 4 (`MOESM8_ESM.xlsx`) & Supp Tables (`MOESM4_ESM.xlsx`) | US Government work (Public Domain in US) | Tier-1/Tier-2 PTSD gene set (129 genes) and signed ST16/ST17/ST20 TWAS/SMR effects. **PGC GWAS summary statistics are NOT hosted.** |
| ChEMBL (`ChEMBL_37`) | CC BY-SA 3.0 | Drug-target mechanisms, phases, withdrawal flags, SMILES. Derived Swarm Hunt outputs are published under **CC BY-SA 4.0** to satisfy ShareAlike. |
| Open Targets Platform (`26.09`) | CC0 1.0 (OT-produced fields) | Target resolution, tractability, homologues, safety liabilities, expression & constraint APIs. Broad DepMap `isEssential` is NOT queried or stored. |
| gnomAD v4 (via Open Targets) | CC0 1.0 | Loss-of-function constraint (`LOEUF = oeUpper`). |
| IMPC / MGI (via Open Targets) | CC BY 4.0 | Mouse knockout behavior & developmental lethality flags. |
| GTEx Portal (`dbGaP phs000424`, via Open Targets) | GTEx Open Access Summary Data | Adult human brain baseline TPM summaries. |
| AlphaFold Protein Structure DB v6 | CC BY 4.0 | Summary pLDDT, domain coverage, and reference coordinates. |
| UniProtKB | CC BY 4.0 | Canonical protein sequences, domains, and transmembrane boundaries. |
| RCSB PDB | CC0 1.0 | Experimental PDB IDs and structure counts. |
| B3DB (Meng et al., *Sci Data* 2021) | CC0 1.0 | Empirical BBB+/BBB- classifications (inter-source conflicts flagged). |
| ClinicalTrials.gov API v2 | US Government Public Domain | **Notice:** Data shown were modified/derived from ClinicalTrials.gov (dated snapshot). |
| openFDA Drug Labels & FAERS | CC0 1.0 | **Notice:** Not for clinical decision-making; FAERS spontaneous reports do not establish causation. Exact MedDRA PT allowlists split psychiatric vs cardiac signals; both `generic_name` and `medicinalproduct` are queried. |
| Europe PMC Open Access Subset | Filtered strictly to CC0, CC BY, CC BY-SA | Articles with CC BY-NC, CC BY-ND, or unknown licence are rejected prior to quote verification or redistribution. |

---

## HTTP Transport & Reverse-Proxy Notes (`NB-D`)

- `swarm_hunt serve` sends `Connection: close` on `/api/v1/*` JSON responses on the local server hop (`127.0.0.1:8787`) so local HTTP/1.1 keep-alive connections do not stall waiting for idle socket timeouts.
- Per RFC 9110 §7.6.1, `Connection` is a hop-by-hop header: reverse proxies such as Tailscale Funnel strip or rewrite `Connection` on the external HTTPS/HTTP2 client hop while honoring it on the local loopback hop to `127.0.0.1:8787`.
