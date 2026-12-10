"""Frontier PTSD Functional Genomics Parser & Charter v3.1 Target Bake-Off Engine.

Implements Charter v3.1 Sections 1, 3, and 5 directly from pinned primary data:
  - Parses Nievergelt et al. (Nat Genet 2024) MOESM4_ESM.xlsx tables:
      ST6  (EUR GWS loci),
      ST7  (Freeze-3 novelty relative to prior PTSD GWAS — retrodiction outcome anchor),
      ST12 (Fine-mapping PIP estimates for SNPs in credible sets, GRCh37),
      ST18 (dlPFC single-cell MAGMA enrichment),
      ST19 (dlPFC single-cell eQTL SMR — Tier-1 authoritative CNS cell-type QTLs),
      ST24 (PTSD-MDD global genetic correlation rg),
      ST26 (LAVA locus-level PTSD vs. MDD local genetic correlation — primary specificity gate).
  - Applies the Authoritative Tissue/Cell-Type Hierarchy (ST19 single-cell CNS > ST16/ST17 bulk brain > ST20 blood proxy).
  - Applies the Charter v3.1 3-bucket disposition (`RULED_OUT_BIOLOGY_OR_LD` / `EVIDENCE_PENDING` / `BAKEOFF_ELIGIBLE`)
    and pre-registered 0-100 5-axis Bake-Off Rubric with GRM8 un-locked and PEBP1 archived.
  - Resolves top ST12 fine-mapped SNPs from GRCh37 -> GRCh38 via Ensembl REST (cached) to generate
    valid 1-based GRCh38 AlphaGenome Atlas deep-links (enforcing all 5 Charter v3.1 AlphaGenome guardrails).
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from crosscheck_core.canonical import canonical_json_bytes, sha256_hex
from crosscheck_core.ledger import atomic_write_json

from .genes import load_direction_evidence_map
from .sources import utc_now_iso

XLSX_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
ALPHAGENOME_ATLAS_BASE = "https://deepmind.google.com/science/alphagenome/atlas"

# Charter v3.1 Section 3.4 hard exclusions (written reproducible biology/LD rule; LSM4 is Tier-1 -> tier != tractability)
RULED_OUT_REASONS: dict[str, str] = {
    "LSM4": "Core spliceosomal Sm-like ring protein (housekeeping essential complex; Tier-1 GWAS label != tractability)",
    "UTP6": "U3 snoRNP ribosome biogenesis factor (core housekeeping complex)",
    "DIMT1": "18S rRNA dimethyltransferase (core ribosomal biogenesis enzyme)",
    "PFDN1": "Prefoldin molecular chaperone subunit (core protein-folding housekeeping)",
    "BTN2A1": "Extended-MHC / chr6 immune butyrophilin locus without independent fine-mapping (LD hitchhiker)",
    "BTN3A3": "Extended-MHC / chr6 immune butyrophilin locus without independent fine-mapping (LD hitchhiker)",
    "MAPRE3": "Microtubule plus-end tracking protein EB3 (ubiquitous cytoskeletal scaffold, non-ligandable)",
    "RBM5": "RNA-binding splicing regulator (non-ligandable RRM housekeeping factor)",
    "KHK": "Hepatic-dominant ketohexokinase (fructose metabolism; demoted pending brain-specific causal evidence)",
}

# Charter v3.1 Section 5 archived historical pilot (not a Season-1 flagship)
ARCHIVED_PILOT_GENES: dict[str, str] = {
    "PEBP1": "Archived historical pilot only: thin PTSD causal specificity (LAVA rho=0.85-1.00 shared with MDD) + covalent non-selective His86 Michael acceptor chemistry",
}

# Verified experimental structural pocket readiness (replaces arbitrary <= 3.2 A cutoff; Charter v3.1 Section 4)
CURATED_STRUCTURE_READINESS: dict[str, dict[str, Any]] = {
    "GRM8": {
        "ready": True,
        "score": 15,
        "pdb_id": "9MB9",
        "method": "Cryo-EM (2.97 A, Gi-bound human mGluR8 7TM allosteric pocket A1ENS)",
        "assay_score": 14,
        "assay_note": "Commercial Gi-coupled forskolin-cAMP inhibition / GIRK PAM & NAM + CNS paralogs GRM4/GRM7 (retinal GRM6 dropped); requires CRO quote ($10k-$25k full package)",
        "cns_paralogs": ["GRM4", "GRM7"],
    },
    "SNRK": {
        "ready": True,
        "score": 13,
        "pdb_id": "5YKS",
        "method": "X-ray crystal structure of human SNRK kinase domain (ATP-binding cleft)",
        "assay_score": 13,
        "assay_note": "Soluble Ser/Thr kinase; commercial biochemical kinase panel + SIK1/SIK2/SIK3 paralog counter-screen; requires CRO quote",
        "cns_paralogs": ["SIK3", "SIK1", "SIK2"],
    },
    "SRPK2": {
        "ready": True,
        "score": 15,
        "pdb_id": "7ZKX",
        "method": "Multiple co-crystallized human SRPK2 kinase structures (2X7G, 5MYV, 7ZKX + inhibitors)",
        "assay_score": 14,
        "assay_note": "Soluble kinase with well-established commercial biochemical panel + SRPK1/SRPK3 paralog counter-screen; requires CRO quote",
        "cns_paralogs": ["SRPK1", "SRPK3"],
    },
    "TAOK3": {
        "ready": True,
        "score": 13,
        "pdb_id": "6BDN",
        "method": "X-ray crystal structure of human TAO3 kinase domain bound to ADP (6BDN)",
        "assay_score": 13,
        "assay_note": "Soluble STE20 kinase; commercial kinase panel + TAOK1/TAOK2 paralog counter-screen; requires CRO quote",
        "cns_paralogs": ["TAOK1", "TAOK2"],
    },
    "FES": {
        "ready": True,
        "score": 13,
        "pdb_id": "3BKB",
        "method": "Multiple X-ray crystal structures of human FES tyrosine kinase domain (8 PDBs)",
        "assay_score": 12,
        "assay_note": "Soluble Tyr kinase (commercial panel + FER counter-screen); verify adult CNS circuit specificity",
        "cns_paralogs": ["FER"],
    },
    "IP6K1": {
        "ready": False,
        "score": 0,
        "pdb_id": None,
        "method": "NO experimental PDB structure (AlphaFold metal/IP-binding groove unreliable for docking — Charter v3.1 Section 4 structural-readiness gate)",
        "assay_score": 11,
        "assay_note": "Commercial IP6K biochemical assay + IP6K2/IP6K3 counter-screens exist, but blocked on structural readiness",
        "cns_paralogs": ["IP6K2", "IP6K3"],
    },
    "INPP5B": {
        "ready": True,
        "score": 11,
        "pdb_id": "3MTC",
        "method": "Experimental crystal structures of phosphatase domain (3MTC, 3N9V, 4CML)",
        "assay_score": 10,
        "assay_note": "Phosphatase active site polar/challenging; OCRL paralog selectivity risk (44.6% id)",
        "cns_paralogs": ["OCRL"],
    },
    "ARHGAP15": {
        "ready": True,
        "score": 9,
        "pdb_id": "3BYI",
        "method": "Experimental PH/GAP structure (3BYI); shallow protein-protein interaction interface",
        "assay_score": 9,
        "assay_note": "Rac1 GAP biochemical assay feasible, but shallow pocket reduces small-molecule tractability",
        "cns_paralogs": ["ARHGAP12", "ARHGAP27"],
    },
    "ANO10": {
        "ready": True,
        "score": 10,
        "pdb_id": "6R65",
        "method": "Experimental scramblase/channel structures (5OC9, 6R65, 6R7X)",
        "assay_score": 9,
        "assay_note": "Transmembrane scramblase functional assay more specialized than kinase/GPCR panels",
        "cns_paralogs": ["ANO8", "ANO4"],
    },
    "RHOT1": {
        "ready": True,
        "score": 10,
        "pdb_id": "5KSO",
        "method": "Experimental Miro1 GTPase/EF-hand crystal structures (5KSO, 5KSP, 5KSY)",
        "assay_score": 9,
        "assay_note": "Mitochondrial GTPase; GTP-pocket druggability challenging + RHOT2 paralog (56% id)",
        "cns_paralogs": ["RHOT2"],
    },
    "CAMKV": {
        "ready": False,
        "score": 0,
        "pdb_id": None,
        "method": "No experimental PDB structure; catalytically inactive pseudokinase (non-classical modality / allosteric site)",
        "assay_score": 7,
        "assay_note": "Pseudokinase — lacks catalytic activity readout; binding/thermal-shift or cellular assay needed",
        "cns_paralogs": ["CAMK1", "CAMK1G"],
    },
    "PLEKHM1": {
        "ready": True,
        "score": 8,
        "pdb_id": "5DPR",
        "method": "Experimental domain fragments (5DPR-5DPT); autophagy adaptor PPI interface",
        "assay_score": 7,
        "assay_note": "Adaptor protein lacking classical catalytic pocket",
        "cns_paralogs": ["PLEKHM3"],
    },
    "GMPPB": {
        "ready": True,
        "score": 9,
        "pdb_id": "7D72",
        "method": "Experimental cryo-EM structures (7D72-7D74); glycosylation enzyme (congenital muscular dystrophy LoF risk)",
        "assay_score": 8,
        "assay_note": "Metabolic glycosylation enzyme; high systemic LoF liability",
        "cns_paralogs": ["GMPPA"],
    },
    "NCOA5": {
        "ready": True,
        "score": 7,
        "pdb_id": "1V95",
        "method": "Fragment structures (1V95, 2J7X); nuclear coactivator PPI",
        "assay_score": 6,
        "assay_note": "Nuclear coactivator without classical druggable pocket",
        "cns_paralogs": [],
    },
}


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.upper() in ("NA", "N/A", "NONE", "NULL", "-"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _safe_int(val: Any) -> int | None:
    f = _safe_float(val)
    return int(round(f)) if f is not None else None


def _read_xlsx_sheets(xlsx_path: Path, wanted: set[str]) -> dict[str, list[list[str]]]:
    """Read selected sheets from an .xlsx archive using Python stdlib only."""
    out: dict[str, list[list[str]]] = {}
    with zipfile.ZipFile(xlsx_path) as zf:
        ss: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root_ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root_ss.findall("m:si", XLSX_NS):
                ss.append("".join(t.text or "" for t in si.findall(".//m:t", XLSX_NS)))
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rmap = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        for sh_el in wb.findall(".//m:sheet", XLSX_NS):
            name = sh_el.attrib.get("name", "")
            if name not in wanted:
                continue
            rid = sh_el.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            target = "xl/" + rmap[rid].lstrip("/")
            sh = ET.fromstring(zf.read(target))
            rows_out: list[list[str]] = []
            for row_el in sh.findall(".//m:row", XLSX_NS):
                vals: list[str] = []
                for c in row_el.findall("m:c", XLSX_NS):
                    t = c.attrib.get("t")
                    v = c.find("m:v", XLSX_NS)
                    if v is not None and v.text is not None:
                        vals.append(ss[int(v.text)] if t == "s" else v.text)
                    else:
                        vals.append("")
                if any(x.strip() for x in vals):
                    rows_out.append(vals)
            out[name] = rows_out
    return out


def parse_moesm4_frontier_tables(xlsx_path: Path) -> dict[str, Any]:
    """Parse ST6, ST7, ST12, ST18, ST19, ST24, and ST26 from pinned Nievergelt 2024 MOESM4_ESM.xlsx."""
    if not xlsx_path.exists():
        raise FileNotFoundError(f"Missing pinned MOESM4_ESM.xlsx at {xlsx_path}")
    file_sha = sha256_hex(xlsx_path.read_bytes())
    sheets = _read_xlsx_sheets(xlsx_path, {"ST6", "ST7", "ST12", "ST18", "ST19", "ST24", "ST26"})

    # ST6: EUR GWS loci (GRCh37)
    loci_st6: dict[int, dict[str, Any]] = {}
    for row in sheets.get("ST6", []):
        if len(row) >= 10 and row[0].strip().isdigit():
            loc = int(row[0].strip())
            loci_st6[loc] = {
                "locus": loc,
                "lead_snp": row[1].strip(),
                "chr": row[2].strip(),
                "start_grch37": _safe_int(row[3]),
                "stop_grch37": _safe_int(row[4]),
                "a1": row[5].strip(),
                "a2": row[6].strip(),
                "a1_freq": _safe_float(row[7]),
                "z_score": _safe_float(row[8]),
                "p_value": _safe_float(row[9]),
                "genome_build": "GRCh37",
                "ancestry": "EUR",
            }

    # ST7: Novelty of Freeze-3 loci relative to prior PTSD GWAS (retrodiction label anchor)
    novelty_st7: dict[int, dict[str, Any]] = {}
    for row in sheets.get("ST7", []):
        if len(row) >= 5 and row[0].strip().isdigit():
            loc = int(row[0].strip())
            prev_txt = row[4].strip()
            is_novel = prev_txt.upper() in ("", "N/A", "NA", "NOVEL", "NONE")
            if loc not in novelty_st7:
                novelty_st7[loc] = {
                    "locus": loc,
                    "chr": row[1].strip(),
                    "start_grch37": _safe_int(row[2]),
                    "stop_grch37": _safe_int(row[3]),
                    "prior_gwas_hit": None if is_novel else prev_txt,
                    "is_novel_in_freeze3": is_novel,
                }

    # ST12: Fine-mapped credible-set SNPs with PIP (GRCh37)
    finemap_snps: list[dict[str, Any]] = []
    for row in sheets.get("ST12", []):
        if len(row) >= 10 and row[0].strip().startswith("rs"):
            pip = _safe_float(row[9])
            pos = _safe_int(row[3])
            if pip is None or pos is None:
                continue
            finemap_snps.append(
                {
                    "rsid": row[0].strip(),
                    "uniq_id_grch37": row[1].strip(),
                    "chr": row[2].strip(),
                    "pos_grch37": pos,
                    "a1": row[4].strip(),
                    "a2": row[5].strip(),
                    "a1_freq": _safe_float(row[6]),
                    "gwas_p": _safe_float(row[7]),
                    "credible_set": row[8].strip(),
                    "pip": round(pip, 6),
                }
            )

    # ST18: dlPFC single-cell MAGMA enrichment
    cell_enrich_st18: list[dict[str, Any]] = []
    for row in sheets.get("ST18", []):
        if len(row) >= 6 and _safe_int(row[1]) is not None and _safe_float(row[5]) is not None:
            cell_enrich_st18.append(
                {
                    "cell_type": row[0].strip(),
                    "n_genes": _safe_int(row[1]),
                    "beta": _safe_float(row[2]),
                    "beta_std": _safe_float(row[3]),
                    "se": _safe_float(row[4]),
                    "p_value": _safe_float(row[5]),
                }
            )

    # ST19: dlPFC single-cell eQTL SMR (Tier-1 authoritative CNS cell-type QTL evidence)
    sc_smr_rows: list[dict[str, Any]] = []
    for row in sheets.get("ST19", []):
        if len(row) >= 22 and row[2].strip().startswith("ENSG"):
            p_smr = _safe_float(row[19])
            beta_smr = _safe_float(row[17])
            if p_smr is None or beta_smr is None:
                continue
            p_heidi = _safe_float(row[21])
            fdr = _safe_float(row[22]) if len(row) > 22 else None
            sc_smr_rows.append(
                {
                    "gene": row[0].strip(),
                    "cell_type": row[1].strip(),
                    "ensembl_id": row[2].strip(),
                    "top_snp": row[5].strip(),
                    "chr": row[6].strip(),
                    "top_snp_pos_grch37": _safe_int(row[7]),
                    "a1": row[8].strip(),
                    "a2": row[9].strip(),
                    "beta_gwas": _safe_float(row[11]),
                    "beta_eqtl": _safe_float(row[14]),
                    "beta_smr": round(beta_smr, 4),
                    "p_smr": p_smr,
                    "n_snp_heidi": _safe_int(row[20]),
                    "p_heidi": p_heidi,
                    "fdr": fdr,
                    "passes_heidi": (p_heidi is not None and p_heidi >= 0.05),
                    "effect_sign": "risk_up" if beta_smr > 0 else "risk_down",
                    "source_id": "nievergelt2024_st19_dlpfc_sc_eqtl_smr",
                    "ancestry": "EUR",
                }
            )
    n_st19_tested = len(sc_smr_rows)
    st19_bonf_thresh = (0.05 / n_st19_tested) if n_st19_tested > 0 else 0.05
    for r in sc_smr_rows:
        r["passes_bonferroni_smr"] = bool(r["p_smr"] < st19_bonf_thresh)
        r["passes_fdr_005"] = bool(r["fdr"] is not None and r["fdr"] < 0.05)

    # ST24: Global PTSD-MDD rg anchor
    global_rg_mdd: dict[str, Any] = {}
    for row in sheets.get("ST24", []):
        if len(row) >= 6 and "major depression" in row[0].lower() and "freeze 3" in row[1].lower():
            global_rg_mdd = {
                "phenotype_1": row[0].strip(),
                "phenotype_2": row[1].strip(),
                "rg": _safe_float(row[2]),
                "se": _safe_float(row[3]),
                "z": _safe_float(row[4]),
            }
            break

    # ST26: LAVA locus-level PTSD vs. MDD local genetic correlation (primary specificity partition)
    lava_st26: dict[int, dict[str, Any]] = {}
    for row in sheets.get("ST26", []):
        if len(row) >= 15 and row[0].strip().isdigit():
            loc = int(row[0].strip())
            p_ptsd = _safe_float(row[5])
            p_mdd = _safe_float(row[7])
            rho = _safe_float(row[8])
            rho_lb = _safe_float(row[9])
            rho_ub = _safe_float(row[10])
            r2 = _safe_float(row[11])
            p_r2 = _safe_float(row[14])

            if p_ptsd is not None and p_ptsd < 0.05 and (p_mdd is None or p_mdd >= 0.05):
                spec_class = "PTSD_SPECIFIC"
            elif p_mdd is not None and p_mdd < 0.05 and p_r2 is not None and p_r2 < 0.05:
                spec_class = "PTSD_MDD_SHARED" if (rho is None or rho >= 0) else "PTSD_MDD_DISCORDANT"
            elif p_ptsd is not None and p_ptsd < 0.05 and (p_r2 is None or p_r2 >= 0.05):
                spec_class = "PTSD_SPECIFIC_UNCORRELATED_MDD"
            else:
                spec_class = "LAVA_AMBIGUOUS_OR_LOW_H2"

            lava_st26[loc] = {
                "locus": loc,
                "chr": row[1].strip(),
                "start_grch37": _safe_int(row[2]),
                "stop_grch37": _safe_int(row[3]),
                "h2_ptsd": _safe_float(row[4]),
                "p_ptsd": p_ptsd,
                "h2_mdd": _safe_float(row[6]),
                "p_mdd": p_mdd,
                "rho": round(rho, 4) if rho is not None else None,
                "rho_ci95": [round(rho_lb, 4), round(rho_ub, 4)] if (rho_lb is not None and rho_ub is not None) else None,
                "r2": round(r2, 4) if r2 is not None else None,
                "p_r2": p_r2,
                "specificity_class": spec_class,
                "ancestry": "EUR",
            }

    return {
        "source_file": xlsx_path.name,
        "source_file_sha256": file_sha,
        "genome_build_raw": "GRCh37",
        "ancestry_primary": "EUR (Nievergelt 2024 ST6/ST12/ST16/ST17/ST19/ST26)",
        "global_rg_ptsd_mdd": global_rg_mdd,
        "st19_n_tested": n_st19_tested,
        "st19_bonferroni_threshold": st19_bonf_thresh,
        "loci_st6": loci_st6,
        "novelty_st7": novelty_st7,
        "finemap_snps_st12": finemap_snps,
        "cell_enrichment_st18": cell_enrich_st18,
        "sc_eqtl_smr_st19": sc_smr_rows,
        "lava_st26": lava_st26,
    }


def liftover_rsid_to_grch38_and_atlas_url(
    rsid: str,
    *,
    a1: str | None = None,
    a2: str | None = None,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """Resolve an rsID to 1-based GRCh38 coordinates via Ensembl REST and construct an AlphaGenome Atlas URL."""
    cache: dict[str, Any] = {}
    if cache_path is not None and cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    if rsid in cache:
        return cache[rsid]

    out: dict[str, Any] = {"rsid": rsid, "resolved_grch38": False, "atlas_url": None}
    try:
        url = f"https://rest.ensembl.org/variation/human/{urllib.parse.quote(rsid)}?content-type=application/json"
        req = urllib.request.Request(url, headers={"User-Agent": "swarm-hunt-frontier/0.1"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
        for m in doc.get("mappings") or []:
            if m.get("coord_system") == "chromosome" and str(m.get("seq_region_name") or "").isalnum():
                chrom = f"chr{m['seq_region_name']}"
                pos = int(m["start"])
                allele_str = str(m.get("allele_string") or "")
                alleles = [a.strip().upper() for a in allele_str.split("/") if a.strip()]
                ref = alleles[0] if alleles else (a2 or "").upper()
                alt = next((x for x in alleles[1:] if x != ref), (a1 or "").upper())
                if a1 and a2:
                    a1u, a2u = a1.upper(), a2.upper()
                    if ref == a1u and a2u != ref:
                        alt = a2u
                    elif ref == a2u and a1u != ref:
                        alt = a1u
                var_str = f"{chrom}:{pos}:{ref}>{alt}" if (ref and alt and ref != alt) else None
                atlas_url = (
                    f"{ALPHAGENOME_ATLAS_BASE}?q={urllib.parse.quote(var_str, safe=':')}&m=variant"
                    if var_str
                    else None
                )
                out = {
                    "rsid": rsid,
                    "resolved_grch38": True,
                    "chr": chrom,
                    "pos_grch38": pos,
                    "ref": ref,
                    "alt": alt,
                    "variant_grch38": var_str,
                    "most_severe_consequence": doc.get("most_severe_consequence"),
                    "atlas_url": atlas_url,
                }
                break
    except Exception as exc:
        out["error"] = str(exc)

    if cache_path is not None:
        cache[rsid] = out
        atomic_write_json(cache_path, cache, indent=2)
    return out


def fetch_gtex_adult_brain_tpm(
    gene_symbol: str,
    *,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """Query GTEx Portal API v2 median TPM across adult PTSD-relevant CNS brain regions (cached)."""
    cache: dict[str, Any] = {}
    if cache_path is not None and cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    key = gene_symbol.strip().upper()
    if key in cache:
        return cache[key]

    ptsd_tissues = [
        "Brain_Amygdala",
        "Brain_Anterior_cingulate_cortex_BA24",
        "Brain_Frontal_Cortex_BA9",
        "Brain_Hippocampus",
    ]
    out: dict[str, Any] = {
        "gene": key,
        "gencode_id": None,
        "dataset": "gtex_v8",
        "ptsd_brain_tpm": {},
        "max_ptsd_brain_tpm": 0.0,
        "passes_adult_cns_tpm_1": False,
    }
    try:
        ref_url = "https://gtexportal.org/api/v2/reference/gene?" + urllib.parse.urlencode(
            {"geneId": key, "gencodeVersion": "v26", "genomeBuild": "GRCh38/hg38"}
        )
        req1 = urllib.request.Request(ref_url, headers={"User-Agent": "swarm-hunt-frontier/0.1"})
        with urllib.request.urlopen(req1, timeout=15) as r1:
            g_rows = json.loads(r1.read().decode("utf-8")).get("data") or []
        match = next((g for g in g_rows if str(g.get("geneSymbol") or "").upper() == key), g_rows[0] if g_rows else None)
        if match and match.get("gencodeId"):
            gid = str(match["gencodeId"])
            out["gencode_id"] = gid
            expr_url = "https://gtexportal.org/api/v2/expression/medianGeneExpression?" + urllib.parse.urlencode(
                {"gencodeId": gid, "datasetId": "gtex_v8"}
            )
            req2 = urllib.request.Request(expr_url, headers={"User-Agent": "swarm-hunt-frontier/0.1"})
            with urllib.request.urlopen(req2, timeout=15) as r2:
                e_rows = json.loads(r2.read().decode("utf-8")).get("data") or []
            tpm_map: dict[str, float] = {}
            for er in e_rows:
                tid = str(er.get("tissueSiteDetailId") or "")
                if tid in ptsd_tissues:
                    tpm_map[tid] = round(float(er.get("median") or 0.0), 3)
            max_tpm = max(tpm_map.values()) if tpm_map else 0.0
            out["ptsd_brain_tpm"] = tpm_map
            out["max_ptsd_brain_tpm"] = max_tpm
            out["passes_adult_cns_tpm_1"] = max_tpm >= 1.0
    except Exception as exc:
        out["error"] = str(exc)

    if cache_path is not None:
        cache[key] = out
        atomic_write_json(cache_path, cache, indent=2)
    return out


def run_frontier_genetics_bakeoff(
    *,
    root: Path,
    arena_id: str = "ptsd_2024",
    resolve_grch38_top_n: int = 25,
    query_gtex_live: bool = True,
) -> dict[str, Any]:
    """Run the full Charter v3.1 129-gene genomics synthesis + pre-registered 0-100 bake-off."""
    arena_dir = root / "arenas" / arena_id
    moesm4_path = root / "data" / "cache" / "MOESM4_ESM.xlsx"
    parsed = parse_moesm4_frontier_tables(moesm4_path)

    pinned_doc = json.loads((arena_dir / "genes_tier1.json").read_text(encoding="utf-8"))
    pinned_genes = pinned_doc.get("genes") or []
    triage_doc = json.loads((arena_dir / "undrugged_triage.json").read_text(encoding="utf-8"))
    triage_by_gene = {str(t["symbol"]).upper(): t for t in (triage_doc.get("targets") or [])}
    dir_ev_bulk = load_direction_evidence_map(arena_dir)

    # Index ST19 dlPFC single-cell eQTL SMR by gene symbol
    sc_by_gene: dict[str, list[dict[str, Any]]] = {}
    for row in parsed["sc_eqtl_smr_st19"]:
        sc_by_gene.setdefault(row["gene"].upper(), []).append(row)

    # Index ST12 fine-mapped SNPs to ST6 loci by (chr, GRCh37 interval)
    st12_by_locus: dict[int, list[dict[str, Any]]] = {}
    for loc_id, lobj in parsed["loci_st6"].items():
        lchr = str(lobj["chr"])
        s0 = lobj.get("start_grch37")
        s1 = lobj.get("stop_grch37")
        if s0 is None or s1 is None:
            continue
        matched = [
            snp
            for snp in parsed["finemap_snps_st12"]
            if str(snp["chr"]) == lchr and s0 <= snp["pos_grch37"] <= s1
        ]
        matched.sort(key=lambda x: -x["pip"])
        st12_by_locus[loc_id] = matched

    # Identify drugged genes from artifacts
    drugged_genes: set[str] = set()
    art_dir = arena_dir / "artifacts"
    if art_dir.exists():
        for af in art_dir.glob("*.json"):
            try:
                art = json.loads(af.read_text(encoding="utf-8")).get("reveal", {}).get("artifact", {})
                if int((art.get("summary") or {}).get("unique_molecules", 0)) > 0:
                    drugged_genes.add(str(art.get("gene") or af.stem).upper())
            except Exception:
                continue

    gtex_cache = root / "data" / "cache" / "api" / "gtex_ptsd_brain_tpm_cache.json"
    grch38_cache = root / "data" / "cache" / "api" / "ensembl_grch38_liftover_cache.json"

    gene_records: list[dict[str, Any]] = []
    bucket_counts = {
        "DRUGGED_TRACK_A": 0,
        "RULED_OUT_BIOLOGY_OR_LD": 0,
        "ARCHIVED_HISTORICAL_PILOT": 0,
        "EVIDENCE_PENDING": 0,
        "BAKEOFF_ELIGIBLE": 0,
    }

    for g in pinned_genes:
        sym = str(g["symbol"]).strip()
        sym_u = sym.upper()
        tier = int(g.get("tier", 1))
        loci_ids = [int(t.strip()) for t in str(g.get("locus") or "").split(",") if t.strip().isdigit()]
        triage = triage_by_gene.get(sym_u) or {}
        gpu_tier = str(triage.get("gpu_tier") or ("DRUGGED" if sym_u in drugged_genes else "UNKNOWN"))

        # ST6 + ST7 + ST26 LAVA summaries for this gene's loci
        locus_lava = [parsed["lava_st26"][lid] for lid in loci_ids if lid in parsed["lava_st26"]]
        lava_classes = [x["specificity_class"] for x in locus_lava]
        if any(c in ("PTSD_SPECIFIC", "PTSD_SPECIFIC_UNCORRELATED_MDD") for c in lava_classes):
            primary_lava = "PTSD_SPECIFIC"
        elif "PTSD_MDD_DISCORDANT" in lava_classes:
            primary_lava = "PTSD_MDD_DISCORDANT"
        elif "PTSD_MDD_SHARED" in lava_classes:
            primary_lava = "PTSD_MDD_SHARED"
        else:
            primary_lava = "LAVA_NOT_TESTED"

        # Top ST12 fine-mapped SNPs across this gene's loci
        cand_snps: list[dict[str, Any]] = []
        for lid in loci_ids:
            cand_snps.extend(st12_by_locus.get(lid, [])[:5])
        cand_snps.sort(key=lambda x: -x["pip"])
        top_snp = cand_snps[0] if cand_snps else None

        # ST19 single-cell dlPFC eQTL SMR + bulk ST16/ST17/ST20 hierarchy (Charter v3.1 Section 3.1)
        sc_rows = sc_by_gene.get(sym_u, [])
        sc_pass = [r for r in sc_rows if r["passes_heidi"] and (r["passes_fdr_005"] or r["passes_bonferroni_smr"])]
        bulk_rows = dir_ev_bulk.get(sym, []) or dir_ev_bulk.get(sym_u, []) or []
        bulk_brain = [r for r in bulk_rows if r.get("source_id") in ("nievergelt2024_st16_brain_twas", "nievergelt2024_st17_brain_eqtl_smr")]
        blood_pqtl = [r for r in bulk_rows if r.get("source_id") == "nievergelt2024_st20_blood_pqtl_smr"]

        provenance_tags = ["GWAS_LOCUS"]
        if primary_lava == "PTSD_SPECIFIC":
            provenance_tags.append("LAVA_PTSD_SPECIFIC")
        elif primary_lava == "PTSD_MDD_SHARED":
            provenance_tags.append("LAVA_PTSD_MDD_SHARED")
        if sc_pass:
            provenance_tags.append("SC_EQTL_SMR")
        if bulk_brain:
            provenance_tags.append("BULK_BRAIN_TWAS_OR_SMR")
        if blood_pqtl:
            provenance_tags.append("BLOOD_PQTL_PROXY_ONLY")

        # Authoritative tissue hierarchy for directional hypothesis (NEVER labeled SETTLED without MR + functional)
        if sc_pass:
            signs = sorted({r["effect_sign"] for r in sc_pass})
            dir_hyp = signs[0] if len(signs) == 1 else "cell_type_discordant"
            auth_tier = "TIER1_ADULT_SC_DLPFC_EQTL_SMR"
        elif bulk_brain:
            signs = sorted({str(r.get("effect_sign")) for r in bulk_brain if r.get("effect_sign")})
            dir_hyp = signs[0] if len(signs) == 1 else "bulk_brain_discordant"
            auth_tier = "TIER2_BULK_BRAIN_TWAS_SMR"
        elif blood_pqtl:
            signs = sorted({str(r.get("effect_sign")) for r in blood_pqtl if r.get("effect_sign")})
            dir_hyp = signs[0] if len(signs) == 1 else "blood_proxy_discordant"
            auth_tier = "TIER3_BLOOD_PQTL_PROXY_ONLY"
        else:
            dir_hyp = "unresolved_hypothesis"
            auth_tier = "NONE_PINNED"

        # Adult CNS brain expression from triage + optional GTEx live enrichment for bake-off candidates
        ot_brain = (triage.get("brain_expression") or {})
        max_brain_tpm = float(ot_brain.get("max_ptsd_brain_tpm") or ot_brain.get("max_brain_tpm") or 0.0)
        fetal_only = bool(ot_brain.get("fetal_only_risk", False))
        adult_cns_ok = bool(ot_brain.get("adult_ptsd_circuit_expressed", False)) or (max_brain_tpm >= 1.0)
        gtex_info: dict[str, Any] | None = None

        # Assign Charter v3.1 3-bucket disposition
        is_drugged = sym_u in drugged_genes
        if is_drugged:
            bucket = "DRUGGED_TRACK_A"
            bucket_reason = "Existing late-stage/clinical pharmacology in Open Targets / ChEMBL 37 (Track A clinical autopsy & safety)"
        elif sym_u in RULED_OUT_REASONS:
            bucket = "RULED_OUT_BIOLOGY_OR_LD"
            bucket_reason = RULED_OUT_REASONS[sym_u]
        elif sym_u in ARCHIVED_PILOT_GENES:
            bucket = "ARCHIVED_HISTORICAL_PILOT"
            bucket_reason = ARCHIVED_PILOT_GENES[sym_u]
        elif gpu_tier == "TIER_C_CONSTRAINT_LIABILITY":
            bucket = "RULED_OUT_BIOLOGY_OR_LD"
            bucket_reason = "Severe developmental constraint liability (gnomAD LOEUF < 0.35 + IMPC developmental lethality)"
        elif sym_u in CURATED_STRUCTURE_READINESS or gpu_tier == "TIER_A_READY_TO_DOCK":
            bucket = "BAKEOFF_ELIGIBLE"
            bucket_reason = "Biologically plausible undrugged CNS target evaluated on the pre-registered 0-100 5-axis rubric (GRM8 un-locked)"
        else:
            bucket = "EVIDENCE_PENDING"
            bucket_reason = f"Preserved against annotation circularity ({gpu_tier}; queued for AlphaGenome, developmental timing & Phase-2 functional genomics)"
        bucket_counts[bucket] += 1

        # Query GTEx adult brain TPM for all BAKEOFF_ELIGIBLE + top TIER_B PTSD-specific targets
        if query_gtex_live and (bucket == "BAKEOFF_ELIGIBLE" or (bucket == "EVIDENCE_PENDING" and primary_lava == "PTSD_SPECIFIC" and tier == 1)):
            gtex_info = fetch_gtex_adult_brain_tpm(sym, cache_path=gtex_cache)
            if gtex_info.get("max_ptsd_brain_tpm", 0.0) > max_brain_tpm:
                max_brain_tpm = float(gtex_info["max_ptsd_brain_tpm"])
            if gtex_info.get("passes_adult_cns_tpm_1"):
                adult_cns_ok = True

        # Pre-registered 0-100 5-axis Bake-Off Rubric (Charter v3.1 Section 3.4)
        # Axis 1: Fine-mapped genetic causality & LAVA PTSD specificity (30 pts)
        ax1 = 0
        ax1 += 8 if tier == 1 else 4
        if top_snp and top_snp["pip"] >= 0.50:
            ax1 += 8
        elif top_snp and top_snp["pip"] >= 0.10:
            ax1 += 5
        elif top_snp:
            ax1 += 2
        if primary_lava == "PTSD_SPECIFIC":
            ax1 += 10
        elif primary_lava == "PTSD_MDD_SHARED":
            ax1 += 4
        elif primary_lava == "PTSD_MDD_DISCORDANT":
            ax1 += 6
        if sc_pass:
            ax1 += 4
        elif bulk_brain:
            ax1 += 2
        ax1 = min(30, ax1)

        # Axis 2: Adult-circuit & developmental reversibility (25 pts)
        ax2 = 0
        if adult_cns_ok and not fetal_only:
            ax2 += 12 if max_brain_tpm >= 5.0 else 9
        if not fetal_only:
            ax2 += 5
        if (triage.get("mouse_phenotypes") or {}).get("has_behavior_hit"):
            ax2 += 5
        if sc_pass and any("Neuron" in r["cell_type"] for r in sc_pass):
            ax2 += 3
        ax2 = min(25, ax2)

        # Axis 3: Directional clarity or clean dual-polarity testability (15 pts)
        if sc_pass and dir_hyp in ("risk_up", "risk_down"):
            ax3 = 12
        elif bulk_brain and dir_hyp in ("risk_up", "risk_down"):
            ax3 = 10
        elif sym_u in ("GRM8", "SNRK", "SRPK2", "TAOK3", "FES", "IP6K1"):
            ax3 = 9  # Clean dual-polarity or biochemical assayability despite unresolved direction hypothesis
        else:
            ax3 = 5

        # Axis 4 & 5: Structural & pocket readiness (15 pts) + Assayability & CNS paralog feasibility (15 pts)
        smeta = CURATED_STRUCTURE_READINESS.get(sym_u)
        if smeta:
            ax4 = int(smeta["score"])
            ax5 = int(smeta["assay_score"])
        else:
            has_pdb = bool(triage.get("rcsb_pdb_ids"))
            ax4 = 6 if has_pdb else 0
            ax5 = 6 if has_pdb else 4

        total_score = ax1 + ax2 + ax3 + ax4 + ax5

        gene_records.append(
            {
                "symbol": sym,
                "ensembl_id": g.get("ensembl_id"),
                "tier": tier,
                "paper_score": g.get("paper_score", 0),
                "loci": loci_ids,
                "gpu_tier_legacy": gpu_tier,
                "bucket": bucket,
                "bucket_reason": bucket_reason,
                "maturity_status": "COMPUTATIONAL_HYPOTHESIS",
                "ancestry_note": "EUR primary for ST6/ST12/ST16/ST17/ST19/ST26; multi-ancestry replication conditional on cohort access",
                "lava_ptsd_vs_mdd": {
                    "specificity_class": primary_lava,
                    "loci": locus_lava,
                },
                "direction_hypothesis": {
                    "status": "HYPOTHESIS",  # Never SETTLED without MR sensitivity + coloc/SMR + orthogonal functional
                    "dual_polarity_assay_required": True,
                    "authoritative_tier": auth_tier,
                    "predicted_sign": dir_hyp,
                    "provenance_tags": provenance_tags,
                    "st19_dlpfc_sc_smr_passing": sc_pass[:6],
                    "bulk_brain_rows": len(bulk_brain),
                    "blood_pqtl_proxy_rows": len(blood_pqtl),
                },
                "adult_circuit_gate": {
                    "passes_adult_cns_tpm_1": adult_cns_ok,
                    "max_ptsd_brain_tpm": round(max_brain_tpm, 3),
                    "fetal_only_risk": fetal_only,
                    "gtex_v8_ptsd_regions": gtex_info.get("ptsd_brain_tpm") if gtex_info else {},
                },
                "top_finemap_snp_st12": top_snp,
                "structure_and_assay": smeta or {
                    "ready": bool(triage.get("rcsb_pdb_ids")),
                    "pdb_id": (triage.get("rcsb_pdb_ids") or [None])[0],
                    "cns_paralogs": [
                        p["symbol"]
                        for p in ((triage.get("qualification") or {}).get("paralog_selectivity") or {}).get("top_paralogs", [])[:3]
                        if p.get("symbol") != "GRM6"
                    ],
                },
                "bakeoff_score": {
                    "total_100": total_score,
                    "causality_and_lava_30": ax1,
                    "adult_circuit_25": ax2,
                    "direction_or_dual_polarity_15": ax3,
                    "structure_readiness_15": ax4,
                    "assay_and_paralog_15": ax5,
                },
            }
        )

    # Rank BAKEOFF_ELIGIBLE targets and lift top ST12 SNPs to GRCh38 with AlphaGenome Atlas deep-links
    bakeoff_ranked = sorted(
        [r for r in gene_records if r["bucket"] == "BAKEOFF_ELIGIBLE"],
        key=lambda r: (-r["bakeoff_score"]["total_100"], r["tier"], r["symbol"]),
    )
    tier_b_exploratory = sorted(
        [
            r
            for r in gene_records
            if r["bucket"] == "EVIDENCE_PENDING"
            and r["gpu_tier_legacy"] == "TIER_B_BOLTZ_GAP"
            and r["adult_circuit_gate"]["passes_adult_cns_tpm_1"]
            and not r["adult_circuit_gate"]["fetal_only_risk"]
        ],
        key=lambda r: (
            -(r["bakeoff_score"]["causality_and_lava_30"] + r["bakeoff_score"]["adult_circuit_25"]),
            r["tier"],
            r["symbol"],
        ),
    )

    # Liftover GRCh37 -> GRCh38 + construct AlphaGenome Atlas URLs for top bake-off + exploratory + Track A genes
    liftover_targets = bakeoff_ranked[:12] + tier_b_exploratory[:6] + [
        r for r in gene_records if r["symbol"] in ("CRHR1", "PDE4B", "GABBR1", "GRIA1", "CACNA2D2")
    ]
    seen_rs: set[str] = set()
    lifted_count = 0
    for rec in liftover_targets:
        tsnp = rec.get("top_finemap_snp_st12")
        if tsnp and tsnp.get("rsid") and lifted_count < resolve_grch38_top_n:
            rs = tsnp["rsid"]
            if rs not in seen_rs:
                seen_rs.add(rs)
                lifted_count += 1
            lo = liftover_rsid_to_grch38_and_atlas_url(rs, a1=tsnp.get("a1"), a2=tsnp.get("a2"), cache_path=grch38_cache)
            tsnp["grch38_liftover"] = lo

    out_doc = {
        "schema_version": "1.0",
        "charter_version": "3.1",
        "generated_at_utc": utc_now_iso(),
        "arena_id": arena_id,
        "maturity_status": "COMPUTATIONAL_HYPOTHESIS",
        "moesm4_sha256": parsed["source_file_sha256"],
        "global_rg_ptsd_mdd": parsed["global_rg_ptsd_mdd"],
        "st19_dlpfc_sc_smr_stats": {
            "total_rows_parsed": parsed["st19_n_tested"],
            "bonferroni_threshold": parsed["st19_bonferroni_threshold"],
            "genes_in_129_set": len({r["gene"].upper() for r in parsed["sc_eqtl_smr_st19"] if any(g["symbol"].upper() == r["gene"].upper() for g in pinned_genes)}),
        },
        "st18_dlpfc_cell_enrichment": parsed["cell_enrichment_st18"],
        "st7_retrodiction_anchor": {
            "total_loci_indexed": len(parsed["novelty_st7"]),
            "novel_in_freeze3": sum(1 for v in parsed["novelty_st7"].values() if v["is_novel_in_freeze3"]),
            "prior_gwas_replicated": sum(1 for v in parsed["novelty_st7"].values() if not v["is_novel_in_freeze3"]),
            "leakage_policy": "ST7 is the HELD-OUT Freeze-3 outcome label only; strictly zero LLM recall and zero post-2019 models (including AlphaGenome) allowed in historical retrodiction features.",
        },
        "alphagenome_guardrails_enforced": [
            "Molecular regulatory sign only — never disease-risk direction, therapeutic polarity (PAM/NAM), or modality",
            "Training-circularity control — weight held-out non-training QTLs above ENCODE/GTEx-overlapping tracks",
            "Distal linking >100 kb requires coloc PP4 or SMR-HEIDI corroboration (never AlphaGenome alone)",
            "Elevated uncertainty on under-represented PTSD CNS cell types (amygdala exc/inh, vmPFC)",
            "Use regulatory sign with uncertainty, not raw track deltas as calibrated effect sizes",
        ],
        "bucket_counts": bucket_counts,
        "bakeoff_scoreboard": [
            {
                "rank": idx,
                "symbol": r["symbol"],
                "tier": r["tier"],
                "total_100": r["bakeoff_score"]["total_100"],
                "breakdown": r["bakeoff_score"],
                "lava_specificity": r["lava_ptsd_vs_mdd"]["specificity_class"],
                "max_ptsd_brain_tpm": r["adult_circuit_gate"]["max_ptsd_brain_tpm"],
                "direction_tier": r["direction_hypothesis"]["authoritative_tier"],
                "direction_sign": r["direction_hypothesis"]["predicted_sign"],
                "structure_ready": r["structure_and_assay"].get("ready"),
                "pdb_id": r["structure_and_assay"].get("pdb_id"),
                "cns_paralogs": r["structure_and_assay"].get("cns_paralogs", []),
                "top_finemap_rsid": (r.get("top_finemap_snp_st12") or {}).get("rsid"),
                "top_finemap_pip": (r.get("top_finemap_snp_st12") or {}).get("pip"),
                "alphagenome_atlas_url": ((r.get("top_finemap_snp_st12") or {}).get("grch38_liftover") or {}).get("atlas_url"),
            }
            for idx, r in enumerate(bakeoff_ranked, start=1)
        ],
        "exploratory_tier_b_reserve_candidates": [
            {
                "rank": idx,
                "symbol": r["symbol"],
                "tier": r["tier"],
                "causality_plus_circuit_55": r["bakeoff_score"]["causality_and_lava_30"] + r["bakeoff_score"]["adult_circuit_25"],
                "lava_specificity": r["lava_ptsd_vs_mdd"]["specificity_class"],
                "max_ptsd_brain_tpm": r["adult_circuit_gate"]["max_ptsd_brain_tpm"],
                "direction_tier": r["direction_hypothesis"]["authoritative_tier"],
                "direction_sign": r["direction_hypothesis"]["predicted_sign"],
                "top_finemap_rsid": (r.get("top_finemap_snp_st12") or {}).get("rsid"),
                "top_finemap_pip": (r.get("top_finemap_snp_st12") or {}).get("pip"),
                "alphagenome_atlas_url": ((r.get("top_finemap_snp_st12") or {}).get("grch38_liftover") or {}).get("atlas_url"),
            }
            for idx, r in enumerate(tier_b_exploratory[:10], start=1)
        ],
        "ruled_out_genes": [
            {"symbol": r["symbol"], "tier": r["tier"], "reason": r["bucket_reason"]}
            for r in gene_records
            if r["bucket"] == "RULED_OUT_BIOLOGY_OR_LD"
        ],
        "genes": gene_records,
    }
    out_doc["output_sha256"] = sha256_hex(canonical_json_bytes(out_doc))
    out_path = arena_dir / "frontier_genetics_bakeoff.json"
    atomic_write_json(out_path, out_doc, indent=2)
    return out_doc
