"""Parse and pin Nievergelt et al. (2024) Supplementary Data 4 without third-party deps."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SUPP_DATA_4_URL = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fs41588-024-01707-9/"
    "MediaObjects/41588_2024_1707_MOESM8_ESM.xlsx"
)
SUPP_DATA_4_CITATION = "Nievergelt et al., Nat Genet 56:792-808 (2024), 41588_2024_1707_MOESM8_ESM.xlsx"

SUPP_TABLES_MOESM4_URL = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fs41588-024-01707-9/"
    "MediaObjects/41588_2024_1707_MOESM4_ESM.xlsx"
)
SUPP_TABLES_MOESM4_CITATION = "Nievergelt et al., Nat Genet 56:792-808 (2024), 41588_2024_1707_MOESM4_ESM.xlsx"
DIRECTION_SIGN_CONVENTION = "higher predicted expression/protein level -> higher PTSD risk"

# Paper Bonferroni + HEIDI thresholds from MOESM4_ESM.xlsx footnotes (ST16/ST17/ST20)
_MOESM4_TABLE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "sheet": "ST16",
        "source_id": "nievergelt2024_st16_brain_twas",
        "modality": "TWAS",
        "effect_stat": "z",
        "gene_col": "Symbol",
        "ensg_col": "EnsembleID",
        "tissue_col": "Tissue",
        "effect_col": "Z score",
        "pval_col": "p-valuea",
        "heidi_col": None,
        "p_cutoff": 3.35e-6,   # Bonferroni for 14,935 genes tested
        "heidi_min": None,
    },
    {
        "sheet": "ST17",
        "source_id": "nievergelt2024_st17_brain_eqtl_smr",
        "modality": "SMR_eQTL",
        "effect_stat": "beta",
        "gene_col": "Gene",
        "ensg_col": "Probe ID",
        "tissue_col": "Tissue",
        "effect_col": "Beta SMR",
        "pval_col": "p-value SMRb",
        "heidi_col": "p-value HEIDI",
        "p_cutoff": 5.55e-6,   # Bonferroni for 9,003 genes tested
        "heidi_min": 0.05,
    },
    {
        "sheet": "ST20",
        "source_id": "nievergelt2024_st20_blood_pqtl_smr",
        "modality": "SMR_pQTL",
        "effect_stat": "beta",
        "gene_col": "Gene",
        "ensg_col": None,
        "tissue_col": None,
        "effect_col": "Beta SMR",
        "pval_col": "p-value SMRb",
        "heidi_col": "p-value HEIDI",
        "p_cutoff": 3.42e-5,   # Bonferroni for 1,463 genes tested
        "heidi_min": 0.05,
    },
)

# Legacy single-gene fallback when direction_evidence.json has not yet been built in a synthetic test dir
KNOWN_TWAS_DIRECTIONS: dict[str, dict[str, Any]] = {
    "CACNA1E": {
        "value": "up",
        "z_score": 5.035,
        "source_id": "nievergelt2024_st16_brain_twas",
        "source": "Nievergelt et al. 2024 Supplementary Table 16 (brain TWAS)",
    }
}

_NS_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_NS_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_COL_RE = re.compile(r"^([A-Z]+)")


def _col_to_index(col_letters: str) -> int:
    idx = 0
    for ch in col_letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _is_colored_solid_fill(fill_el: ET.Element) -> bool:
    """Return True if an OOXML <fill> represents a non-white solid background color."""
    pf = fill_el.find(f"{{{_NS_MAIN}}}patternFill")
    if pf is None:
        return False
    if (pf.attrib.get("patternType") or "").lower() != "solid":
        return False
    fg = pf.find(f"{{{_NS_MAIN}}}fgColor")
    if fg is None:
        return False
    # Theme 0 without tint or RGB FFFFFFFF / 00FFFFFF represents white/default background
    rgb = (fg.attrib.get("rgb") or "").upper()
    if rgb in ("FFFFFFFF", "00FFFFFF"):
        return False
    if fg.attrib.get("theme") == "0" and "tint" not in fg.attrib:
        return False
    return True


def read_xlsx_sheet_with_fills(
    xlsx_path: Path, sheet_name: str | None = None
) -> tuple[str, list[list[str]], list[list[bool]]]:
    """Read an .xlsx worksheet into (sheet_name, rows, cell_has_color_fill) using Python stdlib only."""
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall(f"{{{_NS_MAIN}}}si"):
                parts = [t.text or "" for t in si.iter(f"{{{_NS_MAIN}}}t")]
                shared_strings.append("".join(parts))

        # Parse xl/styles.xml so color-coded boolean cells (no text value) are preserved accurately
        xf_colored: dict[int, bool] = {}
        if "xl/styles.xml" in zf.namelist():
            styles_root = ET.fromstring(zf.read("xl/styles.xml"))
            fills = styles_root.findall(f".//{{{_NS_MAIN}}}fills/{{{_NS_MAIN}}}fill")
            fill_colored = {idx: _is_colored_solid_fill(f_el) for idx, f_el in enumerate(fills)}
            xfs = styles_root.findall(f".//{{{_NS_MAIN}}}cellXfs/{{{_NS_MAIN}}}xf")
            for idx, xf in enumerate(xfs):
                fid_raw = xf.attrib.get("fillId")
                try:
                    fid = int(fid_raw) if fid_raw is not None else 0
                except ValueError:
                    fid = 0
                xf_colored[idx] = fill_colored.get(fid, False)

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map = {
            rel.attrib["Id"]: rel.attrib["Target"]
            for rel in rels_root
            if "Id" in rel.attrib and "Target" in rel.attrib
        }

        chosen_name = ""
        chosen_target = ""
        sheets = wb_root.findall(f".//{{{_NS_MAIN}}}sheet")
        for sh in sheets:
            name = sh.attrib.get("name", "")
            rid = sh.attrib.get(f"{{{_NS_REL}}}id", "")
            if sheet_name is None or name.strip().lower() == sheet_name.strip().lower():
                chosen_name = name
                chosen_target = rel_map[rid]
                break
        if not chosen_target:
            avail = [s.attrib.get("name", "") for s in sheets]
            raise ValueError(f"Sheet {sheet_name!r} not found. Available: {avail}")

        target_path = chosen_target.lstrip("/")
        if not target_path.startswith("xl/"):
            target_path = f"xl/{target_path}"

        sheet_root = ET.fromstring(zf.read(target_path))
        rows: list[list[str]] = []
        fill_rows: list[list[bool]] = []
        for row_el in sheet_root.findall(f".//{{{_NS_MAIN}}}sheetData/{{{_NS_MAIN}}}row"):
            row_map: dict[int, str] = {}
            fill_map: dict[int, bool] = {}
            max_col = -1
            for cell in row_el.findall(f"{{{_NS_MAIN}}}c"):
                ref = cell.attrib.get("r", "")
                m = _COL_RE.match(ref)
                col_idx = _col_to_index(m.group(1)) if m else (max_col + 1)
                max_col = max(max_col, col_idx)
                cell_type = cell.attrib.get("t", "")
                val = ""
                if cell_type == "s":
                    v_el = cell.find(f"{{{_NS_MAIN}}}v")
                    if v_el is not None and v_el.text is not None:
                        val = shared_strings[int(v_el.text)]
                elif cell_type == "inlineStr":
                    val = "".join(t.text or "" for t in cell.iter(f"{{{_NS_MAIN}}}t"))
                else:
                    v_el = cell.find(f"{{{_NS_MAIN}}}v")
                    if v_el is not None and v_el.text is not None:
                        val = v_el.text
                row_map[col_idx] = val.strip()
                s_raw = cell.attrib.get("s")
                try:
                    s_idx = int(s_raw) if s_raw is not None else -1
                except ValueError:
                    s_idx = -1
                fill_map[col_idx] = xf_colored.get(s_idx, False)
            if max_col >= 0:
                rows.append([row_map.get(i, "") for i in range(max_col + 1)])
                fill_rows.append([fill_map.get(i, False) for i in range(max_col + 1)])
        return chosen_name, rows, fill_rows


def read_xlsx_sheet(xlsx_path: Path, sheet_name: str | None = None) -> tuple[str, list[list[str]]]:
    """Read an .xlsx worksheet into rows of strings using Python stdlib only."""
    chosen_name, rows, _ = read_xlsx_sheet_with_fills(xlsx_path, sheet_name)
    return chosen_name, rows


@dataclass(frozen=True)
class PinnedGene:
    symbol: str
    locus: str
    band: str
    paper_score: float
    tier: int
    ensembl_id: str | None = None
    uniprot_ids: tuple[str, ...] = ()
    biotype: str | None = None
    protein_coding: bool | None = None
    notes: str = ""
    genetic_direction: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["uniprot_ids"] = list(self.uniprot_ids)
        return d


def download_supp_data_4(dest_path: Path) -> Path:
    """Download Nievergelt et al. (2024) Supplementary Data 4 workbook."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        SUPP_DATA_4_URL,
        headers={"User-Agent": "swarm-hunt/0.2.0 (open research synthesis)"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest_path.write_bytes(resp.read())
    return dest_path


def download_supp_tables_moesm4(dest_path: Path) -> Path:
    """Download Nievergelt et al. (2024) Supplementary Tables 1-31 workbook (MOESM4_ESM.xlsx)."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        SUPP_TABLES_MOESM4_URL,
        headers={"User-Agent": "swarm-hunt/0.2.0 (open research synthesis)"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        dest_path.write_bytes(resp.read())
    return dest_path


def parse_direction_evidence_from_moesm4(
    xlsx_path: Path,
    *,
    pinned_symbols: set[str],
    ensembl_by_symbol: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Extract Bonferroni+HEIDI signed directional evidence rows from MOESM4_ESM.xlsx (ST16/ST17/ST20).

    Produces one canonical row per (gene, source_id) using the strongest significant tissue row
    (and preserving conflicting-sign rows separately if any ever occur within the same table).
    """
    raw_bytes = xlsx_path.read_bytes()
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    pinned_upper = {s.strip().upper() for s in pinned_symbols if s.strip()}
    ensg_map = {k.strip().upper(): v.strip() for k, v in (ensembl_by_symbol or {}).items() if v}

    evidence_rows: list[dict[str, Any]] = []
    for spec in _MOESM4_TABLE_SPECS:
        sheet = spec["sheet"]
        _, rows = read_xlsx_sheet(xlsx_path, sheet)
        hdr_idx = next(
            i for i, r in enumerate(rows[:6])
            if r and r[0].strip().lower() in ("symbol", "gene")
        )
        hdr = rows[hdr_idx]

        # Group passing rows by (gene_upper, sign) so any intra-table sign conflict is preserved
        grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for row_num, r in enumerate(rows[hdr_idx + 1 :], start=hdr_idx + 2):
            if not r or not r[0].strip():
                continue
            row_d = {hdr[k]: r[k] for k in range(min(len(hdr), len(r)))}
            gene_raw = str(row_d.get(spec["gene_col"]) or "").strip()
            gene_u = gene_raw.upper()
            if gene_u not in pinned_upper:
                continue
            try:
                eff_val = float(str(row_d.get(spec["effect_col"]) or "").strip())
                pval = float(str(row_d.get(spec["pval_col"]) or "").strip())
            except ValueError:
                continue
            if eff_val == 0.0:
                continue
            heidi_val: float | None = None
            if spec["heidi_col"] is not None:
                try:
                    heidi_val = float(str(row_d.get(spec["heidi_col"]) or "").strip())
                except ValueError:
                    continue
                if heidi_val < float(spec["heidi_min"]):
                    continue
            if pval >= float(spec["p_cutoff"]):
                continue

            sign = 1 if eff_val > 0.0 else -1
            ensg = ""
            if spec["ensg_col"]:
                cand_e = str(row_d.get(spec["ensg_col"]) or "").strip()
                if cand_e.startswith("ENSG"):
                    ensg = cand_e.split(".")[0]
            if not ensg:
                ensg = ensg_map.get(gene_u, "")
            tissue = str(row_d.get(spec["tissue_col"]) or "").strip() if spec["tissue_col"] else "Blood"

            grouped.setdefault((gene_u, sign), []).append(
                {
                    "gene": gene_u,
                    "ensembl_id": ensg or None,
                    "source_id": spec["source_id"],
                    "modality": spec["modality"],
                    "tissue": tissue or ("Blood" if spec["modality"] == "SMR_pQTL" else "Brain"),
                    "effect_stat": spec["effect_stat"],
                    "effect_column": spec["effect_col"],
                    "effect_value": round(eff_val, 6),
                    "p_value": pval,
                    "heidi_p_value": round(heidi_val, 6) if heidi_val is not None else None,
                    "sign": sign,
                    "sign_convention": DIRECTION_SIGN_CONVENTION,
                    "source_file_sha256": file_sha256,
                    "source_row_ref": f"Supp Table {sheet[2:]}, row {row_num}",
                }
            )

        for (gene_u, sign), candidates in sorted(grouped.items()):
            candidates.sort(key=lambda x: (float(x["p_value"]), -abs(float(x["effect_value"])), x["tissue"]))
            lead = dict(candidates[0])
            lead["supporting_tissues_count"] = len(candidates)
            lead["supporting_tissues"] = sorted({str(c["tissue"]) for c in candidates})
            evidence_rows.append(lead)

    evidence_rows.sort(key=lambda r: (str(r["gene"]), str(r["source_id"]), int(r["sign"])))
    by_gene: dict[str, list[dict[str, Any]]] = {}
    for row in evidence_rows:
        by_gene.setdefault(str(row["gene"]).upper(), []).append(row)

    return {
        "schema_version": "1.0",
        "source_citation": SUPP_TABLES_MOESM4_CITATION,
        "source_url": SUPP_TABLES_MOESM4_URL,
        "source_file_sha256": file_sha256,
        "sign_convention": DIRECTION_SIGN_CONVENTION,
        "thresholds": {
            "ST16_TWAS": "p < 3.35e-6 (Bonferroni 14,935 genes)",
            "ST17_SMR_eQTL": "p_SMR < 5.55e-6 (Bonferroni 9,003 genes) AND p_HEIDI >= 0.05",
            "ST20_SMR_pQTL": "p_SMR < 3.42e-5 (Bonferroni 1,463 genes) AND p_HEIDI >= 0.05",
        },
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "counts": {
            "total_rows": len(evidence_rows),
            "genes_with_signed_evidence": len(by_gene),
            "genes_up": sum(1 for rs in by_gene.values() if {int(x["sign"]) for x in rs} == {1}),
            "genes_down": sum(1 for rs in by_gene.values() if {int(x["sign"]) for x in rs} == {-1}),
            "genes_conflicting": sum(1 for rs in by_gene.values() if len({int(x["sign"]) for x in rs}) > 1),
        },
        "accepted_source_ids": [s["source_id"] for s in _MOESM4_TABLE_SPECS],
        "rows": evidence_rows,
    }


def load_direction_evidence_map(arena_dir: Path | None) -> dict[str, list[dict[str, Any]]]:
    """Load pinned signed directional evidence grouped by UPPERCASE gene symbol."""
    if arena_dir is None:
        return {}
    ev_path = arena_dir / "direction_evidence.json"
    if not ev_path.exists():
        return {}
    doc = json.loads(ev_path.read_text(encoding="utf-8"))
    by_gene: dict[str, list[dict[str, Any]]] = {}
    for row in doc.get("rows") or []:
        if isinstance(row, dict) and row.get("gene"):
            by_gene.setdefault(str(row["gene"]).strip().upper(), []).append(row)
    return by_gene


def summarize_gene_signed_direction(
    gene: str,
    direction_evidence_by_gene: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Summarize unambiguous signed direction for a gene from pinned direction_evidence.json."""
    rows = direction_evidence_by_gene.get(gene.strip().upper(), [])
    if not rows:
        return {
            "value": "unresolved",
            "grounded": False,
            "source_ids": [],
            "source": "Direction: unresolved — no signed genetic evidence (Nievergelt et al. 2024 ST16/ST17/ST20)",
        }
    signs = {int(r["sign"]) for r in rows}
    src_ids = sorted({str(r["source_id"]) for r in rows})
    if len(signs) > 1:
        return {
            "value": "unresolved",
            "grounded": False,
            "conflict": True,
            "source_ids": src_ids,
            "source": f"Conflicting signed evidence across {', '.join(src_ids)} — direction unresolved",
        }
    sign = next(iter(signs))
    lead = rows[0]
    return {
        "value": "up" if sign > 0 else "down",
        "sign": sign,
        "grounded": True,
        "effect_stat": lead.get("effect_stat"),
        "effect_value": lead.get("effect_value"),
        "p_value": lead.get("p_value"),
        "tissue": lead.get("tissue"),
        "source_ids": src_ids,
        "source": f"{lead.get('source_id')} ({lead.get('source_row_ref')}, {lead.get('effect_stat')}={lead.get('effect_value')})",
    }


def backfill_genes_ensembl_and_direction(
    arena_dir: Path,
    direction_doc: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Backfill missing ensembl_id and pinned signed genetic_direction in genes_tier1.json."""
    genes_path = arena_dir / "genes_tier1.json"
    if not genes_path.exists():
        raise FileNotFoundError(f"Missing {genes_path}")
    pinned = json.loads(genes_path.read_text(encoding="utf-8"))

    # Collect authoritative ensembl_ids from verified gene artifacts and direction_evidence.json
    ensg_by_sym: dict[str, str] = {}
    biotype_by_sym: dict[str, str] = {}
    uniprot_by_sym: dict[str, list[str]] = {}
    artifacts_dir = arena_dir / "artifacts"
    if artifacts_dir.exists():
        for af in sorted(artifacts_dir.glob("*.json")):
            try:
                art = json.loads(af.read_text(encoding="utf-8")).get("reveal", {}).get("artifact", {})
            except Exception:
                continue
            sym = str(art.get("gene") or af.stem).strip().upper()
            if art.get("ensembl_id"):
                ensg_by_sym[sym] = str(art["ensembl_id"]).strip()
            if art.get("biotype"):
                biotype_by_sym[sym] = str(art["biotype"]).strip()
            if art.get("uniprot_ids"):
                uniprot_by_sym[sym] = list(art["uniprot_ids"])

    if direction_doc is not None:
        by_gene: dict[str, list[dict[str, Any]]] = {}
        for row in direction_doc.get("rows") or []:
            if isinstance(row, dict) and row.get("gene"):
                g_u = str(row["gene"]).strip().upper()
                if row.get("ensembl_id") and g_u not in ensg_by_sym:
                    ensg_by_sym[g_u] = str(row["ensembl_id"]).strip()
                by_gene.setdefault(g_u, []).append(row)
    else:
        by_gene = load_direction_evidence_map(arena_dir)

    backfilled_ensg = 0
    signed_count = 0
    for g in pinned.get("genes") or []:
        sym_u = str(g.get("symbol") or "").strip().upper()
        if not g.get("ensembl_id") and sym_u in ensg_by_sym:
            g["ensembl_id"] = ensg_by_sym[sym_u]
            backfilled_ensg += 1
        if not g.get("biotype") and sym_u in biotype_by_sym:
            g["biotype"] = biotype_by_sym[sym_u]
            g["protein_coding"] = biotype_by_sym[sym_u] == "protein_coding"
        if not g.get("uniprot_ids") and sym_u in uniprot_by_sym:
            g["uniprot_ids"] = uniprot_by_sym[sym_u]
        if by_gene:
            gdir = summarize_gene_signed_direction(sym_u, by_gene)
            g["genetic_direction"] = gdir
            if gdir.get("grounded"):
                signed_count += 1

    pinned["ensembl_backfilled_count"] = sum(1 for g in (pinned.get("genes") or []) if g.get("ensembl_id"))
    pinned["signed_direction_genes_count"] = signed_count
    save_pinned_genes(pinned, genes_path)
    return {
        "genes_total": len(pinned.get("genes") or []),
        "backfilled_ensembl_ids": backfilled_ensg,
        "genes_with_ensembl_id": pinned["ensembl_backfilled_count"],
        "genes_with_signed_direction": signed_count,
    }


def _find_col(headers: list[str], candidates: tuple[str, ...]) -> int | None:
    lowered = [h.strip().lower() for h in headers]
    for cand in candidates:
        for i, h in enumerate(lowered):
            if h == cand or cand in h:
                return i
    return None


def _truthy_supp_cell(val: str) -> bool:
    s = val.strip().lower()
    if not s or s in ("0", "0.0", "no", "false", "na", "n/a", "-", "none"):
        return False
    try:
        return float(s) > 0.0
    except ValueError:
        return True


def _float_supp_cell(val: str) -> float | None:
    s = val.strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_ptsd_genes_from_xlsx(xlsx_path: Path, *, max_tier: int = 1) -> dict[str, Any]:
    """Extract Tier 1 (and optionally Tier 2) genes plus color-coded & numeric Supp Data 4 evidence."""
    sheet_name, rows, fill_rows = read_xlsx_sheet_with_fills(xlsx_path, "All Genes")
    header_idx = 0
    for idx, row in enumerate(rows[:10]):
        joined = " ".join(row).lower()
        if "gene" in joined and "tier" in joined:
            header_idx = idx
            break
    headers = rows[header_idx]
    paired_rows = [
        (r, f)
        for r, f in zip(rows[header_idx + 1 :], fill_rows[header_idx + 1 :])
        if any(cell.strip() for cell in r)
    ]

    col_gene = _find_col(headers, ("gene", "symbol", "hgnc"))
    col_locus = _find_col(headers, ("locus", "loci"))
    col_band = _find_col(headers, ("cytoband", "band", "chr"))
    col_score = _find_col(headers, ("total", "score", "sum"))
    col_tier = _find_col(headers, ("tier",))
    col_ensg = _find_col(headers, ("ensembl", "ensg", "gene_id", "gene id"))
    col_biotype = _find_col(headers, ("biotype", "type"))

    if col_gene is None or col_tier is None:
        raise ValueError(f"Could not locate gene/tier columns in headers: {headers}")

    selected: list[dict[str, Any]] = []
    tier1_count = 0
    tier2_count = 0
    all_count = 0
    tier1_loci: set[str] = set()
    tier1_symbols_seen: set[str] = set()
    selected_symbols_seen: set[str] = set()

    for row, frow in paired_rows:
        def _get(c: int | None) -> str:
            if c is None or c >= len(row):
                return ""
            return row[c].strip()

        symbol = _get(col_gene)
        if not symbol:
            continue
        all_count += 1
        tier_raw = _get(col_tier)
        try:
            tier_val = int(float(tier_raw)) if tier_raw else 0
        except ValueError:
            tier_val = 0

        if tier_val == 1:
            tier1_count += 1
        elif tier_val == 2:
            tier2_count += 1

        if tier_val < 1 or tier_val > max_tier:
            continue

        locus = _get(col_locus)
        band = _get(col_band)
        score_raw = _get(col_score)
        try:
            score_val = float(score_raw) if score_raw else 0.0
        except ValueError:
            score_val = 0.0
        ensg = _get(col_ensg) or None
        biotype = _get(col_biotype) or None

        if tier_val == 1:
            if locus:
                tier1_loci.add(locus)
            tier1_symbols_seen.add(symbol)
        if symbol in selected_symbols_seen:
            continue
        selected_symbols_seen.add(symbol)

        raw_excerpt = {headers[i]: row[i] for i in range(min(len(headers), len(row))) if headers[i]}
        fill_excerpt = {headers[i]: frow[i] for i in range(min(len(headers), len(frow))) if headers[i]}

        def _flag(col_name: str) -> bool:
            # Supp Data 4 encodes 17 binary columns via solid cell fill color (empty text);
            # also accept explicit truthy text for synthetic/CSV fixtures.
            return bool(fill_excerpt.get(col_name, False)) or _truthy_supp_cell(raw_excerpt.get(col_name, ""))

        cadd_val = _float_supp_cell(raw_excerpt.get("SNPs with CADD > 12.37", ""))
        pli_val = _float_supp_cell(raw_excerpt.get("Gene pLI > 0.9", ""))
        pip_val = _float_supp_cell(raw_excerpt.get("Fine-mapped: Highest PIP", ""))

        supp4_evidence = {
            "positional_10kb": _flag("Positional Mapping (<10KB)"),
            "gtex_brain": _flag("GTEx brain"),
            "psychencode": _flag("PsychENCODE"),
            "common_mind": _flag("Common Mind"),
            "brainseq": _flag("Brainseq"),
            "braineac": _flag("BrainEAC"),
            "promoter_loops": _flag("Promoter anchored loops"),
            "adult_cortex": _flag("Adult Cortex"),
            "fetal_cortex": _flag("Fetal Cortex"),
            "neural_progenitor_cell": _flag("Neural Progenitor Cell"),
            "multiple_loci": _flag("Multiple loci map to gene"),
            "exonic_snps": _flag("Exonic SNPs"),
            "rdb_le_2": _flag("RDB score <= 2"),
            "gene_based_tests": _flag("Gene-based tests"),
            "brain_twas": _flag("Brain tissue TWAS"),
            "brain_eqtl_smr": _flag("Brain tissue eQTL SMR"),
            "blood_pqtl_smr": _flag("Blood pQTL SMR"),
            "cadd_max": round(cadd_val, 3) if cadd_val is not None else None,
            "cadd_gt_12_37": (cadd_val is not None and cadd_val > 12.37),
            "pli_score": round(pli_val, 6) if pli_val is not None else None,
            "pli_gt_0_9": (pli_val is not None and pli_val > 0.9),
            "highest_pip": round(pip_val, 4) if pip_val is not None else None,
        }

        selected.append(
            {
                "symbol": symbol,
                "locus": locus,
                "band": band,
                "paper_score": int(score_val) if score_val.is_integer() else score_val,
                "tier": tier_val,
                "ensembl_id": ensg,
                "uniprot_ids": [],
                "biotype": biotype,
                "protein_coding": (biotype == "protein_coding") if biotype else None,
                "genetic_direction": {
                    "value": "unresolved",
                    "grounded": False,
                    "source": "Direction: unresolved — no signed genetic evidence (run build-direction-evidence to populate ST16/ST17/ST20)",
                },
                "supp4_evidence": supp4_evidence,
                "raw_row_excerpt": raw_excerpt,
            }
        )

    return {
        "source": SUPP_DATA_4_CITATION,
        "source_url": SUPP_DATA_4_URL,
        "sheet": sheet_name,
        "headers": headers,
        "max_tier_included": max_tier,
        "parsed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "counts": {
            "total_rows": all_count,
            "selected_genes": len(selected),
            "tier1_rows": tier1_count,
            "tier1_unique_symbols": len(tier1_symbols_seen),
            "tier1_unique_loci_strings": len(tier1_loci),
            "tier2_rows": tier2_count,
        },
        "genes": selected,
    }


def parse_ptsd_tier1_from_xlsx(xlsx_path: Path) -> dict[str, Any]:
    """Extract Tier 1 genes and explain any 43 vs 47 count discrepancy."""
    return parse_ptsd_genes_from_xlsx(xlsx_path, max_tier=1)


def save_pinned_genes(payload: dict[str, Any], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path
