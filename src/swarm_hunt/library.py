"""Curated, pinned CNS Repurposing Library v1 (ChEMBL 37 + B3DB + CNS MPO).

Builds a clean, non-redundant FDA-approved & Phase-3 clinical small-molecule library
filtered for CNS drug-likeness (4-parameter ChEMBL 37 CNS desirability over cLogP,
MW, TPSA, HBD — plus full 6-parameter Pfizer CNS MPO when logD7.4 and basic pKa are
available) and blood-brain barrier permeability (B3DB CC0 1.0), excluding salts,
mixtures, withdrawn drugs, empirical BBB- compounds, permanently charged cations,
radiotracers, cytotoxic oncology (ATC L01), and inorganic/metal/reactive structures.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from crosscheck_core.canonical import canonical_json_bytes, sha256_hex

from .sources import SourceClient, utc_now_iso

# Bracketed metals, alkali/alkaline-earth ions, metalloids, and noble gases (SMILES-safe)
_EXCLUDED_BRACKET_ELEMENT_RE = re.compile(
    r"\[(?:\d+)?(?:Pt|Au|Ag|Hg|As|Bi|Gd|Tc|In|Ga|Lu|Sm|Ra|Li|Na|K|Al|Fe|Zn|Mg|Ca|Ba|Sr|"
    r"Cu|Mn|Co|Ni|Se|Sn|Sb|Tl|Pb|La|Yb|Zr|Ti|Cr|Ru|Rh|Pd|Ir|Os|Si|Ge|Te|Xe|Kr|B)[^a-z\]]*\]"
)
# Unbracketed boron (B not followed by r) or silicon
_EXCLUDED_UNBRACKETED_ELEMENT_RE = re.compile(r"B(?!r)|Si")

# Diagnostic / therapeutic radioisotopes (allows stable [2H] deuterated approved CNS drugs)
_RADIOISOTOPE_RE = re.compile(
    r"\[(?:11C|13N|14C|15O|18F|32P|35S|51Cr|64Cu|67Ga|68Ga|75Se|82Rb|89Sr|89Zr|90Y|99Tc|"
    r"111In|123I|124I|125I|131I|133Xe|153Sm|177Lu|186Re|188Re|201Tl|211At|223Ra|225Ac)[^\]]*\]"
)

# Neutral dipolar functional groups (nitro, azide, N-oxide, sulfoxide) stripped before quaternary cation check
_NEUTRAL_DIPOLE_RE = re.compile(
    r"\[N\+\]\(=O\)\[O-\]|\[O-\]\[N\+\]\(=O\)|"
    r"N=\[N\+\]=\[N-\]|\[N-\]=\[N\+\]=N|"
    r"\[[NnS](?:@@?)?\+\]\(?\[O-\]\)?|\[O-\]\[[NnS](?:@@?)?\+\]"
)
_QUATERNARY_CATION_RE = re.compile(r"\[(?:N|n|P|S)(?:@@?)?\+\]")

# High-confidence reactive / cytotoxic warhead SMILES heuristics (clean stdlib prefilter;
# RDKit FilterCatalog PAINS/Brenk runs as an additional gate inside the GPU worker container)
_REACTIVE_SMILES_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("michael_quinone", re.compile(r"O=C1C=CC\(=O\)C=C1")),
    ("nitro_aromatic_multi", re.compile(r"\[N\+\]\(=O\)\[O-\].*\[N\+\]\(=O\)\[O-\]")),
    ("acyl_halide", re.compile(r"C\(=O\)(?:Cl|Br|I)\b")),
    ("isocyanate", re.compile(r"N=C=O")),
    ("peroxide", re.compile(r"OO")),
    ("nitrogen_mustard", re.compile(r"N\(CCCl\)CCCl")),
    ("nitrosourea", re.compile(r"N\(N=O\)C\(=O\)N")),
    ("bis_alkyl_sulfonate", re.compile(r"CS\(=O\)\(=O\)O.*OS\(C\)\(=O\)=O")),
    ("organophosphate_pesticide", re.compile(r"P\(=S\)\(O")),
)

# Non-CNS / cytotoxic / diagnostic / topical ATC prefixes excluded from PTSD repurposing library
_EXCLUDED_ATC_PREFIXES: tuple[str, ...] = ("L01", "V08", "V09", "V10", "P03", "D08")

_SALT_NAME_RE = re.compile(
    r"\b(?:HYDROCHLORIDE|HYDROBROMIDE|BROMIDE|CHLORIDE|IODIDE|SULFATE|MESYLATE|"
    r"TOSYLATE|TARTRATE|MALEATE|CITRATE|SODIUM|POTASSIUM|CALCIUM|MAGNESIUM)\b",
    re.IGNORECASE,
)


def _linear_ramp(val: float, low: float, high: float) -> float:
    """Return 1.0 at/below low, 0.0 at/above high, linearly interpolated in between."""
    if val <= low:
        return 1.0
    if val >= high:
        return 0.0
    return (high - val) / (high - low)


def _tpsa_desirability(tpsa: float) -> float:
    if tpsa <= 20.0 or tpsa >= 120.0:
        return 0.0
    if 40.0 <= tpsa <= 90.0:
        return 1.0
    if tpsa < 40.0:
        return (tpsa - 20.0) / 20.0
    return (120.0 - tpsa) / 30.0


def _hbd_desirability(hbd: int) -> float:
    if hbd <= 0:
        return 1.0
    if hbd >= 4:
        return 0.0
    return 1.0 - (0.25 * hbd)


def compute_cns_mpo_4param(
    *,
    alogp: float | None,
    mw: float | None,
    tpsa: float | None,
    hbd: int | None,
) -> float | None:
    """Compute honest 4-parameter CNS desirability (0.00 to 4.00) when logD7.4 & basic pKa are absent.

    Used for ChEMBL 37 REST API molecules where ChemAxon cx_logd and cx_most_bpka are not populated.
    """
    if mw is None or tpsa is None or hbd is None or alogp is None:
        return None
    s_logp = _linear_ramp(alogp, 3.0, 5.0)
    s_mw = _linear_ramp(mw, 360.0, 500.0)
    s_tpsa = _tpsa_desirability(tpsa)
    s_hbd = _hbd_desirability(hbd)
    return round(s_logp + s_mw + s_tpsa + s_hbd, 2)


def compute_pfizer_cns_mpo(
    *,
    alogp: float | None,
    logd: float | None,
    mw: float | None,
    tpsa: float | None,
    hbd: int | None,
    most_basic_pka: float | None,
) -> float | None:
    """Compute exact 6-parameter Pfizer CNS MPO score (0.00 to 6.00; Wager et al. 2010/2016).

    Requires logd (cLogD7.4); does not silently double-count alogp when logd is missing.
    Neutral/acidic molecules legitimately without a basic center pass most_basic_pka=None -> s_pka=1.0.
    """
    if mw is None or tpsa is None or hbd is None or alogp is None or logd is None:
        return None

    s_logp = _linear_ramp(alogp, 3.0, 5.0)
    s_logd = _linear_ramp(logd, 2.0, 4.0)
    s_mw = _linear_ramp(mw, 360.0, 500.0)
    s_tpsa = _tpsa_desirability(tpsa)
    s_hbd = _hbd_desirability(hbd)
    s_pka = 1.0 if most_basic_pka is None else _linear_ramp(most_basic_pka, 8.0, 10.0)

    return round(s_logp + s_logd + s_mw + s_tpsa + s_hbd + s_pka, 2)


def has_permanently_charged_cation(smiles: str) -> bool:
    """Detect quaternary ammonium / pyridinium / sulfonium / phosphonium cations (poor BBB penetration)."""
    stripped = _NEUTRAL_DIPOLE_RE.sub("", smiles)
    return bool(_QUATERNARY_CATION_RE.search(stripped))


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _to_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def build_cns_repurposing_library(
    *,
    client: SourceClient,
    out_dir: Path,
    min_cns_mpo_4param: float = 2.6,
    min_cns_mpo_6param: float = 3.5,
) -> dict[str, Any]:
    """Build and SHA-256 seal CNS_REPURPOSING_LIBRARY_V1 from ChEMBL 37 + B3DB."""
    raw_mols = client.chembl_clinical_small_molecules(min_phase=3, max_records=4500)
    client.load_b3db_index()

    # Sort parent/freebase entries before salt-named variants so parent deduplication picks the clean parent
    def _parent_priority(m: dict[str, Any]) -> tuple[int, int, str]:
        cid = str(m.get("molecule_chembl_id") or "")
        hier = m.get("molecule_hierarchy") or {}
        parent_id = str(hier.get("parent_chembl_id") or cid)
        name = str(m.get("pref_name") or "")
        return (0 if cid == parent_id else 1, 1 if _SALT_NAME_RE.search(name) else 0, cid)

    raw_mols_sorted = sorted(raw_mols, key=_parent_priority)

    kept: list[dict[str, Any]] = []
    seen_smiles: set[str] = set()
    seen_parents: set[str] = set()
    used_full_6param = 0
    used_4param_chembl37 = 0

    rejected = {
        "withdrawn": 0,
        "no_smiles_or_mixture": 0,
        "inorganic_or_metal": 0,
        "radioisotope": 0,
        "permanently_charged_cation": 0,
        "excluded_atc_chemo_diagnostic_topical": 0,
        "reactive_heuristic": 0,
        "missing_props_or_mw_range": 0,
        "empirical_bbb_minus": 0,
        "low_cns_desirability": 0,
        "duplicate_smiles_or_parent": 0,
    }

    for mol in raw_mols_sorted:
        if mol.get("withdrawn_flag"):
            rejected["withdrawn"] += 1
            continue

        structs = mol.get("molecule_structures") or {}
        smiles = (structs.get("canonical_smiles") or "").strip()
        if not smiles or "." in smiles:
            rejected["no_smiles_or_mixture"] += 1
            continue
        if _RADIOISOTOPE_RE.search(smiles):
            rejected["radioisotope"] += 1
            continue
        if (
            _EXCLUDED_BRACKET_ELEMENT_RE.search(smiles)
            or _EXCLUDED_UNBRACKETED_ELEMENT_RE.search(smiles)
            or smiles.count("I") >= 3
        ):
            rejected["inorganic_or_metal"] += 1
            continue
        if has_permanently_charged_cation(smiles):
            rejected["permanently_charged_cation"] += 1
            continue

        atcs = [str(a).upper() for a in (mol.get("atc_classifications") or [])]
        if any(a.startswith(_EXCLUDED_ATC_PREFIXES) for a in atcs):
            rejected["excluded_atc_chemo_diagnostic_topical"] += 1
            continue

        if any(pat.search(smiles) for _, pat in _REACTIVE_SMILES_PATTERNS):
            rejected["reactive_heuristic"] += 1
            continue

        cid = str(mol["molecule_chembl_id"])
        hier = mol.get("molecule_hierarchy") or {}
        parent_id = str(hier.get("parent_chembl_id") or hier.get("active_chembl_id") or cid)
        if smiles in seen_smiles or parent_id in seen_parents:
            rejected["duplicate_smiles_or_parent"] += 1
            continue

        props = mol.get("molecule_properties") or {}
        mw = _to_float(props.get("mw_freebase"))
        alogp = _to_float(props.get("alogp"))
        logd = _to_float(props.get("cx_logd"))
        tpsa = _to_float(props.get("psa"))
        hbd = _to_int(props.get("hbd"))
        pka = _to_float(props.get("cx_most_bpka"))

        if mw is None or mw > 550.0 or mw < 120.0:
            rejected["missing_props_or_mw_range"] += 1
            continue

        mpo6 = compute_pfizer_cns_mpo(
            alogp=alogp, logd=logd, mw=mw, tpsa=tpsa, hbd=hbd, most_basic_pka=pka
        )
        mpo4 = compute_cns_mpo_4param(alogp=alogp, mw=mw, tpsa=tpsa, hbd=hbd)
        if mpo6 is None and mpo4 is None:
            rejected["missing_props_or_mw_range"] += 1
            continue

        name = (mol.get("pref_name") or cid).strip()
        bbb_entry = client.lookup_b3db(name=name, smiles=smiles)
        bbb_cls = bbb_entry.get("bbb_class")
        log_bb = bbb_entry.get("log_bb")

        # Strictly exclude empirically confirmed BBB- non-penetrant drugs from the CNS library
        if bbb_cls == "BBB-":
            rejected["empirical_bbb_minus"] += 1
            continue

        if mpo6 is not None:
            passes = (mpo6 >= min_cns_mpo_6param) or (bbb_cls == "BBB+" and mpo6 >= 2.5)
            score_basis = "pfizer_6param"
        else:
            assert mpo4 is not None
            passes = (mpo4 >= min_cns_mpo_4param) or (bbb_cls == "BBB+" and mpo4 >= 1.75)
            score_basis = "chembl37_4param"

        if not passes:
            rejected["low_cns_desirability"] += 1
            continue

        if mpo6 is not None:
            used_full_6param += 1
        else:
            used_4param_chembl37 += 1

        seen_smiles.add(smiles)
        seen_parents.add(parent_id)
        kept.append(
            {
                "chembl_id": cid,
                "parent_chembl_id": parent_id,
                "name": name,
                "max_phase": _to_float(mol.get("max_phase")),
                "smiles": smiles,
                "mw": round(mw, 2),
                "alogp": round(alogp, 2) if alogp is not None else None,
                "tpsa": round(tpsa, 2) if tpsa is not None else None,
                "hbd": hbd,
                "cns_mpo_4param": mpo4,
                "cns_mpo_6param": mpo6,
                "cns_mpo_basis": score_basis,
                "bbb_class": bbb_cls,
                "log_bb": log_bb,
                "bbb_conflict": bool(bbb_entry.get("bbb_conflict", False)),
                "atc_codes": atcs[:4],
                "oral": bool(mol.get("oral")),
                "black_box_warning": bool(mol.get("black_box_warning")),
            }
        )

    # Sort: empirical BBB+ first, then Phase 4 approved, then highest 4-param desirability
    kept.sort(
        key=lambda c: (
            0 if c["bbb_class"] == "BBB+" else 1,
            -(c["max_phase"] or 0.0),
            -(c["cns_mpo_6param"] if c["cns_mpo_6param"] is not None else (c["cns_mpo_4param"] or 0.0)),
            c["chembl_id"],
        )
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    smi_path = out_dir / "cns_repurposing_library_v1.smi"
    smi_lines = [f"{c['smiles']}\t{c['chembl_id']}\t{c['name']}" for c in kept]
    smi_path.write_text("\n".join(smi_lines) + "\n", encoding="utf-8")
    smi_sha = sha256_hex(smi_path.read_bytes())

    mpo_mode_note = (
        "4-parameter ChEMBL 37 CNS desirability (cLogP, MW, TPSA, HBD; 0.00–4.00) because ChEMBL 37 "
        "REST API omits ChemAxon cx_logd and cx_most_bpka; full 6-parameter Pfizer CNS MPO (with pH 7.4 "
        "logD & basic pKa) is computed inside the RDKit GPU worker container."
        if used_4param_chembl37 > 0 and used_full_6param == 0
        else "6-parameter Pfizer CNS MPO (Wager et al., ACS Chem. Neurosci. 2010/2016)"
    )

    summary = {
        "library_id": "CNS_REPURPOSING_LIBRARY_V1",
        "built_at_utc": utc_now_iso(),
        "sources": {
            "chembl": "ChEMBL 37 (CC BY-SA 3.0) max_phase >= 3 Small molecules",
            "b3db": "B3DB Blood-Brain Barrier dataset (CC0 1.0; SMILES + quality-group resolved name match)",
            "scoring": mpo_mode_note,
        },
        "filters": {
            "min_max_phase": 3,
            "mw_range": [120.0, 550.0],
            "min_cns_mpo_4param": min_cns_mpo_4param,
            "bbb_plus_override_min_4param": 1.75,
            "exclude_withdrawn": True,
            "exclude_empirical_bbb_minus": True,
            "exclude_salts_metals_radioisotopes_cations": True,
            "exclude_atc_prefixes": list(_EXCLUDED_ATC_PREFIXES),
        },
        "counts": {
            "raw_chembl_queried": len(raw_mols),
            "curated_total": len(kept),
            "phase_4_approved": sum(1 for c in kept if (c["max_phase"] or 0) >= 4.0),
            "empirical_bbb_plus": sum(1 for c in kept if c["bbb_class"] == "BBB+"),
            "empirical_bbb_minus": sum(1 for c in kept if c["bbb_class"] == "BBB-"),
            "high_cns_desirability_4param_ge_3_0": sum(1 for c in kept if (c["cns_mpo_4param"] or 0) >= 3.0),
            "scored_4param_chembl37": used_4param_chembl37,
            "scored_6param_pfizer": used_full_6param,
            "no_black_box_warning": sum(1 for c in kept if not c["black_box_warning"]),
        },
        "rejected": rejected,
        "smi_file": smi_path.name,
        "smi_sha256": smi_sha,
        "sample_top_15": kept[:15],
    }

    manifest_path = out_dir / "cns_repurposing_library_v1.json"
    summary["manifest_sha256"] = sha256_hex(canonical_json_bytes(summary))
    manifest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Also write full JSON records for GPU workers
    full_path = out_dir / "cns_repurposing_library_v1_full.json"
    full_path.write_text(json.dumps(kept, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
