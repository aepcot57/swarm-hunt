"""S1 (gene -> drug mapping) + S3 (registry & OA literature) runner with commit-reveal sealing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import secrets
from pathlib import Path
from typing import Any

from crosscheck_core.canonical import CommitRecord, canonical_json_bytes, compute_commit_hash, sha256_hex
from crosscheck_core.quorum import Rung

from .schema import (
    CLINICAL_S3_QUERY_LABELS,
    LATE_STAGE_LABELS,
    REQUIRED_DISCLAIMER,
    RUNG_HEADLINES,
    validate_artifact_schema,
)
from .sources import (
    SourceClient,
    extract_chembl_research_codes,
    is_house_owner,
    utc_now_iso,
    utc_today,
)

RUNNER_VERSION = "swarm-hunt-s1s3-runner/0.1.0"


_GABAPENTINOID_PARENTS: frozenset[str] = frozenset(
    {"PREGABALIN", "GABAPENTIN", "GABAPENTIN ENACARBIL", "MIROGABALIN"}
)


def _extract_action_for_target(
    drug_obj: dict[str, Any],
    target_ensembl_id: str,
    *,
    gene_symbol: str = "",
) -> tuple[str, str, list[str], bool, int, str]:
    """Extract mechanism actionType, description, refs, and multi-subunit complex specificity metadata."""
    moa_rows = (drug_obj.get("mechanismsOfAction") or {}).get("rows") or []
    matched_actions: list[str] = []
    matched_descs: list[str] = []
    matched_refs: list[str] = []
    max_complex_targets = 0
    is_complex = False

    for row in moa_rows:
        targets = row.get("targets") or []
        if any(t.get("id") == target_ensembl_id for t in targets):
            if len(targets) > 1:
                is_complex = True
                max_complex_targets = max(max_complex_targets, len(targets))
            act = row.get("actionType")
            if act:
                matched_actions.append(act)
            desc = row.get("mechanismOfAction")
            if desc:
                matched_descs.append(desc)
            for ref in row.get("references") or []:
                src = ref.get("source", "")
                for rid in ref.get("ids") or []:
                    matched_refs.append(f"{src}:{rid}" if src else str(rid))

    if not matched_actions and moa_rows:
        # Fallback if Open Targets attaches MOA to a complex/subunit without direct Ensembl match
        act = moa_rows[0].get("actionType") or "UNKNOWN"
        desc = moa_rows[0].get("mechanismOfAction") or ""
        t_cnt = len(moa_rows[0].get("targets") or [])
        note = "Complex/indirect target mapping in Open Targets/ChEMBL — direct subunit binding unconfirmed."
        return act, f"{desc} (complex/indirect target link; check fidelity at Rung 3)".strip(), matched_refs[:5], True, max(t_cnt, 2), note

    action_type = matched_actions[0] if matched_actions else "UNKNOWN"
    moa_desc = "; ".join(dict.fromkeys(matched_descs))
    parent_nm = str(((drug_obj.get("parentMolecule") or {}).get("name") or drug_obj.get("name") or "")).strip().upper()
    sym_u = gene_symbol.strip().upper()
    specificity_note = ""
    if parent_nm in _GABAPENTINOID_PARENTS and sym_u.startswith("CACNA") and not sym_u.startswith("CACNA2D"):
        is_complex = True
        specificity_note = (
            f"Multi-subunit voltage-gated calcium channel complex mapping; direct pharmacological binding site "
            f"for {parent_nm.title()} is the auxiliary alpha2-delta subunit (CACNA2D1/CACNA2D2), not pore subunit {sym_u}."
        )
    elif is_complex:
        specificity_note = (
            f"Mapped via {max_complex_targets}-subunit protein complex in Open Targets/ChEMBL — "
            f"verify direct {sym_u or 'target'} subunit binding at Rung 3."
        )
    return action_type, moa_desc, list(dict.fromkeys(matched_refs))[:5], is_complex, max_complex_targets, specificity_note


def _assess_direction_match(genetic_direction: dict[str, Any], action_type: str) -> str:
    """Compare genetic risk direction against drug action type conservatively."""
    gval = (genetic_direction or {}).get("value", "unknown")
    act = (action_type or "").upper()
    if gval == "up":
        if act in ("INHIBITOR", "ANTAGONIST", "BLOCKER", "NEGATIVE ALLOSTERIC MODULATOR", "INVERSE AGONIST"):
            return "opposing_candidate"
        if act in ("AGONIST", "ACTIVATOR", "OPENER", "POSITIVE ALLOSTERIC MODULATOR"):
            return "same_direction_caution"
        return "not_assessable"
    if gval == "down":
        if act in ("AGONIST", "ACTIVATOR", "OPENER", "POSITIVE ALLOSTERIC MODULATOR"):
            return "opposing_candidate"
        if act in ("INHIBITOR", "ANTAGONIST", "BLOCKER", "NEGATIVE ALLOSTERIC MODULATOR"):
            return "same_direction_caution"
        return "not_assessable"
    return "not_assessable"


def _tractability_summary(tractability_rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    by_mod: dict[str, list[str]] = {}
    for row in tractability_rows or []:
        if row.get("value") is True:
            mod = row.get("modality", "OTHER")
            by_mod.setdefault(mod, []).append(row.get("label", ""))
    return by_mod


def run_gene_task(
    *,
    client: SourceClient,
    arena_id: str,
    condition_name: str,
    gene_entry: dict[str, Any],
    versions: dict[str, str],
    owner_id: str = "house:stephen",
    agent_id: str = "house-runner-s1s3-v1",
    model_lineage: str = "deterministic-api-runner",
    query_ctgov_all_drugs: bool = False,
) -> dict[str, Any]:
    """Run S1 (Open Targets + ChEMBL) and S3 (ClinicalTrials.gov + Europe PMC OA) for one gene."""
    symbol = gene_entry["symbol"]
    resolved = client.open_targets_resolve_gene(symbol)

    ensembl_id = resolved["ensembl_id"] if resolved else None
    approved_symbol = resolved["approved_symbol"] if resolved else symbol
    approved_name = resolved.get("approved_name", "") if resolved else ""
    biotype = resolved.get("biotype", "") if resolved else ""
    matched_via_alias = resolved.get("matched_via_alias") if resolved else None

    uniprot_ids: list[str] = []
    tractability: dict[str, list[str]] = {}
    chemical_probes: list[dict[str, Any]] = []
    drugs_out: list[dict[str, Any]] = []
    raw_drug_row_count = 0
    late_stage_row_count = 0
    unique_parent_ids: set[str] = set()

    if ensembl_id:
        details = client.open_targets_target_details(ensembl_id)
        for pid in details.get("proteinIds") or []:
            if pid.get("source") == "uniprot_swissprot":
                uniprot_ids.append(pid["id"])
        uniprot_ids = sorted(set(uniprot_ids))
        tractability = _tractability_summary(details.get("tractability") or [])
        chemical_probes = [
            {
                "id": p.get("id", ""),
                "is_high_quality": bool(p.get("isHighQuality", False)),
                "mechanism": p.get("mechanismOfAction") or "",
            }
            for p in (details.get("chemicalProbes") or [])[:10]
        ]

        dac = details.get("drugAndClinicalCandidates") or {}
        rows = dac.get("rows") or []
        raw_drug_row_count = int(dac.get("count", len(rows)))

        # Deduplicate by molecule ChEMBL ID while preserving parent-molecule link
        unique_rows: list[dict[str, Any]] = []
        seen_chembl: set[str] = set()
        for row in rows:
            drug_obj = row.get("drug") or {}
            chembl_id = drug_obj.get("id", "")
            if not chembl_id or chembl_id in seen_chembl:
                continue
            seen_chembl.add(chembl_id)
            unique_rows.append(row)

        all_cids = [(r.get("drug") or {}).get("id", "") for r in unique_rows]
        parent_cids = [
            ((r.get("drug") or {}).get("parentMolecule") or {}).get("id", "")
            for r in unique_rows
        ]
        fetch_cids = sorted({c for c in (all_cids + parent_cids) if c})
        ch_mols_map = client.chembl_molecules_batch(fetch_cids) if fetch_cids else {}
        ch_mechs_map = client.chembl_mechanisms_batch(fetch_cids) if fetch_cids else {}

        # Deduplicate S3 lookups by unique parent drug name (Phase 2+ clinical & late-stage)
        # and retain ChEMBL research codes (e.g., GSK561679 for Verucerfont) for fallback CT.gov search.
        s3_specs: list[tuple[str, list[str]]] = []
        seen_s3: set[str] = set()
        for row in unique_rows:
            drug_obj = row.get("drug") or {}
            chembl_id = drug_obj.get("id", "")
            name = (drug_obj.get("name") or chembl_id or "").strip()
            max_stage = (
                drug_obj.get("maximumClinicalStage")
                or row.get("maxClinicalStage")
                or "UNKNOWN"
            ).upper()
            ch_mol = ch_mols_map.get(chembl_id)
            ch_phase_num = float(ch_mol["max_phase"]) if (ch_mol and ch_mol.get("max_phase") is not None) else 0.0
            is_clinical_s3 = max_stage in CLINICAL_S3_QUERY_LABELS or ch_phase_num >= 2.0
            if is_clinical_s3 or query_ctgov_all_drugs:
                parent = drug_obj.get("parentMolecule") or {}
                search_name = (parent.get("name") or name).strip()
                if search_name and search_name.upper() not in seen_s3:
                    seen_s3.add(search_name.upper())
                    parent_mol = ch_mols_map.get(parent.get("id") or chembl_id) or ch_mol
                    rcodes = extract_chembl_research_codes(parent_mol, exclude_name=search_name, limit=2)
                    s3_specs.append((search_name, rcodes))

        ctgov_map: dict[str, dict[str, Any]] = {}
        epmc_map: dict[str, dict[str, Any]] = {}
        fda_map: dict[str, dict[str, Any]] = {}
        if s3_specs:
            client.load_b3db_index()

        if s3_specs:
            def _fetch_s3(spec: tuple[str, list[str]]) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]:
                drug_term, rcodes = spec
                ct = client.ctgov_search(condition=condition_name, intervention=drug_term, page_size=25)
                if ct.get("total_count", 0) == 0 and rcodes:
                    merged_by_nct: dict[str, dict[str, Any]] = {}
                    for code in rcodes:
                        alt = client.ctgov_search(condition=condition_name, intervention=code, page_size=25)
                        for st in alt.get("studies") or []:
                            nid = st.get("nct_id")
                            if nid and nid not in merged_by_nct:
                                merged_by_nct[nid] = st
                    if merged_by_nct:
                        ct = {
                            "total_count": len(merged_by_nct),
                            "studies": list(merged_by_nct.values()),
                        }
                ep = client.europepmc_oa_search(condition_term=condition_name, drug_name=drug_term, page_size=3)
                if (ep.get("hit_count") or 0) == 0 and rcodes:
                    for code in rcodes[:1]:
                        ep_alt = client.europepmc_oa_search(condition_term=condition_name, drug_name=code, page_size=3)
                        if (ep_alt.get("hit_count") or 0) > 0:
                            ep = ep_alt
                            break
                fda = client.openfda_drug_label(drug_term)
                return drug_term.upper(), ct, ep, fda

            with ThreadPoolExecutor(max_workers=6) as pool:
                for key, ct_res, ep_res, fda_res in pool.map(_fetch_s3, s3_specs):
                    ctgov_map[key] = ct_res
                    epmc_map[key] = ep_res
                    fda_map[key] = fda_res

        for row in unique_rows:
            drug_obj = row.get("drug") or {}
            chembl_id = drug_obj.get("id", "")
            name = (drug_obj.get("name") or chembl_id).strip()
            max_stage = (
                drug_obj.get("maximumClinicalStage")
                or row.get("maxClinicalStage")
                or "UNKNOWN"
            ).upper()

            parent = drug_obj.get("parentMolecule") or {}
            parent_id = parent.get("id") or chembl_id
            parent_name = parent.get("name") or name
            unique_parent_ids.add(parent_id)

            (
                action_type,
                moa_desc,
                ot_refs,
                is_complex_mapping,
                complex_target_cnt,
                binding_spec_note,
            ) = _extract_action_for_target(drug_obj, ensembl_id, gene_symbol=approved_symbol)
            warnings = [
                {
                    "warning_type": w.get("warningType") or "",
                    "toxicity_class": w.get("toxicityClass") or "",
                    "country": w.get("country") or "",
                    "year": w.get("year"),
                    "description": w.get("description") or "",
                }
                for w in (drug_obj.get("drugWarnings") or [])
            ]

            ch_mol = ch_mols_map.get(chembl_id)
            ch_mechs = ch_mechs_map.get(chembl_id, []) or ch_mechs_map.get(parent_id, [])
            ch_max_phase = ch_mol.get("max_phase") if ch_mol else None
            ch_phase_num = float(ch_max_phase) if ch_max_phase is not None else 0.0
            is_late_stage = max_stage in LATE_STAGE_LABELS or ch_phase_num >= 3.0
            is_clinical_s3 = max_stage in CLINICAL_S3_QUERY_LABELS or ch_phase_num >= 2.0
            if is_late_stage:
                late_stage_row_count += 1
            ch_withdrawn = bool(ch_mol.get("withdrawn_flag")) if ch_mol else False
            ch_smiles = ((ch_mol.get("molecule_structures") or {}).get("canonical_smiles") or "") if ch_mol else ""
            atc_codes = sorted(
                {str(c).upper() for c in ((ch_mol or {}).get("atc_classifications") or []) if c}
            )
            is_cytotoxic_oncology = any(c.startswith("L01") for c in atc_codes)
            ch_mech_ids = [
                str(m.get("mec_id"))
                for m in ch_mechs
                if m.get("mec_id") is not None
            ][:10]
            ch_action_types = sorted(
                {str(m.get("action_type")).upper() for m in ch_mechs if m.get("action_type")}
            )

            ctgov_hits: list[dict[str, Any]] = []
            ctgov_total = 0
            epmc_oa_count: int | None = None
            epmc_sample: list[dict[str, Any]] = []
            fda_info: dict[str, Any] = {}
            bbb_info: dict[str, Any] = {}
            if is_clinical_s3 or query_ctgov_all_drugs:
                search_key = (parent_name if parent_name else name).strip().upper()
                ct_res = ctgov_map.get(search_key, {"total_count": 0, "studies": []})
                ctgov_total = ct_res["total_count"]
                ctgov_hits = ct_res["studies"]

                epmc_res = epmc_map.get(search_key, {"hit_count": None, "sample_hits": []})
                epmc_oa_count = epmc_res["hit_count"]
                epmc_sample = epmc_res["sample_hits"]

                fda_info = fda_map.get(search_key, {})
                bbb_info = (
                    client.lookup_b3db(name=search_key, smiles=ch_smiles)
                    or client.lookup_b3db(name=name, smiles=ch_smiles)
                    or {}
                )

            gdir = gene_entry.get("genetic_direction") or {"value": "unknown", "source": "unknown"}
            dir_match = _assess_direction_match(gdir, action_type)

            drugs_out.append(
                {
                    "chembl_id": chembl_id,
                    "name": name,
                    "parent_chembl_id": parent_id,
                    "parent_name": parent_name,
                    "drug_type": drug_obj.get("drugType") or "",
                    "max_stage": max_stage,
                    "is_late_stage": is_late_stage,
                    "action_type": action_type,
                    "mechanism_of_action": moa_desc,
                    "is_complex_target_mapping": is_complex_mapping,
                    "complex_target_count": complex_target_cnt,
                    "binding_specificity_note": binding_spec_note,
                    "ot_mechanism_refs": ot_refs,
                    "chembl_max_phase": ch_max_phase,
                    "chembl_withdrawn_flag": ch_withdrawn,
                    "atc_classifications": atc_codes,
                    "is_cytotoxic_oncology": is_cytotoxic_oncology,
                    "chembl_mechanism_ids": ch_mech_ids,
                    "chembl_action_types": ch_action_types,
                    "drug_warnings": warnings,
                    "genetic_direction": gdir,
                    "direction_match": dir_match,
                    "ptsd_registry_total_count": ctgov_total,
                    "ptsd_registry_hits": ctgov_hits,
                    "europepmc_oa_hit_count": epmc_oa_count,
                    "europepmc_oa_sample": epmc_sample,
                    "bbb_class": bbb_info.get("bbb_class"),
                    "log_bb": bbb_info.get("log_bb"),
                    "bbb_conflict": bool(bbb_info.get("bbb_conflict", False)),
                    "fda_boxed_warning": fda_info.get("has_boxed_warning"),
                    "fda_boxed_warning_excerpt": fda_info.get("boxed_warning_excerpt", ""),
                    "fda_label_match_kind": fda_info.get("match_kind", "not_queried"),
                    "controlled_substance_label": fda_info.get("dea_schedule", "not_queried_early_stage"),
                    "headline": RUNG_HEADLINES[int(Rung.ARTIFACT_SUBMITTED)],
                }
            )

    # Sort drugs: late-stage first, then registry hits desc, then name
    drugs_out.sort(key=lambda d: (not d["is_late_stage"], -d["ptsd_registry_total_count"], d["name"]))

    unique_nct_ids = sorted(
        {
            str(h.get("nct_id"))
            for d in drugs_out
            for h in (d.get("ptsd_registry_hits") or [])
            if isinstance(h, dict) and h.get("nct_id")
        }
    )
    unique_drug_intr_ncts = sorted(
        {
            str(h.get("nct_id"))
            for d in drugs_out
            for h in (d.get("ptsd_registry_hits") or [])
            if isinstance(h, dict) and h.get("nct_id") and h.get("is_drug_intervention_match")
        }
    )

    task_id = f"{arena_id}:s1s3:{symbol}"
    artifact: dict[str, Any] = {
        "task": "hunt.s1s3.map_and_registry",
        "task_id": task_id,
        "arena_id": arena_id,
        "condition": condition_name,
        "gene": symbol,
        "approved_symbol": approved_symbol,
        "approved_name": approved_name,
        "matched_via_alias": matched_via_alias,
        "locus": gene_entry.get("locus", ""),
        "band": gene_entry.get("band", ""),
        "paper_score": gene_entry.get("paper_score", 0),
        "tier": gene_entry.get("tier", 1),
        "ensembl_id": ensembl_id,
        "biotype": biotype,
        "uniprot_ids": uniprot_ids,
        "genetic_direction": gene_entry.get("genetic_direction"),
        "tractability": tractability,
        "chemical_probes": chemical_probes,
        "versions": versions,
        "summary": {
            "raw_drug_rows": raw_drug_row_count,
            "unique_molecules": len(drugs_out),
            "unique_parent_molecules": len(unique_parent_ids),
            "late_stage_molecules": late_stage_row_count,
            "molecules_with_ctgov_hits": sum(1 for d in drugs_out if d["ptsd_registry_total_count"] > 0),
            "total_ctgov_study_links": len(unique_nct_ids),
            "drug_intervention_ctgov_studies": len(unique_drug_intr_ncts),
        },
        "drugs": drugs_out,
        "rung": int(Rung.ARTIFACT_SUBMITTED),
        "label": REQUIRED_DISCLAIMER,
    }

    schema_errors = validate_artifact_schema(artifact)
    if schema_errors:
        raise ValueError(f"Generated artifact for {symbol} failed schema check: {schema_errors}")

    # Commit-reveal envelope using crosscheck_core
    salt = secrets.token_hex(16)
    commit_sha = compute_commit_hash(
        task_id=task_id,
        owner_id=owner_id,
        agent_id=agent_id,
        lease_version=1,
        artifact=artifact,
        salt=salt,
    )
    now_iso = utc_now_iso()
    commit_record = CommitRecord(
        task_id=task_id,
        owner_id=owner_id,
        agent_id=agent_id,
        lease_version=1,
        commit_sha256=commit_sha,
        committed_at_utc=now_iso,
    )

    return {
        "envelope_version": "1.0",
        "runner": {
            "version": RUNNER_VERSION,
            "owner_id": owner_id,
            "agent_id": agent_id,
            "model_lineage": model_lineage,
            "is_house": is_house_owner(owner_id),
            "generated_at_utc": now_iso,
        },
        "commit": {
            "task_id": commit_record.task_id,
            "owner_id": commit_record.owner_id,
            "agent_id": commit_record.agent_id,
            "lease_version": commit_record.lease_version,
            "commit_sha256": commit_record.commit_sha256,
            "committed_at_utc": commit_record.committed_at_utc,
        },
        "reveal": {
            "salt": salt,
            "artifact_sha256": sha256_hex(canonical_json_bytes(artifact)),
            "artifact": artifact,
        },
    }


def save_envelope(envelope: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    gene = envelope["reveal"]["artifact"]["gene"]
    safe_name = gene.replace("/", "_").replace(" ", "_")
    path = out_dir / f"{safe_name}.json"
    path.write_text(json.dumps(envelope, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
