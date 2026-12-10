"""Compile verified arena artifacts into a static, attribution-complete site data bundle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from crosscheck_core.ledger import (
    HashChainedLog,
    atomic_write_json,
    verify_chain,
    verify_ledger_head_signature,
)
from crosscheck_core.prediction_ledger import verify_and_score_prediction_ledger
from crosscheck_core.quorum import RUNG_LABELS, Rung

from .genes import load_direction_evidence_map, summarize_gene_signed_direction
from .schema import REQUIRED_DISCLAIMER, RUNG_HEADLINES, VETERANS_CRISIS_LINE, check_ad_safe_text
from .sources import utc_now_iso
from .tribunal import sanitize_public_direction_tally, sync_site_agent_activity


def _sanitize_public_pilot_targets(pilot_targets: dict[str, Any]) -> dict[str, Any]:
    """Redact Gate-0 positive control SMILES/names/IDs from public board.json (Round 8 B-1)."""
    if not isinstance(pilot_targets, dict):
        return {}
    out = dict(pilot_targets)
    clean_pilots: list[dict[str, Any]] = []
    for p in pilot_targets.get("pilots") or []:
        if not isinstance(p, dict):
            continue
        pc = dict(p)
        if isinstance(pc.get("positive_control"), dict):
            pc["positive_control"] = {
                "name": "Blinded broker-private Gate-0 control (withheld from public board)",
                "blinded": True,
            }
        clean_pilots.append(pc)
    out["pilots"] = clean_pilots
    return out


def _sanitize_public_gpu_pilots(pilot_gpu_results: dict[str, Any]) -> dict[str, Any]:
    """Strip control/decoy SMILES, CTRL_/DECOY_ identifiers, and exact numeric control/decoy scores from public board.json (Round 8 B-1 + Round 9 NB-R1)."""
    if not isinstance(pilot_gpu_results, dict) or not pilot_gpu_results:
        return {}
    out = dict(pilot_gpu_results)
    clean_pilots: dict[str, Any] = {}
    for gene, pd in (pilot_gpu_results.get("pilots") or {}).items():
        if not isinstance(pd, dict):
            continue
        p_copy = dict(pd)
        if isinstance(p_copy.get("controls_gnina"), list):
            p_copy["controls_gnina"] = [
                {
                    "id": f"BLINDED_CTRL_{i}",
                    "name": f"Blinded Gate-0 control #{i}",
                    "blinded": True,
                    "score_withheld": True,
                }
                for i, r in enumerate(p_copy["controls_gnina"], start=1)
                if isinstance(r, dict)
            ]
        if isinstance(p_copy.get("decoys_gnina"), list):
            p_copy["decoys_gnina"] = [
                {
                    "id": f"BLINDED_DECOY_{i}",
                    "name": f"Blinded physical decoy #{i}",
                    "blinded": True,
                    "score_withheld": True,
                }
                for i, r in enumerate(p_copy["decoys_gnina"], start=1)
                if isinstance(r, dict)
            ]
        if isinstance(p_copy.get("control_boltz2"), dict):
            p_copy["control_boltz2"] = {
                "id": "BLINDED_CTRL_1",
                "name": "Blinded Gate-0 control #1",
                "blinded": True,
                "score_withheld": True,
                "gate_status": "PASSED_BLINDED",
            }
        if isinstance(p_copy.get("controls_boltz2_with_grm4_counterscreen"), list):
            p_copy["controls_boltz2_with_grm4_counterscreen"] = [
                {
                    "id": f"BLINDED_CTRL_{i}",
                    "name": f"Blinded Gate-0 control #{i}",
                    "blinded": True,
                    "score_withheld": True,
                }
                for i, r in enumerate(p_copy["controls_boltz2_with_grm4_counterscreen"], start=1)
                if isinstance(r, dict)
            ]
        clean_pilots[gene] = p_copy
    out["pilots"] = clean_pilots
    return out


def _project_public_submission(
    sub: dict[str, Any],
    settled_direction_genes: set[str],
) -> dict[str, Any]:
    """Project a tribunal submission for public board.json, blinding unsettled direction signs."""
    ttype = str(sub.get("task_type") or "")
    gene = str(sub.get("gene") or "").upper()
    blind_dir = ttype == "DIRECTION_OF_EFFECT" and gene not in settled_direction_genes

    raw_ver = sub.get("verification")
    ver_out = dict(raw_ver) if isinstance(raw_ver, dict) else raw_ver
    raw_art = (sub.get("reveal") or {}).get("artifact") or {}
    if blind_dir:
        if isinstance(ver_out, dict):
            ver_out["evidence_sign"] = None
            ver_out["grounding_source_ids"] = []
            ver_out["verdict_digest"] = None
            ver_out["blinded_pending_rung3"] = True
        art_out: dict[str, Any] = {
            "gene": raw_art.get("gene"),
            "ensembl_id": raw_art.get("ensembl_id"),
            "proposed_direction": "blinded_pending_rung3",
            "therapeutic_polarity": "blinded_pending_rung3",
            "confidence": raw_art.get("confidence"),
            "evidence_modalities": [],
            "rationale": "Blinded on public board pending Rung-3 quorum.",
            "blinded": True,
        }
    else:
        art_out = {
            k: (
                v.replace("isEssential", "depmap_deprecated_field")
                if isinstance(v, str) and "isEssential" in v
                else v
            )
            for k, v in raw_art.items()
        }

    return {
        "submitted_at_utc": sub.get("submitted_at_utc"),
        "task_id": sub.get("task_id"),
        "task_type": ttype,
        "gene": sub.get("gene"),
        "agent_id": sub.get("agent_id"),
        "owner_id": sub.get("owner_id"),
        "model_family": sub.get("model_family"),
        "is_house": sub.get("is_house"),
        "verifier_passed": sub.get("verifier_passed"),
        "legacy_ungrounded": bool(sub.get("legacy_ungrounded", False)),
        "legacy_regrade_note": sub.get("legacy_regrade_note"),
        "verdict_digest": None if blind_dir else sub.get("verdict_digest"),
        "verdict_digest_blinded": bool(blind_dir),
        "verification": ver_out,
        "artifact": art_out,
    }


def build_board_bundle(
    *,
    arena_dir: Path,
    out_path: Path,
) -> dict[str, Any]:
    """Compile arena manifest, pinned genes, verified artifacts, and audit chain into board.json."""
    arena_meta = json.loads((arena_dir / "arena.json").read_text(encoding="utf-8"))
    pinned = json.loads((arena_dir / "genes_tier1.json").read_text(encoding="utf-8"))
    report_path = arena_dir / "verification_report.json"
    ver_report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    ver_by_gene = {r["gene"]: r for r in ver_report.get("gene_results", [])}

    triage_path = arena_dir / "undrugged_triage.json"
    undrugged_triage = json.loads(triage_path.read_text(encoding="utf-8")) if triage_path.exists() else {}
    triage_by_gene = {t["symbol"]: t for t in undrugged_triage.get("targets", [])}

    dir_ev_path = arena_dir / "direction_evidence.json"
    dir_ev_doc = json.loads(dir_ev_path.read_text(encoding="utf-8")) if dir_ev_path.exists() else {}
    dir_ev_by_gene = load_direction_evidence_map(arena_dir)

    lib_path = arena_dir / "cns_repurposing_library_v1.json"
    cns_library = json.loads(lib_path.read_text(encoding="utf-8")) if lib_path.exists() else {}

    pilots_path = arena_dir / "pilot_targets" / "index.json"
    pilot_targets = json.loads(pilots_path.read_text(encoding="utf-8")) if pilots_path.exists() else {}

    tribunal_q_path = arena_dir / "tribunal_queue.json"
    tribunal_queue = json.loads(tribunal_q_path.read_text(encoding="utf-8")) if tribunal_q_path.exists() else {}
    tribunal_s_path = arena_dir / "tribunal_submissions.json"
    tribunal_subs = json.loads(tribunal_s_path.read_text(encoding="utf-8")) if tribunal_s_path.exists() else {}

    cal_path = arena_dir / "calibration_report.json"
    calibration_report = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else {}
    reg_path = arena_dir / "agent_registry.json"
    agent_registry = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {}

    shards_path = arena_dir / "gpu_shards.json"
    gpu_shards_raw = json.loads(shards_path.read_text(encoding="utf-8")) if shards_path.exists() else {}
    gpu_subs_path = arena_dir / "gpu_submissions.json"
    gpu_subs_raw = json.loads(gpu_subs_path.read_text(encoding="utf-8")) if gpu_subs_path.exists() else {}
    gpu_runs_by_gene: dict[str, int] = {}
    for sub in gpu_subs_raw.get("submissions") or []:
        if isinstance(sub, dict) and sub.get("verifier_passed"):
            g_sym = str(sub.get("gene") or "").upper()
            if g_sym:
                gpu_runs_by_gene[g_sym] = gpu_runs_by_gene.get(g_sym, 0) + 1
    # Compact gpu_shards for static web bundle (group per target + first 44 claimable shards + all paralog screens)
    gpu_shards_bundle: dict[str, Any] = {}
    if gpu_shards_raw:
        by_gene_shards: dict[str, dict[str, Any]] = {}
        for sh in gpu_shards_raw.get("shards") or []:
            g = sh["gene"]
            st = by_gene_shards.setdefault(
                g,
                {
                    "gene": g,
                    "tier": sh.get("tier", 1),
                    "uniprot": sh.get("uniprot"),
                    "shard_count": 0,
                    "open_shards": 0,
                    "completed_runs": gpu_runs_by_gene.get(str(g).upper(), 0),
                    "rung3_shards": 0,
                    "replications_required": sh.get("replications_required", 2),
                    "sample_shard_id": sh["shard_id"],
                    "sample_cli": sh["cli_command"],
                    "experimental_pdb_ids": sh.get("experimental_pdb_ids", []),
                },
            )
            st["shard_count"] += 1
            if sh.get("status") in ("OPEN", "SPEC_OPEN_0_RUNS"):
                st["open_shards"] += 1
            if sh.get("status") == "RUNG_3_VERIFIED":
                st["rung3_shards"] += 1
            st["control_mode"] = (sh.get("injected_controls") or {}).get("control_mode", "DECOY_AND_CONSENSUS_ONLY")
        # Strip blinded_ligands from board.json sample_shards so static site stays lean
        sample_slim = [
            {k: v for k, v in sh.items() if k != "blinded_ligands"}
            for sh in (gpu_shards_raw.get("shards") or [])[:44]
        ]
        gpu_shards_bundle = {
            "broker_version": gpu_shards_raw.get("broker_version"),
            "generated_at_utc": gpu_shards_raw.get("generated_at_utc"),
            "execution_status": gpu_shards_raw.get("execution_status", "SPECIFICATION_ONLY_0_RUNS_COMPLETED"),
            "blinding_status": gpu_shards_raw.get("blinding_status", ""),
            "library_sha256": gpu_shards_raw.get("library_sha256"),
            "library_smi_verified_on_disk": bool(gpu_shards_raw.get("library_smi_verified_on_disk", False)),
            "shard_size": gpu_shards_raw.get("shard_size", 50),
            "counts": gpu_shards_raw.get("counts", {}),
            "submissions_summary": {
                "total_submissions": int(gpu_subs_raw.get("total_submissions", 0)),
                "verified_submissions": int(gpu_subs_raw.get("verified_submissions", 0)),
                "shards_with_submissions": int(gpu_subs_raw.get("shards_with_submissions", 0)),
                "shards_at_rung3": int(gpu_subs_raw.get("shards_at_rung3", 0)),
            },
            "by_target": list(by_gene_shards.values()),
            "sample_shards": sample_slim,
            "paralog_counter_screens": gpu_shards_raw.get("paralog_counter_screens") or [],
        }

    activity_path = arena_dir / "agent_activity.jsonl"
    activity_bundle = sync_site_agent_activity(activity_path, out_path.parent / "agent_activity.json", limit=250)

    # Option A (Round 5 B1): Keep per-gene direction signs blinded across the public site
    # (genes[], drugs[], and recent_submissions[]) until that gene's DIRECTION_OF_EFFECT task
    # settles at Rung-3 independent quorum, so external agents must independently resolve
    # signs from Nievergelt 2024 MOESM4_ESM.xlsx (ST16/ST17/ST20).
    tallies_map = tribunal_subs.get("tallies") or {}
    settled_direction_genes: set[str] = set()
    for t_obj in tribunal_queue.get("tasks") or []:
        if t_obj.get("task_type") != "DIRECTION_OF_EFFECT":
            continue
        tid = str(t_obj.get("task_id") or "")
        tally = tallies_map.get(tid) or {}
        if (
            int(tally.get("granted_rung", 0)) >= int(Rung.CROSS_CHECKED)
            and tally.get("rung3_eligible") is True
            and str(tally.get("status") or "") == "QUORUM_REACHED"
        ):
            settled_direction_genes.add(str(t_obj.get("gene") or "").upper())

    artifacts_dir = arena_dir / "artifacts"
    gene_cards: list[dict[str, Any]] = []

    total_drugs_late = 0
    total_unique_parents = 0
    genes_with_drugs = 0
    genes_with_late_stage = 0
    genes_with_ctgov_hits = 0
    genes_rung2 = 0

    for g in pinned["genes"]:
        symbol = g["symbol"]
        art_path = artifacts_dir / f"{symbol}.json"
        env = json.loads(art_path.read_text(encoding="utf-8")) if art_path.exists() else None
        art = (env or {}).get("reveal", {}).get("artifact", {})
        ver = ver_by_gene.get(symbol, {})

        rung = int(ver.get("granted_rung", art.get("rung", 0)))
        if rung >= int(Rung.MACHINE_CHECKED):
            genes_rung2 += 1

        drugs = art.get("drugs", [])
        summary = art.get("summary", {})
        unique_mols = int(summary.get("unique_molecules", len(drugs)))
        late_mols = int(summary.get("late_stage_molecules", 0))
        ctgov_mols = int(summary.get("molecules_with_ctgov_hits", 0))

        if unique_mols > 0:
            genes_with_drugs += 1
        if late_mols > 0:
            genes_with_late_stage += 1
        if ctgov_mols > 0:
            genes_with_ctgov_hits += 1
        total_drugs_late += late_mols
        total_unique_parents += int(summary.get("unique_parent_molecules", 0))

        triage = triage_by_gene.get(symbol)
        is_direction_settled = symbol.upper() in settled_direction_genes
        if dir_ev_by_gene and symbol in dir_ev_by_gene:
            if is_direction_settled:
                pinned_dir = dict(summarize_gene_signed_direction(symbol, dir_ev_by_gene))
                pinned_dir["blinded"] = False
                pinned_dir["has_pinned_signed_evidence"] = True
            else:
                pinned_dir = {
                    "value": "blinded_pending_rung3",
                    "blinded": True,
                    "grounded": False,
                    "has_pinned_signed_evidence": True,
                    "source_ids": sorted({r["source_id"] for r in dir_ev_by_gene[symbol]}),
                    "source": (
                        "Pinned signed evidence available (Nievergelt 2024 ST16/ST17/ST20) "
                        "— blinded pending Rung-3 quorum"
                    ),
                }
        elif dir_ev_by_gene:
            pinned_dir = {
                "value": "unresolved",
                "blinded": False,
                "grounded": False,
                "has_pinned_signed_evidence": False,
                "source_ids": [],
                "source": "Direction: unresolved — no signed genetic evidence",
            }
        else:
            raw_dir = art.get("genetic_direction") or g.get("genetic_direction") or {}
            raw_val = str(raw_dir.get("value") or "unresolved").lower()
            if raw_val in ("unknown", "unresolved", "") or not is_direction_settled:
                pinned_dir = {
                    "value": "unresolved" if raw_val in ("unknown", "unresolved", "") else "blinded_pending_rung3",
                    "blinded": raw_val not in ("unknown", "unresolved", ""),
                    "grounded": False,
                    "has_pinned_signed_evidence": raw_val not in ("unknown", "unresolved", ""),
                    "source_ids": [],
                    "source": (
                        "Direction: unresolved — no signed genetic evidence"
                        if raw_val in ("unknown", "unresolved", "")
                        else "Pinned signed evidence available — blinded pending Rung-3 quorum"
                    ),
                }
            else:
                pinned_dir = dict(raw_dir)
                pinned_dir["blinded"] = False

        # Update each drug's displayed headline and genetic_direction (blinded pending Rung-3 quorum)
        sanitized_drugs: list[dict[str, Any]] = []
        for d in drugs:
            d_copy = dict(d)
            d_copy["headline"] = RUNG_HEADLINES.get(rung, RUNG_HEADLINES[0])
            d_copy["genetic_direction"] = dict(pinned_dir)
            if pinned_dir.get("blinded"):
                d_copy["direction_match"] = "not_assessable"
            violations = check_ad_safe_text(
                f"{d_copy['headline']} {d_copy.get('mechanism_of_action', '')}", rung=rung
            )
            if violations:
                raise ValueError(f"Ad-safe check failed while building board for {symbol}: {violations}")
            sanitized_drugs.append(d_copy)
        gene_cards.append(
            {
                "symbol": symbol,
                "approved_symbol": art.get("approved_symbol", symbol),
                "approved_name": art.get("approved_name", ""),
                "matched_via_alias": art.get("matched_via_alias"),
                "locus": g.get("locus", ""),
                "band": g.get("band", ""),
                "paper_score": g.get("paper_score", 0),
                "tier": g.get("tier", 1),
                "ensembl_id": art.get("ensembl_id") or g.get("ensembl_id"),
                "biotype": art.get("biotype", ""),
                "uniprot_ids": art.get("uniprot_ids", []),
                "genetic_direction": pinned_dir,
                "supp4_evidence": g.get("supp4_evidence", {}),
                "tractability": art.get("tractability", {}),
                "chemical_probes": art.get("chemical_probes", []),
                "rung": rung,
                "rung_label": RUNG_LABELS.get(Rung(rung), f"Rung {rung}"),
                "headline": RUNG_HEADLINES.get(rung, ""),
                "verifier_passed": bool(ver.get("passed", False)),
                "verifier_warnings": ver.get("warnings", []),
                "commit_sha256": (env or {}).get("commit", {}).get("commit_sha256"),
                "artifact_sha256": (env or {}).get("reveal", {}).get("artifact_sha256"),
                "summary": summary,
                "drugs": sanitized_drugs,
                "undrugged_triage": triage,
            }
        )

    # Sort board: genes with late-stage drugs first, then any drugs, then paper score desc
    gene_cards.sort(
        key=lambda c: (
            -(c["summary"].get("late_stage_molecules", 0)),
            -(c["summary"].get("unique_molecules", 0)),
            -float(c["paper_score"] or 0),
            c["symbol"],
        )
    )

    log = HashChainedLog(arena_dir / "audit_log.jsonl")
    entries = log.read_entries()
    chain_ok, chain_msg = verify_chain(entries)

    head_sig_path = arena_dir / "audit_log_head_signature.json"
    house_pub_path = arena_dir / "house_pubkey.json"
    house_pub_hex = (
        json.loads(house_pub_path.read_text(encoding="utf-8")).get("pubkey_hex")
        if house_pub_path.exists()
        else None
    )
    head_sig_valid = False
    head_sig_meta: dict[str, Any] = {}
    if head_sig_path.exists():
        head_sig_doc = json.loads(head_sig_path.read_text(encoding="utf-8"))
        head_sig_valid, sig_msg = verify_ledger_head_signature(
            entries,
            head_sig_doc,
            expected_pubkey_hex=house_pub_hex,
        )
        sig_block = head_sig_doc.get("signature") or {}
        head_sig_meta = {
            "ed25519_signed": True,
            "signature_valid": head_sig_valid,
            "signature_message": sig_msg,
            "signer_key_id": sig_block.get("key_id"),
            "signer_pubkey_hex": sig_block.get("pubkey_hex"),
            "signature_hex": sig_block.get("signature_hex"),
            "anchor_note": head_sig_doc.get("anchor_note", ""),
        }
    else:
        head_sig_meta = {"ed25519_signed": False, "signature_valid": False}

    # Optional executed GPU pilot results (real GNINA + Boltz-2 + Gate-4 paralog counter-screens)
    pilot_results_dir = arena_dir / "pilot_results"
    pilot_gpu_results: dict[str, Any] = {}
    for cand_name in ("pilot_gpu_results_signed.json", "pilot_gpu_results.json"):
        p_res = pilot_results_dir / cand_name
        if p_res.exists():
            pilot_gpu_results = json.loads(p_res.read_text(encoding="utf-8"))
            break
    if pilot_gpu_results:
        cif_files = sorted(pilot_results_dir.glob("*.cif"))
        if cif_files:
            import shutil as _shutil

            struct_out = out_path.parent / "structures"
            struct_out.mkdir(parents=True, exist_ok=True)
            struct_map: dict[str, str] = {}
            for cf in cif_files:
                _shutil.copy2(cf, struct_out / cf.name)
                struct_map[cf.name] = f"./data/structures/{cf.name}"
            pilot_gpu_results["structure_files"] = struct_map
    if pilot_gpu_results and gpu_shards_bundle:
        pilots_done = len(pilot_gpu_results.get("pilots") or {})
        gpu_shards_bundle.setdefault("counts", {})["executed_pilot_targets"] = pilots_done
        if pilots_done > 0:
            total_primary = int((gpu_shards_bundle.get("counts") or {}).get("primary_shards", 0))
            done_gpu = int((gpu_shards_bundle.get("counts") or {}).get("completed_gpu_runs", 0))
            gpu_shards_bundle["pilot_execution_status"] = (
                f"{pilots_done}_PILOTS_EXECUTED_ON_CUDA_GPU (GNINA + Boltz-2 + Gate-4 Paralog; "
                f"{total_primary} blinded shards open for 2-owner replication, {done_gpu} verified GPU run(s) logged)"
            )

    upstream_hashes_path = arena_dir / "upstream_hashes.json"
    upstream_hashes = json.loads(upstream_hashes_path.read_text(encoding="utf-8")) if upstream_hashes_path.exists() else {}

    # Frontier Charter v3.1: sanitized 129-gene bake-off (blinding unsettled direction signs) + signed Prediction Ledger
    bakeoff_path = arena_dir / "frontier_genetics_bakeoff.json"
    frontier_bakeoff_public: dict[str, Any] = {}
    if bakeoff_path.exists():
        raw_bo = json.loads(bakeoff_path.read_text(encoding="utf-8"))

        def _blind_bo_row(row: dict[str, Any]) -> dict[str, Any]:
            rc = dict(row)
            sym_u = str(rc.get("symbol") or "").upper()
            ds = str(rc.get("direction_sign") or "")
            if ds and ds != "unresolved_hypothesis" and sym_u not in settled_direction_genes:
                rc["direction_sign"] = "blinded_pending_rung3"
                rc["direction_sign_blinded"] = True
            return rc

        frontier_bakeoff_public = {
            "schema_version": raw_bo.get("schema_version"),
            "charter_version": raw_bo.get("charter_version"),
            "generated_at_utc": raw_bo.get("generated_at_utc"),
            "maturity_status": raw_bo.get("maturity_status", "COMPUTATIONAL_HYPOTHESIS"),
            "moesm4_sha256": raw_bo.get("moesm4_sha256"),
            "output_sha256": raw_bo.get("output_sha256"),
            "global_rg_ptsd_mdd": raw_bo.get("global_rg_ptsd_mdd"),
            "st19_dlpfc_sc_smr_stats": raw_bo.get("st19_dlpfc_sc_smr_stats"),
            "st18_dlpfc_cell_enrichment": raw_bo.get("st18_dlpfc_cell_enrichment"),
            "st7_retrodiction_anchor": raw_bo.get("st7_retrodiction_anchor"),
            "alphagenome_guardrails_enforced": raw_bo.get("alphagenome_guardrails_enforced"),
            "bucket_counts": raw_bo.get("bucket_counts"),
            "bakeoff_scoreboard": [_blind_bo_row(r) for r in (raw_bo.get("bakeoff_scoreboard") or [])],
            "exploratory_tier_b_reserve_candidates": [
                _blind_bo_row(r) for r in (raw_bo.get("exploratory_tier_b_reserve_candidates") or [])
            ],
            "ruled_out_genes": raw_bo.get("ruled_out_genes") or [],
        }

    pred_ledger_path = arena_dir / "prediction_ledger.json"
    prediction_ledger_public: dict[str, Any] = {}
    if pred_ledger_path.exists():
        raw_pl = json.loads(pred_ledger_path.read_text(encoding="utf-8"))
        prediction_ledger_public = {
            "schema_version": raw_pl.get("schema_version"),
            "updated_at_utc": raw_pl.get("updated_at_utc"),
            "anti_gaming_controls": raw_pl.get("anti_gaming_controls") or [],
            "scorecard": verify_and_score_prediction_ledger(raw_pl),
            "universes": raw_pl.get("universes") or [],
            "predictions": raw_pl.get("predictions") or [],
        }

    # Charter v3.1 Milestones 1-3 public projections (research-use-only; direction-blinded & compact)
    alphagenome_public: dict[str, Any] = {}
    ag_path = arena_dir / "alphagenome_variant_report.json"
    if ag_path.exists():
        raw_ag = json.loads(ag_path.read_text(encoding="utf-8"))
        alphagenome_public = {
            "schema_version": raw_ag.get("schema_version"),
            "charter_version": raw_ag.get("charter_version"),
            "generated_at_utc": raw_ag.get("generated_at_utc"),
            "maturity_status": raw_ag.get("maturity_status"),
            "research_use_only_notice": raw_ag.get("research_use_only_notice"),
            "charter_v3_1_five_guardrails": raw_ag.get("charter_v3_1_five_guardrails") or [],
            "summary": raw_ag.get("summary") or {},
            "gencode_v46_gene_models": raw_ag.get("gencode_v46_gene_models") or {},
            "key_causal_attribution_findings": raw_ag.get("key_causal_attribution_findings") or [],
            "locus_rollups": raw_ag.get("locus_rollups") or [],
        }

    track_a_autopsy_public: dict[str, Any] = {}
    ta_path = arena_dir / "track_a_crhr1_autopsy.json"
    if ta_path.exists():
        track_a_autopsy_public = json.loads(ta_path.read_text(encoding="utf-8"))

    retrodiction_public: dict[str, Any] = {}
    ret_path = arena_dir / "retrodiction_freeze2_to_freeze3.json"
    if ret_path.exists():
        retrodiction_public = json.loads(ret_path.read_text(encoding="utf-8"))

    flagship_gpu_results_public: dict[str, Any] = {}
    fgpu_path = arena_dir / "flagship_enrichment_gpu_results.json"
    if fgpu_path.exists():
        raw_fgpu = json.loads(fgpu_path.read_text(encoding="utf-8"))
        # Project aggregate metrics only (strip individual ligand/complex IDs so Gate-0 control tokens remain blinded)
        clean_dock: dict[str, Any] = {}
        for g_sym, dr in (raw_fgpu.get("docking") or {}).items():
            if not isinstance(dr, dict):
                continue
            clean_dock[g_sym] = {
                k: ({mk: mv for mk, mv in v.items() if mk != "top_5_ids"} if isinstance(v, dict) else v)
                for k, v in dr.items()
            }
        raw_b2 = raw_fgpu.get("boltz2") or {}
        clean_b2_targets: dict[str, Any] = {}
        for g_sym, br in (raw_b2.get("by_target") or {}).items():
            if isinstance(br, dict):
                clean_b2_targets[g_sym] = {k: v for k, v in br.items() if k != "complexes"}
        flagship_gpu_results_public = {
            "schema_version": raw_fgpu.get("schema_version"),
            "universe_id": raw_fgpu.get("universe_id"),
            "manifest_sha256": raw_fgpu.get("manifest_sha256"),
            "completed_at_utc": raw_fgpu.get("completed_at_utc"),
            "total_elapsed_sec": raw_fgpu.get("total_elapsed_sec"),
            "gpu_info": raw_fgpu.get("gpu_info"),
            "gnina_version": raw_fgpu.get("gnina_version"),
            "gnina_sha256_verified": raw_fgpu.get("gnina_sha256_verified"),
            "docking": clean_dock,
            "boltz2": {
                "status": raw_b2.get("status"),
                "completed_at_utc": raw_b2.get("completed_at_utc"),
                "gpu_info": raw_b2.get("gpu_info"),
                "by_target": clean_b2_targets,
            },
            "adjudications": raw_fgpu.get("adjudications") or {},
            "runpod_audit": raw_fgpu.get("runpod_audit") or {},
            "runpod_boltz2_phase2_audit": raw_fgpu.get("runpod_boltz2_phase2_audit") or {},
        }

    flagship_benchmarks_public: dict[str, Any] = {}
    fb_path = arena_dir / "flagship_enrichment_benchmarks.json"
    if fb_path.exists():
        raw_fb = json.loads(fb_path.read_text(encoding="utf-8"))
        runpod_spend = float((flagship_gpu_results_public.get("runpod_audit") or {}).get("dollars_spent_usd", raw_fb.get("runpod_spend_incurred_usd", 0.0)))
        flagship_benchmarks_public = {
            "schema_version": raw_fb.get("schema_version"),
            "charter_version": raw_fb.get("charter_version"),
            "stage": raw_fb.get("stage"),
            "prediction_universe_id": raw_fb.get("prediction_universe_id"),
            "generated_at_utc": raw_fb.get("generated_at_utc"),
            "maturity_status": "EXECUTED_ON_CUDA_GPU" if flagship_gpu_results_public else raw_fb.get("maturity_status"),
            "runpod_spend_incurred_usd": round(runpod_spend, 6),
            "decoy_matching_protocol": raw_fb.get("decoy_matching_protocol") or {},
            "manifest_sha256": raw_fb.get("manifest_sha256"),
            "targets": [
                {
                    "gene": t.get("gene"),
                    "bakeoff_rank": t.get("bakeoff_rank"),
                    "linked_prediction_id": t.get("linked_prediction_id"),
                    "receptor_spec": {
                        "pdb_id": (t.get("receptor_spec") or {}).get("pdb_id"),
                        "resolution_angstrom": (t.get("receptor_spec") or {}).get("resolution_angstrom"),
                        "pocket_center_angstrom": (t.get("receptor_spec") or {}).get("pocket_center_angstrom"),
                        "pocket_box_angstrom": (t.get("receptor_spec") or {}).get("pocket_box_angstrom"),
                        "cns_paralog_counter_screen": (t.get("receptor_spec") or {}).get("cns_paralog_counter_screen"),
                    },
                    "alphagenome_causal_attribution_note": t.get("alphagenome_causal_attribution_note"),
                    "charter_v3_1_gate_thresholds": t.get("charter_v3_1_gate_thresholds"),
                    "counts": t.get("counts"),
                }
                for t in (raw_fb.get("targets") or [])
            ],
        }

    # Compute live, accurate arena status & subtitle so board.json never lags behind executed runs
    arena_out = dict(arena_meta)
    reg_agent_cnt = len((agent_registry or {}).get("agents") or [])
    exec_pilot_cnt = len(((pilot_gpu_results or {}).get("pilots") or {}))
    gpu_runs_cnt = int((gpu_shards_bundle.get("counts") or {}).get("completed_gpu_runs", 0))
    verified_trib_cnt = int(tribunal_subs.get("verified_submissions", 0))
    rung3_cnt = int(tribunal_subs.get("tasks_at_rung3", 0))
    total_genes_cnt = len(gene_cards)
    t1_cnt = sum(1 for c in gene_cards if int(c.get("tier", 1)) == 1)
    t2_cnt = sum(1 for c in gene_cards if int(c.get("tier", 1)) == 2)
    arena_out["subtitle"] = (
        f"Season 1 Alpha · 43 prioritized Tier-1 genes from Nievergelt et al. (2024) "
        f"({t1_cnt} Tier-1 rows + {t2_cnt} Tier-2 rows = {total_genes_cnt}-gene working set) · "
        f"Rung-2 verified board, Ed25519 review queue & {exec_pilot_cnt} executed GPU pilots + open replication specs"
    )
    arena_out["status"] = (
        f"Season 1 Alpha · Rung-2 target-triage board ({reg_agent_cnt} registered agent{'s' if reg_agent_cnt != 1 else ''}, "
        f"{verified_trib_cnt} verified tribunal checks, {rung3_cnt} Rung-3 tasks, "
        f"{exec_pilot_cnt} CUDA GPU pilots + {gpu_runs_cnt} shard runs; Ed25519-signed)"
    )

    bundle: dict[str, Any] = {
        "schema_version": "1.1",
        "built_at_utc": utc_now_iso(),
        "arena": arena_out,
        "disclaimer": REQUIRED_DISCLAIMER,
        "crisis_line": VETERANS_CRISIS_LINE,
        "versions": ver_report.get("versions", arena_meta.get("pinned_versions", {})),
        "upstream_hashes": upstream_hashes,
        "reconciliation_note": pinned.get("reconciliation_note", ""),
        "counts": {
            "total_genes": len(gene_cards),
            "tier1_genes": sum(1 for c in gene_cards if int(c.get("tier", 1)) == 1),
            "tier2_genes": sum(1 for c in gene_cards if int(c.get("tier", 1)) == 2),
            "tier2_pool": pinned.get("counts", {}).get("tier2_rows", 0),
            "genes_rung2_verified": genes_rung2,
            "genes_with_any_drug": genes_with_drugs,
            "genes_with_late_stage_drug": genes_with_late_stage,
            "genes_with_ctgov_ptsd_hits": genes_with_ctgov_hits,
            "total_late_stage_drug_rows": total_drugs_late,
            "total_unique_parent_molecules": total_unique_parents,
            "tribunal_tasks_total": (tribunal_queue.get("counts") or {}).get("total_tasks", 0),
            "tribunal_submissions_verified": tribunal_subs.get("verified_submissions", 0),
            "gpu_submissions_verified": int(gpu_subs_raw.get("verified_submissions", 0)),
            "gpu_shards_total": (gpu_shards_bundle.get("counts") or {}).get("primary_shards", 0),
            "paralog_counter_screens_total": (gpu_shards_bundle.get("counts") or {}).get("paralog_counter_screen_jobs", 0),
        },
        "quality_gates": {
            "positive_controls": ver_report.get("positive_controls", {}),
            "honeypots": ver_report.get("honeypots", {}),
            "calibration": calibration_report,
            "agent_registry": agent_registry,
            "audit_chain": {
                "valid": chain_ok,
                "message": chain_msg,
                "entries": len(entries),
                "head_sha256": entries[-1].entry_sha256 if entries else None,
                **head_sig_meta,
            },
        },
        "tribunal": {
            "counts": tribunal_queue.get("counts", {}),
            "direction_evidence_summary": {
                "source_citation": dir_ev_doc.get("source_citation"),
                "source_file_sha256": dir_ev_doc.get("source_file_sha256"),
                "sign_convention": dir_ev_doc.get("sign_convention"),
                "accepted_source_ids": dir_ev_doc.get("accepted_source_ids", []),
                "signs_blinded_pending_rung3": True,
                "settled_direction_genes": sorted(settled_direction_genes),
                "counts": dir_ev_doc.get("counts", {}),
            },
            "rung3_governance_note": (
                "Rung 3 is advisory unless operator owner attestation & explicit per-owner promotion are recorded "
                "in broker_private/owner_attestations.json and audit_log.jsonl."
            ),
            "submissions_summary": {
                "total_submissions": tribunal_subs.get("total_submissions", 0),
                "verified_submissions": tribunal_subs.get("verified_submissions", 0),
                "tasks_with_submissions": tribunal_subs.get("tasks_with_submissions", 0),
                "tasks_at_rung3": tribunal_subs.get("tasks_at_rung3", 0),
            },
            # Omit redundant raw context blobs from static web bundle (kept in arenas/<id>/tribunal_queue.json)
            # and redact invertible winning_digest on unsettled DIRECTION_OF_EFFECT tasks.
            "tasks": [
                {
                    **{k: v for k, v in t.items() if k != "context"},
                    **(
                        {"quorum": sanitize_public_direction_tally(t.get("quorum"), task_type=t.get("task_type"))}
                        if isinstance(t.get("quorum"), dict)
                        else {}
                    ),
                }
                for t in (tribunal_queue.get("tasks") or [])
            ],
            "recent_submissions": [
                _project_public_submission(s, settled_direction_genes)
                for s in (tribunal_subs.get("submissions") or [])[-30:]
            ],
        },
        "gpu_shards": gpu_shards_bundle,
        "agent_activity": {
            **activity_bundle,
            "events": list((activity_bundle.get("events") or [])[:60]),
            "embedded_limit": 60,
        },
        # Deduplicate undrugged_triage: full per-gene triage lives once inside genes[].undrugged_triage
        "undrugged_triage": {
            "triaged_at_utc": undrugged_triage.get("triaged_at_utc"),
            "sources": undrugged_triage.get("sources", {}),
            "counts": undrugged_triage.get("counts", {}),
        },
        "cns_library": cns_library,
        "pilot_targets": _sanitize_public_pilot_targets(pilot_targets),
        "executed_gpu_pilots": _sanitize_public_gpu_pilots(pilot_gpu_results),
        "frontier_genetics_bakeoff": frontier_bakeoff_public,
        "prediction_ledger": prediction_ledger_public,
        "alphagenome_variant_report": alphagenome_public,
        "track_a_crhr1_autopsy": track_a_autopsy_public,
        "retrodiction_freeze2_to_freeze3": retrodiction_public,
        "flagship_enrichment_benchmarks": flagship_benchmarks_public,
        "flagship_enrichment_gpu_results": flagship_gpu_results_public,
        "genes": gene_cards,
    }

    atomic_write_json(out_path, bundle, compact=True)
    return bundle
