"""Command-line interface for the Swarm Hunt pipeline."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from crosscheck_core.canonical import make_commit_reveal
from crosscheck_core.ledger import (
    HashChainedLog,
    atomic_write_json,
    sign_ledger_head,
    verify_ledger_head_signature,
)
from crosscheck_core.signing import (
    generate_ed25519_keypair,
    key_id_from_pubkey,
    public_key_from_seed,
    sign_canonical_payload,
)

from .builder import build_board_bundle
from .calibration import (
    generate_external_calibration_exam,
    grade_external_agent_calibration,
    run_calibration_and_update_registry,
)
from .genes import (
    SUPP_DATA_4_CITATION,
    SUPP_TABLES_MOESM4_CITATION,
    backfill_genes_ensembl_and_direction,
    download_supp_data_4,
    download_supp_tables_moesm4,
    load_direction_evidence_map,
    parse_direction_evidence_from_moesm4,
    parse_ptsd_genes_from_xlsx,
    save_pinned_genes,
)
from .gpu_broker import build_gpu_shards, submit_gpu_shard_envelope
from .library import build_cns_repurposing_library
from .pilots import generate_pilot_packages
from .runner import run_gene_task, save_envelope
from .schema import REQUIRED_DISCLAIMER, VETERANS_CRISIS_LINE
from .sources import GENE_SYMBOL_ALIASES, SourceClient, utc_now_iso, utc_today
from .tribunal import (
    build_tribunal_queue,
    regrade_direction_submissions,
    run_tribunal_batch,
    submit_tribunal_envelope,
)
from .undrugged import triage_undrugged_arena
from .verifier import (
    VERIFIER_VERSION,
    generate_honeypots,
    run_positive_controls,
    verify_envelope,
)

DEFAULT_ROOT = Path(__file__).resolve().parents[2]


def _default_arena_manifest(versions: dict[str, str]) -> dict[str, Any]:
    return {
        "arena_id": "ptsd_2024",
        "title": "PTSD Gene-to-Drug Evidence Board",
        "subtitle": (
            "Season 1 Alpha · 43 prioritized Tier-1 genes from Nievergelt et al. (2024) "
            "(47 Tier-1 rows + 82 Tier-2 rows in Supp Data 4 = 129-gene working set) · "
            "Rung-2 verified snapshot, local review queue & unexecuted GPU protocol specs"
        ),
        "condition": "PTSD",
        "status": (
            "Season 1 Alpha · Static Rung-2 target-triage snapshot (1 House baseline agent, "
            "0 Rung-3 tasks, 0 GPU runs completed; unsigned local CLI prototype)"
        ),
        "funding_model": "Non-commercial open science (ad-free v1; $0 static hosting on Cloudflare Pages)",
        "rung_cap": 3,
        "output_license": "CC BY-SA 4.0 (satisfies ChEMBL CC BY-SA 3.0 share-alike; no PGC summary statistics redistributed)",
        "disclaimer": REQUIRED_DISCLAIMER,
        "crisis_line": VETERANS_CRISIS_LINE,
        "pinned_versions": versions,
        "attributions": [
            {
                "name": "Nievergelt et al. (2024) Supplementary Data 4 & Supp. Tables 16/17/20",
                "license": "Nature Genetics 56:792-808 · US Government work (PD in US; PGC summary stats NOT hosted)",
                "url": "https://www.nature.com/articles/s41588-024-01707-9",
            },
            {
                "name": "Open Targets Platform",
                "license": "CC0 1.0 (Open Targets-produced annotations; Broad DepMap excluded per 2026-12-09 Option 2 decision)",
                "url": "https://platform.opentargets.org/",
            },
            {
                "name": "ChEMBL (ChEMBL_37)",
                "license": "CC BY-SA 3.0 (https://www.ebi.ac.uk/chembl/ · derived outputs published under CC BY-SA 4.0)",
                "url": "https://www.ebi.ac.uk/chembl/",
            },
            {
                "name": "gnomAD v4 (LOF Constraint LOEUF via Open Targets)",
                "license": "CC0 1.0 (paired with CC BY 4.0 IMPC mouse lethality for TIER_C_CONSTRAINT_LIABILITY)",
                "url": "https://gnomad.broadinstitute.org/",
            },
            {
                "name": "GTEx Portal (Adult Brain Expression TPM via Open Targets)",
                "license": "GTEx Open Access Summary Data (dbGaP phs000424 · filtered/derived by adult brain region)",
                "url": "https://gtexportal.org/",
            },
            {
                "name": "IMPC / MGI (Mouse Knockout Phenotypes via Open Targets)",
                "license": "CC BY 4.0 (filtered/summarized for behavior & lethality flags)",
                "url": "https://www.mousephenotype.org/",
            },
            {
                "name": "ClinicalTrials.gov API v2",
                "license": "US Government Public Domain (NOTICE: data shown were modified/derived from ClinicalTrials.gov; dated snapshot)",
                "url": "https://clinicaltrials.gov/",
            },
            {
                "name": "openFDA Drug Labels & FAERS",
                "license": "CC0 1.0 (NOTICE: not for clinical decisions; FAERS does not establish causation; label regex != DEA registry)",
                "url": "https://open.fda.gov/",
            },
            {
                "name": "B3DB (Blood-Brain Barrier Database)",
                "license": "CC0 1.0 (Meng et al. 2021; compiled from 50 literature sources with known conflicts flagged on dossiers)",
                "url": "https://github.com/theochem/B3DB",
            },
            {
                "name": "AlphaFold Protein Structure DB (v6)",
                "license": "CC BY 4.0 (Google DeepMind / EMBL-EBI · derived summary pLDDT/coverage)",
                "url": "https://alphafold.ebi.ac.uk/",
            },
            {
                "name": "RCSB PDB",
                "license": "CC0 1.0",
                "url": "https://www.rcsb.org/",
            },
            {
                "name": "UniProtKB",
                "license": "CC BY 4.0 (UniProt Consortium · derived domain/TM boundaries)",
                "url": "https://www.uniprot.org/",
            },
            {
                "name": "Europe PMC Open Access Subset",
                "license": "Filtered strictly to SA-compatible licenses (CC0, CC BY, CC BY-SA); CC BY-NC/ND excluded",
                "url": "https://europepmc.org/",
            },
        ],
    }


def cmd_pin_genes(root: Path, arena_id: str, *, max_tier: int = 2) -> Path:
    xlsx_path = root / "data" / "cache" / "MOESM8_ESM.xlsx"
    if not xlsx_path.exists():
        print(f"Downloading Supplementary Data 4 to {xlsx_path}...")
        download_supp_data_4(xlsx_path)

    parsed = parse_ptsd_genes_from_xlsx(xlsx_path, max_tier=max_tier)
    # Document the empirical 43 vs 47 Tier-1 breakdown (plus Tier-2 expansion) clearly
    t1_genes = [g for g in parsed["genes"] if int(g.get("tier", 1)) == 1]
    x_chr = [g["symbol"] for g in t1_genes if str(g.get("band", "")).startswith("X")]
    loci_map: dict[str, list[str]] = {}
    for g in t1_genes:
        for tok in str(g.get("locus", "")).split(","):
            tok = tok.strip()
            if tok:
                loci_map.setdefault(tok, []).append(g["symbol"])
    shared_loci = {k: v for k, v in loci_map.items() if len(v) > 1}
    alias_str = ", ".join(f"{k} -> {v}" for k, v in sorted(GENE_SYMBOL_ALIASES.items()))
    parsed["reconciliation_note"] = (
        f"Supplementary Data 4 ('All Genes') marks {parsed['counts']['tier1_rows']} unique rows as Tier 1 "
        f"and {parsed['counts']['tier2_rows']} unique rows as Tier 2 ({parsed['counts']['selected_genes']} total pinned), "
        f"whereas the paper abstract reports 43 Tier-1 genes. "
        f"Empirical observations in Tier 1: {len(x_chr)} genes are on chrX ({', '.join(x_chr)}), "
        f"4 loci are shared across pairs of Tier-1 genes ({shared_loci}), and legacy symbols are resolved via "
        f"HGNC-verified aliases ({alias_str}; remaining clone-based lncRNAs/readthroughs stay explicitly unmapped). "
        f"Arena includes all Tier 1..{max_tier} rows and clearly tags every gene's tier."
    )
    out_path = root / "arenas" / arena_id / "genes_tier1.json"
    save_pinned_genes(parsed, out_path)
    print(
        f"Pinned {parsed['counts']['selected_genes']} genes "
        f"(Tier 1={parsed['counts']['tier1_rows']}, Tier 2 included={parsed['counts']['selected_genes'] - parsed['counts']['tier1_rows']}) -> {out_path}"
    )
    return out_path


def cmd_build_direction_evidence(root: Path, arena_id: str) -> dict[str, Any]:
    """Parse signed ST16/ST17/ST20 effects from MOESM4_ESM.xlsx, hash-pin in arena.json, and backfill genes_tier1.json."""
    from crosscheck_core.canonical import canonical_json_bytes, sha256_hex

    arena_dir = root / "arenas" / arena_id
    genes_path = arena_dir / "genes_tier1.json"
    if not genes_path.exists():
        cmd_pin_genes(root, arena_id)

    xlsx_path = root / "data" / "cache" / "MOESM4_ESM.xlsx"
    if not xlsx_path.exists():
        print(f"Downloading Nievergelt et al. (2024) Supplementary Tables (MOESM4_ESM.xlsx) to {xlsx_path}...")
        download_supp_tables_moesm4(xlsx_path)

    pinned = json.loads(genes_path.read_text(encoding="utf-8"))
    pinned_symbols = {str(g.get("symbol") or "").strip() for g in pinned.get("genes") or [] if g.get("symbol")}

    # Collect known ensembl_ids from artifacts/*.json and genes_tier1.json
    ensg_map: dict[str, str] = {}
    for g in pinned.get("genes") or []:
        if g.get("symbol") and g.get("ensembl_id"):
            ensg_map[str(g["symbol"]).strip().upper()] = str(g["ensembl_id"]).strip()
    art_dir = arena_dir / "artifacts"
    if art_dir.exists():
        for af in sorted(art_dir.glob("*.json")):
            try:
                art = json.loads(af.read_text(encoding="utf-8")).get("reveal", {}).get("artifact", {})
            except Exception:
                continue
            sym = str(art.get("gene") or af.stem).strip().upper()
            if art.get("ensembl_id"):
                ensg_map[sym] = str(art["ensembl_id"]).strip()

    doc = parse_direction_evidence_from_moesm4(
        xlsx_path,
        pinned_symbols=pinned_symbols,
        ensembl_by_symbol=ensg_map,
    )
    out_path = arena_dir / "direction_evidence.json"
    atomic_write_json(out_path, doc, indent=2)
    doc_sha = sha256_hex(canonical_json_bytes(doc))

    bf = backfill_genes_ensembl_and_direction(arena_dir, direction_doc=doc)

    # Hash-pin direction_evidence.json and MOESM4_ESM.xlsx inside arena.json
    manifest_path = arena_dir / "arena.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        pv = manifest.setdefault("pinned_versions", {})
        pv["direction_evidence_source"] = SUPP_TABLES_MOESM4_CITATION
        pv["moesm4_sha256"] = doc["source_file_sha256"]
        pv["direction_evidence_sha256"] = doc_sha
        # Ensure Broad DepMap attribution is removed from arena.json as well
        manifest["attributions"] = [
            a for a in (manifest.get("attributions") or [])
            if "depmap" not in str(a.get("name", "")).lower()
        ]
        atomic_write_json(manifest_path, manifest, indent=2)

    regrade = regrade_direction_submissions(arena_dir)
    c = doc["counts"]
    print(
        f"Built signed direction_evidence.json -> {out_path} "
        f"(rows={c['total_rows']}, signed_genes={c['genes_with_signed_evidence']}, "
        f"up={c['genes_up']}, down={c['genes_down']}, conflicts={c['genes_conflicting']}, "
        f"sha256={doc_sha[:12]}...)"
    )
    print(
        f"Backfilled genes_tier1.json: ensembl_ids={bf['genes_with_ensembl_id']}/{bf['genes_total']} "
        f"(+{bf['backfilled_ensembl_ids']}), regraded_legacy_ungrounded={regrade['regraded_legacy_ungrounded']}"
    )
    return doc


def cmd_run(root: Path, arena_id: str, *, limit: int | None = None, no_cache: bool = False) -> dict[str, str]:
    arena_dir = root / "arenas" / arena_id
    genes_path = arena_dir / "genes_tier1.json"
    if not genes_path.exists():
        cmd_pin_genes(root, arena_id)

    pinned = json.loads(genes_path.read_text(encoding="utf-8"))
    client = SourceClient(cache_dir=root / "data" / "cache" / "api", use_cache=not no_cache)

    ot_ver = client.open_targets_version()
    ch_status = client.chembl_status()
    today = utc_today()
    versions = {
        "gene_list": SUPP_DATA_4_CITATION,
        "open_targets": ot_ver,
        "chembl": str(ch_status.get("chembl_db_version", "unknown")),
        "chembl_release_date": str(ch_status.get("chembl_release_date", "")),
        "ctgov_snapshot": today,
        "europepmc_snapshot": today,
        "openfda_snapshot": today,
        "b3db_snapshot": f"B3DB_classification.tsv ({today})",
        "alphafold_db": "v6",
        "rcsb_pdb_snapshot": today,
        "uniprot_snapshot": today,
    }

    manifest_path = arena_dir / "arena.json"
    atomic_write_json(manifest_path, _default_arena_manifest(versions), indent=2)

    genes = pinned["genes"][:limit] if limit else pinned["genes"]
    artifacts_dir = arena_dir / "artifacts"
    print(
        f"Running S1+S3 for {len(genes)} genes "
        f"(Open Targets {versions['open_targets']}, {versions['chembl']}, CT.gov {versions['ctgov_snapshot']})..."
    )

    for idx, g in enumerate(genes, start=1):
        env = run_gene_task(
            client=client,
            arena_id=arena_id,
            condition_name="PTSD",
            gene_entry=g,
            versions=versions,
        )
        save_envelope(env, artifacts_dir)
        s = env["reveal"]["artifact"]["summary"]
        print(
            f"  [{idx:02d}/{len(genes):02d}] {g['symbol']:<14} "
            f"ensg={str(env['reveal']['artifact']['ensembl_id']):<16} "
            f"drugs={s['unique_molecules']:<3} late={s['late_stage_molecules']:<3} "
            f"ctgov_drugs={s['molecules_with_ctgov_hits']}"
        )

    # Persist content-addressed upstream HTTP response hashes & B3DB SHA-256
    up_summary = client.get_upstream_hash_summary()
    atomic_write_json(arena_dir / "upstream_hashes.json", up_summary, indent=2)
    if up_summary.get("b3db_tsv_sha256"):
        versions["b3db_tsv_sha256"] = str(up_summary["b3db_tsv_sha256"])
    versions["upstream_responses_hashed"] = str(up_summary.get("total_responses_hashed", 0))
    atomic_write_json(manifest_path, _default_arena_manifest(versions), indent=2)
    return versions


def cmd_verify(root: Path, arena_id: str, *, no_cache: bool = False) -> dict[str, Any]:
    arena_dir = root / "arenas" / arena_id
    manifest = json.loads((arena_dir / "arena.json").read_text(encoding="utf-8"))
    versions = manifest["pinned_versions"]
    artifacts_dir = arena_dir / "artifacts"
    client = SourceClient(cache_dir=root / "data" / "cache" / "api", use_cache=not no_cache)

    print("1) Running positive controls (SLC6A4, ADRA1A)...")
    pos_controls = run_positive_controls(client=client, versions=versions)
    print(f"   Positive controls passed: {pos_controls['all_passed']}")

    print("2) Verifying gene artifacts (Rung 2)...")
    gene_results: list[dict[str, Any]] = []
    honeypot_base: dict[str, Any] | None = None
    audit_log = HashChainedLog(arena_dir / "audit_log.jsonl")
    dir_ev_map = load_direction_evidence_map(arena_dir) or None

    for art_file in sorted(artifacts_dir.glob("*.json")):
        env = json.loads(art_file.read_text(encoding="utf-8"))
        ver = verify_envelope(env, client=client, verify_live_apis=True, direction_evidence_by_gene=dir_ev_map)
        gene_results.append(ver.to_dict())
        if ver.passed and env["reveal"]["artifact"]["gene"] == "GRIA1":
            honeypot_base = env
        elif honeypot_base is None and ver.passed and env["reveal"]["artifact"]["drugs"]:
            honeypot_base = env

    passed_count = sum(1 for r in gene_results if r["passed"])
    print(f"   Verified {passed_count}/{len(gene_results)} artifacts at Rung 2.")

    print("3) Running 5-honeypot catch test...")
    hp_results: list[dict[str, Any]] = []
    if honeypot_base is not None:
        for hp_name, hp_env in generate_honeypots(honeypot_base):
            hp_ver = verify_envelope(hp_env, client=client, verify_live_apis=True)
            caught = not hp_ver.passed
            hp_results.append(
                {
                    "honeypot": hp_name,
                    "caught": caught,
                    "failures": list(hp_ver.failures),
                }
            )
    hp_caught = sum(1 for r in hp_results if r["caught"])
    print(f"   Honeypots caught: {hp_caught}/{len(hp_results)}")

    report = {
        "verified_at_utc": utc_now_iso(),
        "verifier_version": VERIFIER_VERSION,
        "arena_id": arena_id,
        "versions": versions,
        "positive_controls": pos_controls,
        "honeypots": {
            "total": len(hp_results),
            "caught": hp_caught,
            "all_caught": len(hp_results) > 0 and hp_caught == len(hp_results),
            "results": hp_results,
        },
        "summary": {
            "total_artifacts": len(gene_results),
            "passed_rung2": passed_count,
            "failed": len(gene_results) - passed_count,
        },
        "gene_results": gene_results,
    }

    report_path = arena_dir / "verification_report.json"
    atomic_write_json(report_path, report, indent=2)

    # Append a summary entry committing cryptographically to all 47 artifact digests & report hash
    from crosscheck_core.canonical import canonical_json_bytes, sha256_hex

    artifact_digests = {r["gene"]: r["artifact_sha256"] for r in gene_results}
    batch_payload = {
        "verifier_version": VERIFIER_VERSION,
        "versions": versions,
        "summary": report["summary"],
        "positive_controls_ok": pos_controls["all_passed"],
        "honeypots_all_caught": report["honeypots"]["all_caught"],
        "artifact_digests": artifact_digests,
        "report_sha256": sha256_hex(canonical_json_bytes(report)),
    }
    audit_log.append(
        event_type="RUNG2_VERIFICATION_BATCH",
        arena_id=arena_id,
        task_id=f"{arena_id}:batch:{versions['ctgov_snapshot']}",
        payload=batch_payload,
        summary={
            "passed_rung2": passed_count,
            "total_artifacts": len(gene_results),
            "positive_controls_ok": pos_controls["all_passed"],
            "honeypots_caught": f"{hp_caught}/{len(hp_results)}",
            "open_targets": versions["open_targets"],
            "chembl": versions["chembl"],
            "verifier_version": VERIFIER_VERSION,
        },
    )
    print(f"Saved verification report -> {report_path}")
    return report


def cmd_triage_undrugged(root: Path, arena_id: str, *, no_cache: bool = False) -> dict[str, Any]:
    arena_dir = root / "arenas" / arena_id
    client = SourceClient(cache_dir=root / "data" / "cache" / "api", use_cache=not no_cache)
    print("Triaging undrugged targets (AlphaFold DB v6 + RCSB PDB + CC0 gnomAD LOEUF + CC BY IMPC lethality)...")
    res = triage_undrugged_arena(arena_dir=arena_dir, client=client)
    c = res["counts"]
    print(
        f"Triaged {c['total_undrugged']} undrugged targets: "
        f"Tier A (Ready to Dock)={c['tier_a_ready_to_dock']}, "
        f"Tier B (Boltz-2 Gap)={c['tier_b_boltz_gap']}, "
        f"Demoted Constraint/Lethality={c['tier_c_constraint_liability']}, "
        f"Low/Unmapped={c['tier_c_low_tractability']}, "
        f"Mouse PTSD/Behavior Hits={c['with_mouse_behavior_hit']}"
    )
    return res


def cmd_build_library(root: Path, arena_id: str, *, no_cache: bool = False) -> dict[str, Any]:
    arena_dir = root / "arenas" / arena_id
    client = SourceClient(cache_dir=root / "data" / "cache" / "api", use_cache=not no_cache)
    print("Building CNS_REPURPOSING_LIBRARY_V1 from ChEMBL 37 + B3DB + CNS desirability...")
    res = build_cns_repurposing_library(client=client, out_dir=arena_dir)
    c = res["counts"]
    print(
        f"Built CNS_REPURPOSING_LIBRARY_V1: {c['curated_total']} compounds "
        f"(Phase 4 approved={c['phase_4_approved']}, empirical BBB+={c['empirical_bbb_plus']}, "
        f"BBB-={c['empirical_bbb_minus']}, 4-param MPO>=3.0={c['high_cns_desirability_4param_ge_3_0']}, "
        f"sha256={res['smi_sha256'][:12]}...)"
    )
    return res


def cmd_build_pilots(root: Path, arena_id: str, *, no_cache: bool = False) -> dict[str, Any]:
    arena_dir = root / "arenas" / arena_id
    client = SourceClient(cache_dir=root / "data" / "cache" / "api", use_cache=not no_cache)
    print("Generating domain-sliced Triple-Gate GPU pilot specs (non-essential Tier-A pilots)...")
    res = generate_pilot_packages(client=client, arena_dir=arena_dir)
    for p in res["pilots"]:
        ds = p["domain_slice"]
        print(
            f"  Pilot {p['gene']:<8} ({p['uniprot']}): slice={ds['label']} ({ds['slice_length_aa']} aa / {p['full_length_aa']} full), "
            f"PDBs={len(p['structures']['experimental_pdb_ids'])}, YAML={p['boltz2_control_yaml']}"
        )
    return res


def cmd_build_tribunal(
    root: Path,
    arena_id: str,
    *,
    run_house_seed: bool = True,
    limit: int = 16,
    reset_trace: bool = False,
    no_cache: bool = False,
) -> dict[str, Any]:
    arena_dir = root / "arenas" / arena_id
    q = build_tribunal_queue(arena_dir=arena_dir, arena_id=arena_id)
    print(
        f"Built Rung-3 Tribunal & Red-Team Queue: {q['counts']['total_tasks']} work units "
        f"({q['counts']['by_type']})"
    )
    if run_house_seed:
        client = SourceClient(cache_dir=root / "data" / "cache" / "api", use_cache=not no_cache)
        subs = run_tribunal_batch(
            arena_dir=arena_dir,
            client=client,
            agent_id="swarm-hunt-house-v1",
            owner_id="swarm-hunt-house",
            model_family="deterministic_house",
            is_house=True,
            limit=limit,
            reset_trace=reset_trace,
        )
        print(
            f"House baseline completed {subs['verified_submissions']}/{subs['total_submissions']} verified submissions "
            f"(capped at Rung 2 until >=3 independent owners / >=2 model families reach Rung 3 quorum)."
        )
    return q


def cmd_run_calibration(
    root: Path,
    arena_id: str,
    *,
    agent_id: str = "swarm-hunt-house-v1",
    owner_id: str = "swarm-hunt-house",
    model_family: str = "deterministic_house",
    is_house: bool = True,
    exam_responses_path: Path | None = None,
    exam_out_path: Path | None = None,
    private_bank_path: Path | None = None,
    no_cache: bool = False,
) -> dict[str, Any]:
    arena_dir = root / "arenas" / arena_id
    if not is_house:
        if exam_responses_path is not None:
            resp_doc = json.loads(exam_responses_path.read_text(encoding="utf-8"))
            print(f"Grading development-harness calibration exam for {agent_id} ({owner_id} / {model_family})...")
            rep = grade_external_agent_calibration(
                arena_dir=arena_dir,
                agent_id=agent_id,
                owner_id=owner_id,
                model_family=model_family,
                exam_response_doc=resp_doc,
            )
            print(
                f"Development harness graded (capped <= 100 milli PROBATION; never promotes): "
                f"controls={rep['controls_score']}, "
                f"honeypots={rep['honeypots_caught']}/{rep['honeypots_total']}, "
                f"quorum_weight={rep['quorum_weight_milli']} milli ({rep['trust_tier']})"
            )
            return rep
        out_exam = exam_out_path or (arena_dir / f"calibration_exam_{agent_id}.json")
        exam = generate_external_calibration_exam(
            arena_dir=arena_dir,
            out_exam_path=out_exam,
            private_bank_path=private_bank_path,
        )
        print(
            f"Generated freshly perturbed development-harness calibration exam ({exam['exam_id']}, mode={exam['exam_mode']}) -> {out_exam}\n"
            f"NOTE: Development harness only — capped <= 100 milli PROBATION regardless of score.\n"
            f"Grade via:\n"
            f"  python -m swarm_hunt run-calibration --external --agent-id {agent_id} "
            f"--owner-id {owner_id} --model-family {model_family} --exam-responses <RESPONSES.json>"
        )
        return exam

    manifest = json.loads((arena_dir / "arena.json").read_text(encoding="utf-8"))
    versions = manifest["pinned_versions"]
    client = SourceClient(cache_dir=root / "data" / "cache" / "api", use_cache=not no_cache)
    print(f"Running House 20-honeypot + expanded clinical/failure self-audit for {agent_id} ({owner_id})...")
    rep = run_calibration_and_update_registry(
        arena_dir=arena_dir,
        client=client,
        versions=versions,
        agent_id=agent_id,
        owner_id=owner_id,
        model_family=model_family,
        is_house=True,
    )
    print(
        f"Calibration complete: controls={rep['controls']['all_passed']}, "
        f"honeypots={rep['honeypots']['caught']}/{rep['honeypots']['total']}, "
        f"quorum_weight={rep['quorum_weight_milli']} milli ({rep['trust_tier']})"
    )
    return rep


def cmd_submit_tribunal(
    root: Path,
    arena_id: str,
    *,
    envelope_path: Path,
    model_family: str,
    no_cache: bool = False,
) -> dict[str, Any]:
    arena_dir = root / "arenas" / arena_id
    client = SourceClient(cache_dir=root / "data" / "cache" / "api", use_cache=not no_cache)
    envelope = json.loads(envelope_path.read_text(encoding="utf-8"))
    print(f"Verifying & ingesting external sealed tribunal envelope {envelope_path} (model={model_family})...")
    res = submit_tribunal_envelope(
        arena_dir=arena_dir,
        envelope=envelope,
        client=client,
        model_family=model_family,
        is_house=False,
        verify_live_apis=True,
    )
    cmd_build_site(root, arena_id)
    print(
        f"External submission ingested: {res['verified_submissions']}/{res['total_submissions']} verified, "
        f"{res['tasks_at_rung3']} tasks at Rung 3."
    )
    return res


def cmd_build_gpu_shards(root: Path, arena_id: str, *, shard_size: int = 50) -> dict[str, Any]:
    arena_dir = root / "arenas" / arena_id
    doc = build_gpu_shards(arena_dir=arena_dir, shard_size=shard_size)
    c = doc["counts"]
    print(
        f"Built Sharded GPU Specifications (0 runs completed): {c['primary_shards']} 50-ligand shards across "
        f"{c['tier_a_targets']} Tier-A targets ({c['shards_with_target_control']} target-control + "
        f"{c['shards_decoy_consensus_only']} decoy/consensus-only; {c['total_replicated_gpu_runs_needed']} replicated runs needed) "
        f"+ {c['paralog_counter_screen_jobs']} Gate-4 paralog counter-screens"
    )
    return doc


def cmd_submit_gpu_shard(
    root: Path,
    arena_id: str,
    *,
    envelope_path: Path,
    gpu_stack: str = "gnina_boltz2_v1",
) -> dict[str, Any]:
    arena_dir = root / "arenas" / arena_id
    envelope = json.loads(envelope_path.read_text(encoding="utf-8"))
    print(f"Verifying & ingesting sealed GPU shard envelope {envelope_path} (stack={gpu_stack})...")
    res = submit_gpu_shard_envelope(
        arena_dir=arena_dir,
        envelope=envelope,
        gpu_stack=gpu_stack,
    )
    cmd_build_site(root, arena_id)
    print(
        f"GPU shard submission processed: shard={res['shard_id']}, passed={res['verifier_passed']}, "
        f"verified_total={res['verified_submissions']}/{res['total_submissions']}, "
        f"shards_at_rung3={res['shards_at_rung3']}"
    )
    if res["failures"]:
        print(f"  Verification failures: {res['failures']}")
    return res


def cmd_agent_run(
    root: Path,
    arena_id: str,
    *,
    agent_id: str,
    owner_id: str,
    model_family: str,
    is_house: bool = True,
    task_id: str | None = None,
    limit: int = 4,
    no_cache: bool = False,
) -> dict[str, Any]:
    arena_dir = root / "arenas" / arena_id
    client = SourceClient(cache_dir=root / "data" / "cache" / "api", use_cache=not no_cache)
    print(
        f"Running deterministic baseline runner: agent={agent_id} owner={owner_id} "
        "(capped as House <=200 milli; use `submit-tribunal` for independent external AI verdicts)..."
    )
    res = run_tribunal_batch(
        arena_dir=arena_dir,
        client=client,
        agent_id=agent_id,
        owner_id=owner_id,
        model_family=model_family,
        is_house=True,
        task_ids=[task_id] if task_id else None,
        limit=limit,
        enforce_house_for_programmatic=True,
    )
    cmd_build_site(root, arena_id)
    print(
        f"Baseline session complete: {res['verified_submissions']} total verified submissions, "
        f"{res['tasks_at_rung3']} tasks at Rung 3. Live trace updated in site/data/agent_activity.json."
    )
    return res


def cmd_serve(
    root: Path,
    arena_id: str = "ptsd_2024",
    host: str = "127.0.0.1",
    port: int = 8787,
    cors_origin: str | None = None,
    public_url: str | None = None,
    allowed_hosts: list[str] | None = None,
    registration_token: str | None = None,
    require_registration_token: bool = False,
    allow_open_registration: bool = False,
    trust_proxy_headers: bool = False,
    require_owner_attestation: bool = False,
) -> None:
    """Serve site/ + mandatory-Ed25519 Live Intake API & SSE stream."""
    from .server import run_live_server

    eff_token = registration_token or os.environ.get("SWARM_HUNT_REGISTRATION_TOKEN") or None
    run_live_server(
        root=root,
        arena_id=arena_id,
        host=host,
        port=port,
        cors_origin=cors_origin,
        public_url=public_url,
        allowed_hosts=allowed_hosts,
        registration_token=eff_token,
        require_registration_token=require_registration_token,
        allow_open_registration=allow_open_registration,
        trust_proxy_headers=trust_proxy_headers,
        require_owner_attestation=require_owner_attestation,
    )


def cmd_attest_owner(
    root: Path,
    arena_id: str,
    *,
    owner_id: str,
    attested_model_family: str,
    vetted_by: str,
    method: str,
    allowed_pubkey_hex: str | None = None,
    note: str = "",
) -> dict[str, Any]:
    """Create or update an operator owner attestation in broker_private/owner_attestations.json."""
    from .server import attest_owner

    arena_dir = root / "arenas" / arena_id
    res = attest_owner(
        arena_dir,
        owner_id=owner_id,
        attested_model_family=attested_model_family,
        vetted_by=vetted_by,
        method=method,
        allowed_pubkey_hex=allowed_pubkey_hex,
        note=note,
    )
    print(
        f"Attested owner={res['owner_id']} (attestation_id={res['attestation_id']}, "
        f"attested_model_family={res['attested_model_family']}, vetted_by={res['vetted_by']}) -> {res['attestations_file']}"
    )
    return res


def cmd_promote_owner(
    root: Path,
    arena_id: str,
    *,
    owner_id: str,
    weight_milli: int,
    vetted_by: str,
    reason: str = "",
) -> dict[str, Any]:
    """Explicitly promote an attested owner's voting weight (100..1000 milli) with ledger audit trail."""
    from .server import promote_owner

    arena_dir = root / "arenas" / arena_id
    res = promote_owner(
        arena_dir,
        owner_id=owner_id,
        weight_milli=weight_milli,
        vetted_by=vetted_by,
        reason=reason,
    )
    print(
        f"Promoted attested owner={res['owner_id']} to weight={res['promoted_weight_milli']} milli "
        f"(vetted_by={res['vetted_by']}, updated_agents={res['updated_agents']}); logged OWNER_PROMOTION."
    )
    return res


def cmd_mint_token(
    root: Path,
    arena_id: str,
    *,
    owner_id: str,
    agent_id: str | None = None,
    max_uses: int = 1,
    note: str = "",
) -> dict[str, Any]:
    """Mint an out-of-band, owner-scoped registration token (hashed on disk in broker_private/)."""
    from .server import mint_registration_token

    arena_dir = root / "arenas" / arena_id
    res = mint_registration_token(
        arena_dir,
        owner_id=owner_id,
        agent_id=agent_id,
        max_uses=max_uses,
        note=note,
    )
    print(f"Minted registration token {res['token_id']} for owner={res['owner_id']} (agent={res['agent_id'] or '*'}, max_uses={res['max_uses']})")
    print(f"  token: {res['token']}")
    print(f"  hash stored in: {res['tokens_file']} (gitignored)")
    return res


def _ensure_house_ed25519_key(arena_dir: Path) -> tuple[str, str]:
    """Load or generate the local House Ed25519 keypair (private seed stays inside gitignored broker_private/)."""
    priv_path = arena_dir / "broker_private" / "house_ed25519.key.json"
    pub_path = arena_dir / "house_pubkey.json"
    if priv_path.exists():
        raw = json.loads(priv_path.read_text(encoding="utf-8"))
        seed_hex = str(raw["seed_hex"])
        pub_hex = public_key_from_seed(seed_hex)
    else:
        seed_hex, pub_hex = generate_ed25519_keypair()
        priv_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            priv_path,
            {
                "algorithm": "Ed25519-RFC8032",
                "owner_id": "swarm-hunt-house",
                "agent_id": "swarm-hunt-house-v1",
                "key_id": key_id_from_pubkey(pub_hex),
                "pubkey_hex": pub_hex,
                "seed_hex": seed_hex,
                "created_at_utc": utc_now_iso(),
            },
            indent=2,
        )
    if not pub_path.exists():
        atomic_write_json(
            pub_path,
            {
                "algorithm": "Ed25519-RFC8032",
                "owner_id": "swarm-hunt-house",
                "agent_id": "swarm-hunt-house-v1",
                "key_id": key_id_from_pubkey(pub_hex),
                "pubkey_hex": pub_hex,
            },
            indent=2,
        )
    return seed_hex, pub_hex


def cmd_keygen(root: Path, arena_id: str, *, owner_id: str, agent_id: str) -> dict[str, str]:
    """Generate a CSPRNG RFC 8032 Ed25519 contributor keypair (private seed in gitignored broker_private/keys/)."""
    arena_dir = root / "arenas" / arena_id
    seed_hex, pub_hex = generate_ed25519_keypair()
    kid = key_id_from_pubkey(pub_hex)
    safe_agent = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in agent_id)
    key_path = arena_dir / "broker_private" / "keys" / f"{safe_agent}.ed25519.key.json"
    key_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        key_path,
        {
            "algorithm": "Ed25519-RFC8032",
            "owner_id": owner_id,
            "agent_id": agent_id,
            "key_id": kid,
            "pubkey_hex": pub_hex,
            "seed_hex": seed_hex,
            "created_at_utc": utc_now_iso(),
        },
        indent=2,
    )
    print(f"Generated RFC 8032 Ed25519 keypair for {agent_id} ({owner_id})")
    print(f"  key_id:      {kid}")
    print(f"  pubkey_hex:  {pub_hex}")
    print(f"  private key: {key_path} (gitignored — NEVER commit)")
    return {"key_id": kid, "pubkey_hex": pub_hex, "private_key_path": str(key_path)}


def cmd_sign_ledger_head(root: Path, arena_id: str) -> dict[str, Any]:
    """Sign the current hash-chained audit_log.jsonl head using the local House Ed25519 key."""
    arena_dir = root / "arenas" / arena_id
    log = HashChainedLog(arena_dir / "audit_log.jsonl")
    entries = log.read_entries()
    seed_hex, pub_hex = _ensure_house_ed25519_key(arena_dir)
    signed = sign_ledger_head(entries, arena_id=arena_id, seed_hex=seed_hex)
    ok, msg = verify_ledger_head_signature(entries, signed, expected_pubkey_hex=pub_hex)
    if not ok:
        raise RuntimeError(f"Self-check failed on signed ledger head: {msg}")
    out_path = arena_dir / "audit_log_head_signature.json"
    atomic_write_json(out_path, signed, indent=2)
    print(f"Signed audit ledger head -> {out_path} ({msg})")
    return signed


def cmd_seal_pilot_results(root: Path, arena_id: str) -> dict[str, Any]:
    """Commit-reveal seal + Ed25519-sign executed GPU pilot results and append to audit_log.jsonl."""
    import secrets as _secrets

    arena_dir = root / "arenas" / arena_id
    res_dir = arena_dir / "pilot_results"
    raw_path = res_dir / "pilot_gpu_results.json"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing executed pilot results: {raw_path}")
    raw_doc = json.loads(raw_path.read_text(encoding="utf-8"))
    seed_hex, pub_hex = _ensure_house_ed25519_key(arena_dir)

    gpu_str = str((raw_doc.get("execution_environment") or {}).get("gpu") or "").lower()
    gpu_slug = (
        "h100" if "h100" in gpu_str else
        "a100" if "a100" in gpu_str else
        "g4" if ("rtx" in gpu_str or "blackwell" in gpu_str or "pro 6000" in gpu_str) else
        "l4" if "l4" in gpu_str else
        "t4" if "t4" in gpu_str else
        "gpu"
    )
    salt = _secrets.token_hex(16)
    commit_rec, reveal_rec = make_commit_reveal(
        task_id=f"{arena_id}:gpu_pilots:PEBP1_GRM8_GRM4",
        owner_id="swarm-hunt-house",
        agent_id=f"swarm-hunt-colab-{gpu_slug}-v1",
        lease_version=1,
        artifact=raw_doc,
        salt=salt,
    )
    commit_dict = commit_rec.to_dict()
    sig_block = sign_canonical_payload(seed_hex, commit_dict, domain="swarm-hunt:commit:v1")

    signed_doc = dict(raw_doc)
    signed_doc["commit"] = commit_dict
    signed_doc["reveal_salt"] = salt
    signed_doc["artifact_sha256"] = reveal_rec.artifact_sha256
    signed_doc["ed25519_signature"] = sig_block

    out_path = res_dir / "pilot_gpu_results_signed.json"
    atomic_write_json(out_path, signed_doc, indent=2)

    audit_log = HashChainedLog(arena_dir / "audit_log.jsonl")
    pilots_meta = {
        k: {
            "pdb_id": v.get("pdb_id"),
            "ligands_scored": v.get("gnina_ligands_scored"),
            "top_hit": (v.get("top_candidates") or [{}])[0].get("name"),
            "top_boltz2_iptm": (v.get("top_candidates") or [{}])[0].get("boltz2_iptm"),
            "csv_sha256": v.get("csv_sha256"),
        }
        for k, v in (raw_doc.get("pilots") or {}).items()
    }
    audit_log.append(
        event_type="EXECUTED_GPU_PILOT_BATCH",
        arena_id=arena_id,
        task_id=commit_rec.task_id,
        payload={
            "commit_sha256": commit_rec.commit_sha256,
            "artifact_sha256": reveal_rec.artifact_sha256,
            "ed25519_key_id": sig_block["key_id"],
            "ed25519_pubkey_hex": pub_hex,
            "pilots": pilots_meta,
            "gate0_slc6a4_auc": (raw_doc.get("gate0_clinical_benchmark_slc6a4") or {}).get("roc_auc_cnnscore"),
        },
        summary={
            "gpu": (raw_doc.get("execution_environment") or {}).get("gpu"),
            "pilots": sorted(pilots_meta.keys()),
            "commit_sha256": commit_rec.commit_sha256[:16],
            "ed25519_key_id": sig_block["key_id"],
        },
    )
    print(
        f"Sealed & Ed25519-signed GPU pilot results -> {out_path} "
        f"(key_id={sig_block['key_id']}, pilots={sorted(pilots_meta.keys())})"
    )
    return signed_doc


def cmd_build_site(root: Path, arena_id: str) -> Path:
    arena_dir = root / "arenas" / arena_id
    if (arena_dir / "audit_log.jsonl").exists():
        cmd_sign_ledger_head(root, arena_id)
    out_path = root / "site" / "data" / "board.json"
    bundle = build_board_bundle(arena_dir=arena_dir, out_path=out_path)
    print(
        f"Built static board bundle -> {out_path} "
        f"({bundle['counts']['total_genes']} total genes: "
        f"{bundle['counts']['tier1_genes']} Tier-1 + {bundle['counts']['tier2_genes']} Tier-2, "
        f"{bundle['counts']['genes_with_any_drug']} with drugs, "
        f"{bundle['counts']['genes_rung2_verified']} Rung-2 verified, "
        f"{bundle['counts']['tribunal_tasks_total']} tribunal tasks, "
        f"{bundle['counts']['gpu_shards_total']} GPU shards)"
    )
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="swarm-hunt", description="Swarm Hunt PTSD Gene-to-Drug pipeline")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Project root directory")
    parser.add_argument("--arena", default="ptsd_2024", help="Arena ID (default: ptsd_2024)")
    parser.add_argument("--no-cache", action="store_true", help="Disable local API cache")

    sub = parser.add_subparsers(dest="command", required=True)
    p_pin = sub.add_parser("pin-genes", help="Download and pin Tier-1 (and Tier-2) genes from Supp Data 4")
    p_pin.add_argument("--max-tier", type=int, default=2, choices=[1, 2], help="Max tier to include (default: 2 = 129 genes)")

    p_run = sub.add_parser("run", help="Run S1+S3 tasks for pinned genes")
    p_run.add_argument("--limit", type=int, default=None, help="Limit number of genes (for quick smoke tests)")

    sub.add_parser("build-direction-evidence", help="Parse signed ST16/ST17/ST20 direction evidence from MOESM4_ESM.xlsx and hash-pin it")
    sub.add_parser("verify", help="Run positive controls, Rung-2 verification, and 5-honeypot catch suite")
    sub.add_parser("triage-undrugged", help="Triage undrugged targets (AlphaFold + PDB + GTEx brain + paralogs + gnomAD LOEUF + IMPC lethality)")
    sub.add_parser("build-library", help="Build pinned CNS_REPURPOSING_LIBRARY_V1 from ChEMBL 37 + B3DB + CNS desirability")
    sub.add_parser("build-pilots", help="Generate domain-sliced Triple-Gate pilot specs & Boltz-2 YAMLs")

    p_trib = sub.add_parser("build-tribunal", help="Build Rung-3 Tribunal & Red-Team task queue + House baseline")
    p_trib.add_argument("--no-seed", action="store_true", help="Build queue without running House baseline seed")
    p_trib.add_argument("--limit", type=int, default=16, help="Number of baseline tasks to execute")
    p_trib.add_argument("--reset-trace", action="store_true", help="Reset agent_activity.jsonl before seeding clean trace")

    p_cal = sub.add_parser("run-calibration", help="Run House 20-honeypot self-audit or dev-harness external exam (capped <= 100m PROBATION)")
    p_cal.add_argument("--agent-id", default="swarm-hunt-house-v1")
    p_cal.add_argument("--owner-id", default="swarm-hunt-house")
    p_cal.add_argument("--model-family", default="deterministic_house")
    p_cal.add_argument("--external", action="store_true", help="Generate or grade dev-harness external exam (capped <= 100 milli PROBATION)")
    p_cal.add_argument("--exam-responses", type=Path, default=None, help="JSON file of external agent exam verdicts to grade")
    p_cal.add_argument("--exam-out", type=Path, default=None, help="Output path for generated blinded exam JSON")
    p_cal.add_argument("--private-bank", type=Path, default=None, help="Optional private held-out case bank JSON stored outside the repo")

    p_sub = sub.add_parser("submit-tribunal", help="Verify and ingest an external AI agent's sealed commit-reveal tribunal envelope")
    p_sub.add_argument("--envelope", type=Path, required=True, help="Path to sealed RFC 8785 commit-reveal JSON envelope")
    p_sub.add_argument("--model-family", required=True, help="Model family (e.g. claude, gemini, gpt, llama)")

    p_sh = sub.add_parser("build-gpu-shards", help="Generate deterministic 50-ligand GPU shard specs + Gate-4 paralog counter-screens")
    p_sh.add_argument("--shard-size", type=int, default=50)

    p_sub_gpu = sub.add_parser("submit-gpu-shard", help="Verify and ingest a sealed GPU shard commit-reveal envelope")
    p_sub_gpu.add_argument("--envelope", type=Path, required=True, help="Path to sealed GPU shard commit-reveal JSON envelope")
    p_sub_gpu.add_argument("--gpu-stack", default="gnina_boltz2_v1", help="GPU tool stack identifier (default: gnina_boltz2_v1)")

    p_ag = sub.add_parser("agent-run", help="Run deterministic House baseline tasks with live trace (capped <=200 milli)")
    p_ag.add_argument("--agent-id", required=True)
    p_ag.add_argument("--owner-id", required=True)
    p_ag.add_argument("--model-family", required=True)
    p_ag.add_argument("--task-id", default=None, help="Specific task_id to claim")
    p_ag.add_argument("--limit", type=int, default=4, help="Number of tasks to execute if --task-id omitted")
    p_ag.add_argument("--house", action="store_true", help="Mark as House agent (always enforced for deterministic runner)")

    p_srv = sub.add_parser("serve", help="Serve the Live Agent Workbench + mandatory-Ed25519 Intake API & SSE stream")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1; pass 0.0.0.0 for LAN/remote)")
    p_srv.add_argument("--port", type=int, default=8787, help="Bind port (default 8787)")
    p_srv.add_argument("--cors-origin", default=None, help="Optional Access-Control-Allow-Origin header (single, comma-separated, or *)")
    p_srv.add_argument("--public-url", default=None, help="Public/tunnel base URL (logged at startup and auto-added to CORS origins)")
    p_srv.add_argument("--allowed-hosts", default=None, help="Optional comma-separated Host header allowlist")
    p_srv.add_argument("--registration-token", default=None, help="Shared out-of-band registration token (or set SWARM_HUNT_REGISTRATION_TOKEN)")
    p_srv.add_argument("--require-registration-token", action="store_true", help="Require out-of-band registration token even on loopback (recommended behind a tunnel)")
    p_srv.add_argument("--allow-open-registration", action="store_true", help="Allow tokenless registration on loopback only (refused on non-loopback hosts)")
    p_srv.add_argument("--trust-proxy-headers", action="store_true", help="Opt-in: trust X-Forwarded-For only behind a reverse proxy that strips/overwrites it (OFF by default)")
    p_srv.add_argument("--require-owner-attestation", action="store_true", help="Require operator owner attestation in broker_private/owner_attestations.json on registration")

    p_tok = sub.add_parser("mint-token", help="Mint an owner-scoped out-of-band registration token for an external agent")
    p_tok.add_argument("--owner-id", required=True, help="Owner ID bound to this invite token (prevents multi-owner Sybil registration)")
    p_tok.add_argument("--agent-id", default=None, help="Optional agent ID lock for this token")
    p_tok.add_argument("--max-uses", type=int, default=1, help="Maximum new registrations allowed with this token (default 1)")
    p_tok.add_argument("--note", default="", help="Optional operator note stored alongside the hashed token")

    p_att = sub.add_parser("attest-owner", help="Create/update an operator owner attestation in broker_private/owner_attestations.json")
    p_att.add_argument("--owner-id", required=True, help="Vetted external owner_id")
    p_att.add_argument("--attested-model-family", required=True, help="Operator-attested model family for this owner")
    p_att.add_argument("--vetted-by", required=True, help="Operator name/handle who performed out-of-band vetting")
    p_att.add_argument("--method", required=True, help="Out-of-band verification method (e.g. direct_video_and_key_exchange)")
    p_att.add_argument("--pubkey-hex", default=None, help="Optional pre-registered 64-hex Ed25519 public key")
    p_att.add_argument("--note", default="", help="Optional operator note")

    p_prom = sub.add_parser("promote-owner", help="Explicitly promote an attested owner's quorum weight (100..1000 milli) and log OWNER_PROMOTION")
    p_prom.add_argument("--owner-id", required=True, help="Attested owner_id to promote")
    p_prom.add_argument("--weight-milli", type=int, required=True, help="Promoted voting weight in thousandths (100..1000)")
    p_prom.add_argument("--vetted-by", required=True, help="Operator name/handle authorizing promotion")
    p_prom.add_argument("--reason", default="", help="Justification / live verified track record summary")

    p_kg = sub.add_parser("keygen", help="Generate a CSPRNG RFC 8032 Ed25519 keypair (private seed in broker_private/keys/)")
    p_kg.add_argument("--owner-id", required=True)
    p_kg.add_argument("--agent-id", required=True)

    sub.add_parser("sign-ledger-head", help="Sign audit_log.jsonl head checkpoint with House Ed25519 key")
    sub.add_parser("seal-pilot-results", help="Commit-reveal seal & Ed25519-sign executed GPU pilot results")
    p_fbo = sub.add_parser("frontier-bakeoff", help="Run Charter v3.1 129-gene MOESM4/LAVA/GTEx/GRCh38 bake-off")
    p_fbo.add_argument("--no-gtex", action="store_true", help="Skip live GTEx Portal API v2 calls")
    sub.add_parser("track-a-autopsy", help="Build Charter v3.1 Track A CRHR1 CRF1-antagonist clinical trial autopsy")
    p_ret = sub.add_parser("retrodiction-2019", help="Run strictly leakage-clean 2019 Freeze-2 -> 2024 Freeze-3 retrodiction")
    p_ret.add_argument("--sumstats", type=Path, default=None, help="Path to 2019 pts_eur_freeze2_overall.results.gz")
    p_ret.add_argument("--permutations", type=int, default=100, help="Negative-control permutation count (default 100)")
    sub.add_parser("prediction-ledger-status", help="Verify Ed25519 signatures and score the Public Prediction Ledger")
    sub.add_parser("build-site", help="Compile verified outputs into site/data/board.json")

    p_all = sub.add_parser("all", help="Run full pipeline across all engines and build site")
    p_all.add_argument("--limit", type=int, default=None, help="Limit number of genes")
    p_all.add_argument("--max-tier", type=int, default=2, choices=[1, 2], help="Max tier to include (default: 2 = 129 genes)")

    args = parser.parse_args(argv)
    if args.command == "pin-genes":
        cmd_pin_genes(args.root, args.arena, max_tier=args.max_tier)
    elif args.command == "build-direction-evidence":
        cmd_build_direction_evidence(args.root, args.arena)
    elif args.command == "run":
        cmd_run(args.root, args.arena, limit=args.limit, no_cache=args.no_cache)
    elif args.command == "verify":
        cmd_verify(args.root, args.arena, no_cache=args.no_cache)
    elif args.command == "triage-undrugged":
        cmd_triage_undrugged(args.root, args.arena, no_cache=args.no_cache)
    elif args.command == "build-library":
        cmd_build_library(args.root, args.arena, no_cache=args.no_cache)
    elif args.command == "build-pilots":
        cmd_build_pilots(args.root, args.arena, no_cache=args.no_cache)
    elif args.command == "build-tribunal":
        cmd_build_tribunal(
            args.root,
            args.arena,
            run_house_seed=not args.no_seed,
            limit=args.limit,
            reset_trace=args.reset_trace,
            no_cache=args.no_cache,
        )
    elif args.command == "run-calibration":
        cmd_run_calibration(
            args.root,
            args.arena,
            agent_id=args.agent_id,
            owner_id=args.owner_id,
            model_family=args.model_family,
            is_house=not args.external,
            exam_responses_path=args.exam_responses,
            exam_out_path=args.exam_out,
            private_bank_path=args.private_bank,
            no_cache=args.no_cache,
        )
    elif args.command == "submit-tribunal":
        cmd_submit_tribunal(
            args.root,
            args.arena,
            envelope_path=args.envelope,
            model_family=args.model_family,
            no_cache=args.no_cache,
        )
    elif args.command == "build-gpu-shards":
        cmd_build_gpu_shards(args.root, args.arena, shard_size=args.shard_size)
    elif args.command == "submit-gpu-shard":
        cmd_submit_gpu_shard(args.root, args.arena, envelope_path=args.envelope, gpu_stack=args.gpu_stack)
    elif args.command == "agent-run":
        cmd_agent_run(
            args.root,
            args.arena,
            agent_id=args.agent_id,
            owner_id=args.owner_id,
            model_family=args.model_family,
            is_house=args.house,
            task_id=args.task_id,
            limit=args.limit,
            no_cache=args.no_cache,
        )
    elif args.command == "serve":
        allowed = [h.strip() for h in args.allowed_hosts.split(",") if h.strip()] if args.allowed_hosts else None
        cmd_serve(
            args.root,
            arena_id=args.arena,
            host=args.host,
            port=args.port,
            cors_origin=args.cors_origin,
            public_url=args.public_url,
            allowed_hosts=allowed,
            registration_token=args.registration_token,
            require_registration_token=args.require_registration_token,
            allow_open_registration=args.allow_open_registration,
            trust_proxy_headers=args.trust_proxy_headers,
            require_owner_attestation=args.require_owner_attestation,
        )
    elif args.command == "mint-token":
        cmd_mint_token(
            args.root,
            args.arena,
            owner_id=args.owner_id,
            agent_id=args.agent_id,
            max_uses=args.max_uses,
            note=args.note,
        )
    elif args.command == "attest-owner":
        cmd_attest_owner(
            args.root,
            args.arena,
            owner_id=args.owner_id,
            attested_model_family=args.attested_model_family,
            vetted_by=args.vetted_by,
            method=args.method,
            allowed_pubkey_hex=args.pubkey_hex,
            note=args.note,
        )
    elif args.command == "promote-owner":
        cmd_promote_owner(
            args.root,
            args.arena,
            owner_id=args.owner_id,
            weight_milli=args.weight_milli,
            vetted_by=args.vetted_by,
            reason=args.reason,
        )
    elif args.command == "keygen":
        cmd_keygen(args.root, args.arena, owner_id=args.owner_id, agent_id=args.agent_id)
    elif args.command == "sign-ledger-head":
        cmd_sign_ledger_head(args.root, args.arena)
    elif args.command == "seal-pilot-results":
        cmd_seal_pilot_results(args.root, args.arena)
    elif args.command == "frontier-bakeoff":
        from .genetics_frontier import run_frontier_genetics_bakeoff

        doc = run_frontier_genetics_bakeoff(root=args.root, arena_id=args.arena, query_gtex_live=not args.no_gtex)
        cmd_build_site(args.root, args.arena)
        top3 = ", ".join(f"{r['symbol']}({r['total_100']})" for r in (doc.get("bakeoff_scoreboard") or [])[:3])
        print(f"Frontier bake-off complete: buckets={doc['bucket_counts']} top3=[{top3}]")
    elif args.command == "track-a-autopsy":
        from .track_a_autopsy import build_track_a_crhr1_autopsy

        doc = build_track_a_crhr1_autopsy(args.root / "arenas" / args.arena)
        cmd_build_site(args.root, args.arena)
        print(
            f"Track A CRHR1 autopsy complete: trials={len(doc['clinical_trials_reviewed'])} "
            f"pillars={len(doc['failure_mechanism_taxonomy'])} sha={doc['artifact_sha256'][:16]}"
        )
    elif args.command == "retrodiction-2019":
        from .retrodiction_2019 import run_freeze2_to_freeze3_retrodiction

        sumstats = args.sumstats or (args.root / "data" / "cache" / "freeze2_2019" / "pts_eur_freeze2_overall.results.gz")
        doc = run_freeze2_to_freeze3_retrodiction(
            sumstats_gz=sumstats,
            moesm4_xlsx=args.root / "data" / "cache" / "MOESM4_ESM.xlsx",
            out_path=args.root / "arenas" / args.arena / "retrodiction_freeze2_to_freeze3.json",
            n_permutations=args.permutations,
        )
        cmd_build_site(args.root, args.arena)
        m2 = doc["models"]["M2_freeze2_polygenic_architecture_2019_only"]
        print(
            f"2019->2024 retrodiction complete: bins={doc['dataset_summary']['eval_bins_after_excluding_prior_gwas']} "
            f"M2_AUC={m2['roc_auc']} BSS={m2['brier_skill_score_bss']} "
            f"neg_ctrl_ok={doc['negative_control_permutation']['passed_zero_leakage_sanity']}"
        )
    elif args.command == "prediction-ledger-status":
        from crosscheck_core.prediction_ledger import load_prediction_ledger, verify_and_score_prediction_ledger

        pl_path = args.root / "arenas" / args.arena / "prediction_ledger.json"
        sc = verify_and_score_prediction_ledger(load_prediction_ledger(pl_path, arena_id=args.arena))
        print(json.dumps(sc, indent=2))
    elif args.command == "build-site":
        cmd_build_site(args.root, args.arena)
    elif args.command == "all":
        cmd_pin_genes(args.root, args.arena, max_tier=args.max_tier)
        cmd_run(args.root, args.arena, limit=args.limit, no_cache=args.no_cache)
        cmd_build_direction_evidence(args.root, args.arena)
        cmd_verify(args.root, args.arena, no_cache=args.no_cache)
        cmd_triage_undrugged(args.root, args.arena, no_cache=args.no_cache)
        cmd_build_library(args.root, args.arena, no_cache=args.no_cache)
        cmd_build_pilots(args.root, args.arena, no_cache=args.no_cache)
        cmd_run_calibration(args.root, args.arena, no_cache=args.no_cache)
        cmd_build_tribunal(
            args.root,
            args.arena,
            run_house_seed=True,
            limit=16,
            reset_trace=True,
            no_cache=args.no_cache,
        )
        cmd_build_gpu_shards(args.root, args.arena, shard_size=50)
        cmd_build_site(args.root, args.arena)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
