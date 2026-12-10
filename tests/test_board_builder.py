"""Strict tests for static site, compiled board.json compliance, licenses, and GPU worker sealing."""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

from crosscheck_core.canonical import CommitRecord, verify_reveal
from swarm_hunt.schema import REQUIRED_DISCLAIMER, check_ad_safe_text

ROOT = Path(__file__).resolve().parents[1]


class TestStaticSiteCompliance(unittest.TestCase):
    def test_index_headers_readme_and_license_compliance(self) -> None:
        html = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
        self.assertIn(REQUIRED_DISCLAIMER, html.lower())
        self.assertIn("988", html)
        self.assertIn("Veterans Crisis Line", html)
        self.assertIn("43 prioritized Tier-1 genes", html)
        self.assertNotIn("Watch AI Agents Work (Live)", html)
        self.assertNotIn("Live Poll: ON", html)
        # Ensure static template never contains forbidden treatment/dosing/Rung-4 phrases
        self.assertEqual(check_ad_safe_text(html, rung=2), [])

        # Cloudflare Pages static security headers must exist
        headers_path = ROOT / "site" / "_headers"
        self.assertTrue(headers_path.exists(), "site/_headers missing for Cloudflare deployment")
        hdrs = headers_path.read_text(encoding="utf-8")
        self.assertIn("Content-Security-Policy:", hdrs)
        self.assertIn("X-Content-Type-Options: nosniff", hdrs)
        self.assertIn("X-Frame-Options: DENY", hdrs)

        # README, LICENSE, & PROVENANCE.md must record the 2026-12-09 Option 2 licence decision (DepMap removed -> clean CC BY-SA 4.0)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("includes DepMap", readme)
        self.assertIn("Option 2", readme)
        self.assertIn("2026-12-09", readme)
        self.assertIn("43 prioritized Tier-1 genes", readme)
        lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("Option 2", lic)
        self.assertIn("2026-12-09", lic)
        self.assertIn("CC BY-NC", lic)
        self.assertIn("modified and derived from ClinicalTrials.gov", lic)
        prov = (ROOT / "PROVENANCE.md").read_text(encoding="utf-8")
        self.assertIn("2026-12-09", prov)
        self.assertIn("Option 2", prov)

    def test_compiled_board_json_integrity_fail_closed(self) -> None:
        board_path = ROOT / "site" / "data" / "board.json"
        self.assertTrue(board_path.exists(), "site/data/board.json must exist (fail-closed)")
        board = json.loads(board_path.read_text(encoding="utf-8"))
        self.assertEqual(board["counts"]["tier1_genes"], 47)
        self.assertEqual(board["counts"]["total_genes"], 129)
        self.assertEqual(board["counts"]["genes_rung2_verified"], 129)
        self.assertTrue(board["quality_gates"]["positive_controls"]["all_passed"])
        self.assertEqual(board["quality_gates"]["honeypots"]["total"], 5)
        self.assertTrue(board["quality_gates"]["honeypots"]["all_caught"])
        self.assertTrue(board["quality_gates"]["audit_chain"]["valid"])
        self.assertEqual(board["disclaimer"], REQUIRED_DISCLAIMER)
        self.assertEqual(check_ad_safe_text(json.dumps(board), rung=2), [])

        # Fail-closed checks: calibration, tribunal, gpu_shards, and activity MUST be populated
        cal = board["quality_gates"]["calibration"]
        self.assertTrue(cal["controls"]["all_passed"])
        self.assertEqual(cal["honeypots"]["total"], 20)
        self.assertTrue(cal["honeypots"]["all_caught"])

        trib = board["tribunal"]
        self.assertGreater(trib["counts"]["total_tasks"], 100)
        self.assertGreater(trib["submissions_summary"]["verified_submissions"], 0)
        self.assertEqual(trib["submissions_summary"]["tasks_at_rung3"], 0)

        gs = board["gpu_shards"]
        self.assertGreater(gs["counts"]["primary_shards"], 50)
        self.assertGreater(gs["counts"]["paralog_counter_screen_jobs"], 0)
        self.assertGreater(gs["counts"]["shards_with_target_control"], 0)
        self.assertGreater(gs["counts"]["shards_decoy_consensus_only"], 0)
        completed_gpu = int(gs["counts"]["completed_gpu_runs"])
        self.assertGreaterEqual(completed_gpu, 0)
        if completed_gpu == 0:
            self.assertIn("SPECIFICATION_ONLY", gs["execution_status"])
        else:
            self.assertIn("VERIFIED_GPU_RUNS_LOGGED", gs["execution_status"])
        self.assertTrue(gs["library_smi_verified_on_disk"])

        act_path = ROOT / "site" / "data" / "agent_activity.json"
        self.assertTrue(act_path.exists(), "site/data/agent_activity.json must exist")
        act = json.loads(act_path.read_text(encoding="utf-8"))
        self.assertGreater(act["total_events"], 0)
        self.assertIn("agent_registry", act)
        self.assertIn("tribunal_live", act)
        # Zero events may remain stuck at RUNNING in shipped static snapshot
        self.assertEqual(
            [ev for ev in act["events"] if ev.get("status") == "RUNNING"],
            [],
            "Shipped agent_activity.json contains dangling RUNNING events",
        )

        # Compact bundle size & deduplication invariant (< 1.5 MB)
        self.assertLess(board_path.stat().st_size, 1_500_000)

        # Required upstream attributions & legal notices (Option 2: zero Broad DepMap in board.json)
        attrs = board.get("arena", {}).get("attributions") or []
        attr_blob = " ".join(f"{a.get('name', '')} {a.get('license', '')}" for a in attrs)
        for req_phrase in (
            "Open Targets",
            "GTEx",
            "gnomAD v4",
            "IMPC",
            "ChEMBL_37",
            "modified/derived from ClinicalTrials.gov",
            "not for clinical decisions",
            "CC BY-NC",
        ):
            self.assertIn(req_phrase, attr_blob, f"Missing required attribution/notice phrase: {req_phrase}")
        self.assertNotIn("isEssential", board_path.read_text(encoding="utf-8"))

        # Public gpu_shards.json and board.json must NEVER leak control/decoy labels or SMILES (Round 8 B-1)
        gpu_shards_path = ROOT / "arenas" / "ptsd_2024" / "gpu_shards.json"
        self.assertTrue(gpu_shards_path.exists(), "arenas/ptsd_2024/gpu_shards.json must exist")
        gs_raw = gpu_shards_path.read_text(encoding="utf-8")
        for forbidden in ("CTRL_", "DECOY_CNS_", "PRIV_CTRL_", "PRIV_DEC_", "O=c1ccc(-c2ccccc2)n(-c2ccccc2C#N)c1-c1ccccn1"):
            self.assertNotIn(forbidden, gs_raw, f"gpu_shards.json leaked {forbidden}")
        board_raw_txt = board_path.read_text(encoding="utf-8")
        for forbidden_board in (
            "CTRL_AZ12216052",
            "CTRL_LOCOSTATIN",
            "CTRL_A1ENS",
            "DECOY_CNS_",
            "PRIV_CTRL_",
            "PRIV_DEC_",
            "AZ12216052",
            "Locostatin",
            "Staurosporine",
            "CCC(C)c1ccc(NC(=O)CSCc2ccc(Br)cc2)cc1",
            "CC(C)c1ccc(C(=O)N2CCOCC2)cc1",
            "COc1ccc(CC(=O)NC2CCCC2)cc1",
        ):
            self.assertNotIn(forbidden_board, board_raw_txt, f"board.json leaked Gate-0 control/decoy token {forbidden_board!r}")
        priv_pool_path = ROOT / "arenas" / "ptsd_2024" / "broker_private" / "gpu_honeypot_pool.json"
        if priv_pool_path.exists():
            pp = json.loads(priv_pool_path.read_text(encoding="utf-8"))
            for dec in pp.get("decoys") or []:
                self.assertNotIn(dec["smiles"], board_raw_txt, f"Private decoy SMILES leaked in board.json: {dec['id']}")

        # Round 9 NB-R1: Blinded pilot controls/decoys must also withhold exact numeric scores
        for gene_sym, pdoc in (board.get("executed_gpu_pilots", {}).get("pilots") or {}).items():
            for row in (pdoc.get("controls_gnina") or []) + (pdoc.get("decoys_gnina") or []):
                self.assertTrue(row.get("blinded"), f"{gene_sym} control/decoy missing blinded=True")
                self.assertTrue(row.get("score_withheld"), f"{gene_sym} control/decoy missing score_withheld=True")
                for num_key in ("cnn_score", "cnn_affinity", "vina_affinity_kcal"):
                    self.assertNotIn(num_key, row, f"{gene_sym} leaked numeric {num_key} on blinded control/decoy")
            if isinstance(pdoc.get("control_boltz2"), dict):
                self.assertTrue(pdoc["control_boltz2"].get("score_withheld"))
                self.assertNotIn("boltz2_iptm", pdoc["control_boltz2"])
            for row in pdoc.get("controls_boltz2_with_grm4_counterscreen") or []:
                self.assertTrue(row.get("score_withheld"))
                self.assertNotIn("grm8_boltz2_iptm", row)

        # Ledger head signature must stay cryptographically valid & in sync with audit_log.jsonl
        ac = board["quality_gates"]["audit_chain"]
        self.assertTrue(ac["valid"], f"audit_chain invalid: {ac.get('message')}")
        self.assertTrue(ac["signature_valid"], f"audit_log_head_signature out of sync: {ac.get('signature_message')}")

        # Verify critical scientific audit invariants on rebuilt board
        pilots = board["pilot_targets"]["pilots"]
        self.assertTrue(all(p.get("severe_constraint_liability") is not True for p in pilots))
        self.assertNotIn("BPTF", [p["gene"] for p in pilots])
        self.assertEqual(board["cns_library"]["counts"]["empirical_bbb_minus"], 0)

        genes_by_sym = {g["symbol"]: g for g in board["genes"]}
        # Verify official HGNC aliases resolved all 5 HIST1H* histones & C6orf100
        self.assertEqual(genes_by_sym["HIST1H1B"]["approved_symbol"], "H1-5")
        self.assertEqual(genes_by_sym["HIST1H2AL"]["approved_symbol"], "H2AC16")
        self.assertEqual(genes_by_sym["HIST1H2BN"]["approved_symbol"], "H2BC15")
        self.assertEqual(genes_by_sym["HIST1H3I"]["approved_symbol"], "H3C11")
        self.assertEqual(genes_by_sym["HIST1H4L"]["approved_symbol"], "H4C13")
        self.assertEqual(genes_by_sym["C6orf100"]["approved_symbol"], "LINC01556")

        # Verify Supp Data 4 color-coded flags & fetal-only gating work on real data
        self.assertGreaterEqual(board["undrugged_triage"]["counts"]["fetal_only_risk"], 2)
        for gated_sym in ("UBD", "WNT3", "SUZ12", "TCF4", "FURIN", "SLC12A5"):
            ut = genes_by_sym[gated_sym]["undrugged_triage"]
            self.assertNotEqual(ut.get("gpu_tier"), "TIER_A_READY_TO_DOCK", f"{gated_sym} should be gated out of Tier A")

        # Verify CRHR1 surfaces Phase-2 Verucerfont (GSK561679) PTSD RCT NCT01018992
        crhr1_ncts = {
            h.get("nct_id")
            for d in genes_by_sym["CRHR1"]["drugs"]
            for h in d.get("ptsd_registry_hits", [])
        }
        self.assertIn("NCT01018992", crhr1_ncts)

        # Verify POLA1 cytotoxic oncology drugs are tagged ATC L01
        pola1_drugs = genes_by_sym["POLA1"]["drugs"]
        self.assertTrue(any(d.get("is_cytotoxic_oncology") is True for d in pola1_drugs))
        esr1 = genes_by_sym["ESR1"]
        self.assertEqual(esr1["summary"]["total_ctgov_study_links"], 6)
        estradiol = next(d for d in esr1["drugs"] if d["chembl_id"] == "CHEMBL135")
        self.assertEqual(estradiol["bbb_class"], "BBB+")

        # Verify CACNA1E gabapentinoid multi-subunit complex mapping annotation
        cacna1e = genes_by_sym["CACNA1E"]
        gabapentin = next(d for d in cacna1e["drugs"] if d["chembl_id"] == "CHEMBL940")
        pregabalin = next(d for d in cacna1e["drugs"] if d["chembl_id"] == "CHEMBL1059")
        self.assertEqual(gabapentin["controlled_substance_label"], "Non-scheduled (FDA label)")
        self.assertTrue(pregabalin.get("is_complex_target_mapping"))
        self.assertIn("CACNA2D1/CACNA2D2", pregabalin.get("binding_specificity_note", ""))
        self.assertTrue(any("withdrawn_flag=True" in w for w in cacna1e.get("verifier_warnings", [])))

        # Round 5 B1 (Option A): Direction signs must remain blinded across board.json and
        # agent_activity.json for all unsettled DIRECTION_OF_EFFECT genes (pending Rung-3 quorum).
        dir_ev = json.loads((ROOT / "arenas" / "ptsd_2024" / "direction_evidence.json").read_text(encoding="utf-8"))
        pinned_dir_genes = sorted({r["gene"] for r in dir_ev["rows"]})
        settled = set(board["tribunal"]["direction_evidence_summary"].get("settled_direction_genes") or [])
        self.assertTrue(board["tribunal"]["direction_evidence_summary"].get("signs_blinded_pending_rung3"))
        for sym in pinned_dir_genes:
            if sym in settled:
                continue
            gd = genes_by_sym[sym]["genetic_direction"]
            self.assertEqual(gd.get("value"), "blinded_pending_rung3", f"{sym} direction leaked on board.json")
            self.assertTrue(gd.get("blinded"))
            self.assertNotIn("sign", gd)
            self.assertNotIn("effect_value", gd)
            self.assertNotIn("z_score", gd)
            for drug in genes_by_sym[sym].get("drugs", []):
                dgd = drug.get("genetic_direction") or {}
                self.assertEqual(dgd.get("value"), "blinded_pending_rung3", f"{sym} drug leaked sign on board.json")
                self.assertNotIn("sign", dgd)
                self.assertNotIn("effect_value", dgd)
                self.assertNotIn("z_score", dgd)
        from swarm_hunt.tribunal import compute_verdict_digest

        board_txt = board_path.read_text(encoding="utf-8")
        act_txt = act_path.read_text(encoding="utf-8")
        for sub in board["tribunal"].get("recent_submissions", []):
            if sub.get("task_type") == "DIRECTION_OF_EFFECT" and str(sub.get("gene") or "").upper() not in settled:
                self.assertEqual((sub.get("artifact") or {}).get("proposed_direction"), "blinded_pending_rung3")
                self.assertIsNone((sub.get("verification") or {}).get("evidence_sign"))
                # Round 6 B1: Invertible low-entropy verdict_digest / winning_digest must NEVER appear publicly
                self.assertIsNone(sub.get("verdict_digest"))
                self.assertIsNone((sub.get("verification") or {}).get("verdict_digest"))
                for cand_dir, cand_pol in (
                    ("up", "INHIBIT_OR_NAM"),
                    ("down", "ACTIVATE_OR_PAM"),
                    ("unresolved", "UNRESOLVED"),
                ):
                    cand_hash = compute_verdict_digest(
                        {
                            "task_id": sub["task_id"],
                            "task_type": "DIRECTION_OF_EFFECT",
                            "gene": sub["gene"],
                            "proposed_direction": cand_dir,
                            "therapeutic_polarity": cand_pol,
                        }
                    )
                    self.assertNotIn(cand_hash, board_txt, f"Invertible digest {cand_hash} leaked in board.json")
                    self.assertNotIn(cand_hash[:12], board_txt, f"Invertible digest prefix {cand_hash[:12]} leaked in board.json")
                    self.assertNotIn(cand_hash, act_txt, f"Invertible digest {cand_hash} leaked in agent_activity.json")
                    self.assertNotIn(cand_hash[:12], act_txt, f"Invertible digest prefix {cand_hash[:12]} leaked in agent_activity.json")
        for tid, tally in (act.get("tribunal_live", {}).get("tallies") or {}).items():
            if ":direction:" in tid.lower() or ":direction_of_effect:" in tid.lower():
                self.assertIsNone(tally.get("winning_digest"), f"Unsettled direction tally {tid} leaked winning_digest")
        for ev in act.get("events", []):
            if ev.get("task_type") == "DIRECTION_OF_EFFECT" and str(ev.get("gene") or "").upper() not in settled:
                self.assertNotIn("->", str(ev.get("detail") or ""), f"Unsettled direction detail leaked in {ev}")
        if not settled:
            for row in dir_ev["rows"]:
                ev_str = str(row["effect_value"])
                self.assertNotIn(ev_str, board_txt, f"Pinned effect_value {ev_str} ({row['gene']}) leaked in board.json")
                self.assertNotIn(ev_str, act_txt, f"Pinned effect_value {ev_str} ({row['gene']}) leaked in agent_activity.json")

        # Verify gpu_jobs.json positive control ChEMBL IDs are real (not Goserelin/Pitavastatin)
        gpu_jobs = json.loads((ROOT / "arenas" / "ptsd_2024" / "gpu_jobs.json").read_text(encoding="utf-8"))
        ctrl_map = {c["gene"]: c["chembl_id"] for c in gpu_jobs["positive_controls_required_first"]}
        self.assertEqual(ctrl_map["GRIA1"], "CHEMBL1214124")
        self.assertEqual(ctrl_map["SLC6A4"], "CHEMBL809")
        self.assertEqual(ctrl_map["PDE4B"], "CHEMBL193240")

    def test_gpu_worker_prepare_and_seal_roundtrip(self) -> None:
        spec = importlib.util.spec_from_file_location("run_screening_job", ROOT / "gpu_worker" / "run_screening_job.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        gpu_jobs = json.loads((ROOT / "arenas" / "ptsd_2024" / "gpu_jobs.json").read_text(encoding="utf-8"))
        grm8 = next(j for j in gpu_jobs["jobs"] if j["gene"] == "GRM8")
        with tempfile.TemporaryDirectory() as tmp:
            plan = mod.prepare_job_workspace(
                grm8,
                Path(tmp),
                arena_dir=ROOT / "arenas" / "ptsd_2024",
                download_receptors=False,
            )
            self.assertTrue(plan["ligand_library"]["verified"])
            self.assertIsNotNone(plan["boltz2_control_yaml"])
            env_path = mod.seal_gpu_result(
                job_id=grm8["job_id"],
                owner_id="volunteer:test",
                agent_id="worker-test",
                artifact={"gene": "GRM8", "ok": True},
                out_path=Path(tmp) / "grm8.envelope.json",
            )
            env = json.loads(env_path.read_text(encoding="utf-8"))
            rec = CommitRecord(**env["commit"])
            self.assertTrue(verify_reveal(rec, artifact=env["reveal"]["artifact"], salt=env["reveal"]["salt"]))

            # Verify 2-space MDL/GNINA SDF parser prefers CNNaffinity and parses both 1-space & 2-space tags
            sample_sdf = Path(tmp) / "sample_gnina.sdf"
            sample_sdf.write_text(
                "SH01_L001\n  RDKit 3D\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n"
                ">  <minimizedAffinity>\n-6.40\n\n"
                ">  <CNNscore>\n0.8429\n\n"
                ">  <CNNaffinity>\n5.8370\n\n$$$$\n"
                "SH01_L002\n  RDKit 3D\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n"
                "> <minimizedAffinity>\n-3.62\n\n"
                "> <CNNscore>\n0.8943\n\n"
                "> <CNNaffinity>\n5.1680\n\n$$$$\n",
                encoding="utf-8",
            )
            parsed = mod._parse_gnina_sdf_scores(sample_sdf)
            self.assertEqual(parsed["SH01_L001"], 5.837)
            self.assertEqual(parsed["SH01_L002"], 5.168)
            self.assertGreater(parsed["SH01_L001"], parsed["SH01_L002"])

            # Verify Ed25519-signed seal_gpu_result with explicit lease_version
            from crosscheck_core.signing import generate_ed25519_keypair, verify_canonical_payload

            sd, pk = generate_ed25519_keypair()
            signed_path = mod.seal_gpu_result(
                job_id=grm8["job_id"],
                owner_id="volunteer:test",
                agent_id="worker-test",
                artifact={"gene": "GRM8", "ok": True},
                out_path=Path(tmp) / "grm8_signed.envelope.json",
                lease_version=3,
                seed_hex=sd,
            )
            s_env = json.loads(signed_path.read_text(encoding="utf-8"))
            self.assertEqual(s_env["commit"]["lease_version"], 3)
            self.assertTrue(
                verify_canonical_payload(
                    pk,
                    s_env["commit"],
                    s_env["commit_signature"]["signature_hex"],
                    domain="swarm-hunt:commit:v1",
                )
            )

            # Round 8 B-2 + B-3 + NB-3/NB-4: verify flat-directory standalone import, NaN filtering, pure CNNaffinity
            import shutil, subprocess, sys

            flat_dir = Path(tmp) / "flat_standalone"
            flat_dir.mkdir()
            shutil.copy2(ROOT / "gpu_worker" / "runpod_gpu_worker.py", flat_dir / "runpod_gpu_worker.py")
            shutil.copy2(ROOT / "src" / "crosscheck_core" / "canonical.py", flat_dir / "canonical.py")
            shutil.copy2(ROOT / "src" / "crosscheck_core" / "signing.py", flat_dir / "signing.py")
            env_clean = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            proc_flat = subprocess.run(
                [sys.executable, "runpod_gpu_worker.py", "--help"],
                cwd=flat_dir,
                env=env_clean,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc_flat.returncode, 0, proc_flat.stderr)

            rp_spec = importlib.util.spec_from_file_location("runpod_gpu_worker", flat_dir / "runpod_gpu_worker.py")
            assert rp_spec and rp_spec.loader
            rp_mod = importlib.util.module_from_spec(rp_spec)
            rp_spec.loader.exec_module(rp_mod)
            # Test scrubbed env strips secrets
            os.environ["SWARM_HUNT_REGISTRATION_TOKEN"] = "shreg_dummy_secret"
            os.environ["RUNPOD_API_KEY"] = "rpa_dummy_secret"
            try:
                scrubbed = rp_mod.scrubbed_subprocess_env()
                self.assertNotIn("SWARM_HUNT_REGISTRATION_TOKEN", scrubbed)
                self.assertNotIn("RUNPOD_API_KEY", scrubbed)
            finally:
                os.environ.pop("SWARM_HUNT_REGISTRATION_TOKEN", None)
                os.environ.pop("RUNPOD_API_KEY", None)
            # Test NaN + mixed CNNscore-only filtering
            nan_sdf = Path(tmp) / "nan_mixed.sdf"
            nan_sdf.write_text(
                "SH01_L001\n  RDKit\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n"
                ">  <CNNaffinity>\n5.9100\n\n>  <CNNscore>\n0.81\n\n$$$$\n"
                "SH01_L002\n  RDKit\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n"
                ">  <CNNaffinity>\nnan\n\n>  <CNNscore>\n0.50\n\n$$$$\n"
                "SH01_L003\n  RDKit\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n"
                ">  <CNNscore>\n0.50\n\n$$$$\n",
                encoding="utf-8",
            )
            p_scores, _p_det, p_nf = rp_mod.parse_gnina_sdf(nan_sdf)
            self.assertEqual(p_scores, {"SH01_L001": 5.91})
            self.assertEqual(p_nf, ["SH01_L002"])


if __name__ == "__main__":
    unittest.main()
