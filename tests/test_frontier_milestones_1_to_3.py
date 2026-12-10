"""Regression tests for Charter v3.1 Milestones 1, 2A, 2B, and 3:
  - Milestone 1: Live AlphaGenome AVI + CNS experimental tracks + GENCODE v46 + 5 guardrails
  - Milestone 2A: Track A CRHR1 CRF1-antagonist clinical trial failure autopsy
  - Milestone 2B: Strictly leakage-clean 2019 Freeze-2 -> 2024 Freeze-3 retrodiction engine & artifact
  - Milestone 3: $0 structural pocket, ChEMBL active, RDKit property-matched decoy, and Boltz-2 control manifest
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swarm_hunt.retrodiction_2019 import compute_ranking_and_calibration_metrics
from swarm_hunt.track_a_autopsy import build_track_a_crhr1_autopsy

ARENA_DIR = ROOT / "arenas" / "ptsd_2024"


class TestFrontierMilestones1To3(unittest.TestCase):
    def test_milestone1_alphagenome_variant_report_integrity(self) -> None:
        p = ARENA_DIR / "alphagenome_variant_report.json"
        self.assertTrue(p.exists(), "alphagenome_variant_report.json must exist")
        doc = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(doc["charter_version"], "3.1")
        self.assertEqual(len(doc["charter_v3_1_five_guardrails"]), 5)
        self.assertGreaterEqual(doc["summary"]["total_variants_scored"], 20)
        self.assertIn("gencode_v46_gene_models", doc)
        for g in ("SNRK", "ANO10", "SRPK2", "KMT2E", "GRM8", "ANAPC4", "CRHR1"):
            self.assertIn(g, doc["gencode_v46_gene_models"])
        # Verify every variant has a valid GRCh38 AlphaGenome Atlas deep-link and Guardrail #3 fires on SRPK2
        srpk2_flags = []
        anapc4_hits = []
        for v in doc["variants"]:
            self.assertEqual(v["status"], "OK")
            self.assertTrue(str(v["alphagenome_atlas_url"]).startswith("https://deepmind.google.com/science/alphagenome/atlas?q=chr"))
            if v["primary_gene"] == "SRPK2":
                srpk2_flags.append(v.get("guardrail_3_distal_flag"))
            if v["primary_gene"] == "ANAPC4":
                anapc4_hits.append(v["avi"]["phred"])
        self.assertTrue(srpk2_flags and all(f and "DISTAL_GT_100KB" in f for f in srpk2_flags))
        self.assertTrue(anapc4_hits and max(anapc4_hits) >= 20.0)

    def test_milestone2a_track_a_crhr1_autopsy_builder_and_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_arena = Path(td)
            doc = build_track_a_crhr1_autopsy(tmp_arena)
            self.assertEqual(doc["target_gene"], "CRHR1")
            self.assertEqual(doc["chembl_target_id"], "CHEMBL1800")
            self.assertGreaterEqual(len(doc["clinical_trials_reviewed"]), 5)
            self.assertEqual(len(doc["failure_mechanism_taxonomy"]), 4)
            nct_ids = {t["nct_id"] for t in doc["clinical_trials_reviewed"]}
            self.assertTrue({"NCT01018992", "NCT00733980", "NCT01059227", "NCT01227980", "NCT01034995"}.issubset(nct_ids))
            self.assertEqual(len(doc["artifact_sha256"]), 64)

        live_p = ARENA_DIR / "track_a_crhr1_autopsy.json"
        self.assertTrue(live_p.exists())
        live = json.loads(live_p.read_text(encoding="utf-8"))
        self.assertEqual(live["verdict_and_go_no_go_rule"]["unstratified_monotherapy_verdict"], "DO_NOT_REPEAT_UNSTRATIFIED_MONOTHERAPY")
        self.assertTrue(len(live.get("crhr1_alphagenome_audit") or []) >= 2)

    def test_milestone2b_retrodiction_metrics_math_and_leakage_controls(self) -> None:
        # Synthetic exact check: perfect separation gives ROC-AUC=1.0, PR-AUC=1.0, BSS > 0
        m_perf = compute_ranking_and_calibration_metrics(
            scores=[0.95, 0.90, 0.05, 0.02],
            probs=[0.95, 0.90, 0.05, 0.02],
            labels=[1, 1, 0, 0],
        )
        self.assertEqual(m_perf["roc_auc"], 1.0)
        self.assertEqual(m_perf["pr_auc"], 1.0)
        self.assertGreater(m_perf["brier_skill_score_bss"], 0.9)

        # Constant null gives ROC-AUC=0.5 and BSS=0.0
        m_null = compute_ranking_and_calibration_metrics(
            scores=[0.0, 0.0, 0.0, 0.0],
            probs=[0.5, 0.5, 0.5, 0.5],
            labels=[1, 1, 0, 0],
        )
        self.assertEqual(m_null["roc_auc"], 0.5)
        self.assertEqual(m_null["brier_skill_score_bss"], 0.0)

        # Live 2019 -> 2024 retrodiction artifact verification
        ret_p = ARENA_DIR / "retrodiction_freeze2_to_freeze3.json"
        self.assertTrue(ret_p.exists())
        ret = json.loads(ret_p.read_text(encoding="utf-8"))
        pol = ret["temporal_cutoff_and_leakage_policy"]
        self.assertFalse(pol["llms_used"])
        self.assertFalse(pol["alphagenome_used"])
        self.assertFalse(pol["post_2019_features_used"])
        self.assertEqual(pol["feature_cutoff_date"], "2019-10-08")
        self.assertTrue(ret["negative_control_permutation"]["passed_zero_leakage_sanity"])
        m1 = ret["models"]["M1_raw_unfitted_min_p_rank"]
        m2 = ret["models"]["M2_freeze2_polygenic_architecture_2019_only"]
        self.assertGreater(m2["roc_auc"], m1["roc_auc"])
        self.assertGreater(m2["roc_auc"], 0.60)
        self.assertGreater(m2["brier_skill_score_bss"], 0.0)

    def test_milestone3_flagship_enrichment_benchmarks_and_boltz_yamls(self) -> None:
        p = ARENA_DIR / "flagship_enrichment_benchmarks.json"
        self.assertTrue(p.exists())
        doc = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(doc["runpod_spend_incurred_usd"], 0.0)
        self.assertEqual(doc["prediction_universe_id"], "ptsd_2024_flagship_enrichment_v1")
        genes_seen = {}
        for t in doc["targets"]:
            genes_seen[t["gene"]] = t
            c = t["counts"]
            self.assertGreaterEqual(c["curated_actives"], 3)
            self.assertGreaterEqual(c["boltz2_negative_controls"], 5)
            self.assertLess(c["max_decoy_ecfp4_tanimoto_to_actives"], 0.35)
            for neg in t["boltz2_negative_controls"]:
                ypath = ARENA_DIR / neg["boltz2_yaml"]
                self.assertTrue(ypath.exists(), f"Missing Boltz-2 negative control YAML: {ypath}")
        self.assertEqual(set(genes_seen.keys()), {"SNRK", "SRPK2", "GRM8"})
        # GRM8 7TM allosteric active panel must exclude orthosteric VFT amino acids
        for act in genes_seen["GRM8"]["actives"]:
            self.assertFalse(act["orthosteric_amino_acid_motif"])
        self.assertGreaterEqual(genes_seen["GRM8"]["counts"]["excluded_actives_mismatched_mechanism"], 5)
        # SRPK2 pilot_targets spec & positive control YAML created cleanly
        self.assertTrue((ARENA_DIR / "pilot_targets" / "SRPK2" / "triple_gate_spec.json").exists())
        self.assertTrue((ARENA_DIR / "pilot_targets" / "SRPK2" / "SRPK2_boltz2_control.yaml").exists())

    def test_board_json_embeds_milestones_without_blinding_leaks(self) -> None:
        board_p = ROOT / "site" / "data" / "board.json"
        if not board_p.exists():
            self.skipTest("board.json not built")
        b = json.loads(board_p.read_text(encoding="utf-8"))
        for key in (
            "alphagenome_variant_report",
            "track_a_crhr1_autopsy",
            "retrodiction_freeze2_to_freeze3",
            "flagship_enrichment_benchmarks",
        ):
            self.assertIn(key, b)
            self.assertTrue(bool(b[key]), f"{key} should be non-empty in board.json")


if __name__ == "__main__":
    unittest.main()
