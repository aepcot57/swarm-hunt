"""Unit tests for Charter v3.1 Frontier upgrades:
  1. Signed Public Prediction Ledger (4 anti-gaming controls, per-class Brier/BSS, red-team gate, tamper detection)
  2. GPU shard orthogonal spot-audit & compute-trust mode verification
  3. Two-drug openFDA FAERS DDI verification + spontaneous-report disproportionality caveat
  4. Frontier MOESM4 parser (ST6/ST7/ST12/ST18/ST19/ST24/ST26), 3-bucket disposition, and board blinding
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from crosscheck_core.canonical import make_commit_reveal
from crosscheck_core.prediction_ledger import (
    evaluate_redteam_gate,
    load_prediction_ledger,
    register_prediction,
    register_prediction_universe,
    resolve_prediction,
    verify_and_score_prediction_ledger,
)
from crosscheck_core.signing import generate_ed25519_keypair, sign_canonical_payload
from swarm_hunt.builder import build_board_bundle
from swarm_hunt.genetics_frontier import (
    ARCHIVED_PILOT_GENES,
    CURATED_STRUCTURE_READINESS,
    RULED_OUT_REASONS,
    parse_moesm4_frontier_tables,
)
from swarm_hunt.gpu_broker import (
    COMMIT_SIGNATURE_DOMAIN,
    select_spot_audit_ligands,
    submit_gpu_shard_envelope,
    verify_gpu_shard_orthogonal_spot_check,
)
from swarm_hunt.tribunal import verify_tribunal_submission

REPO_ROOT = Path(__file__).resolve().parents[1]


class PredictionLedgerTests(unittest.TestCase):
    def test_anti_gaming_controls_brier_skill_and_tamper_detection(self) -> None:
        seed_hex, _pub_hex = generate_ed25519_keypair()
        with tempfile.TemporaryDirectory() as td:
            arena_dir = Path(td)
            lp = arena_dir / "prediction_ledger.json"

            # 1. Seal universe
            register_prediction_universe(
                ledger_path=lp,
                arena_id="ptsd_2024",
                universe_id="u_trials_test",
                prediction_class="CLINICAL_TRIAL_FORECAST",
                title="Test Trial Universe",
                description="Pre-registered prospective trials",
                base_rate_ref=0.30,
                base_rate_rationale="Historical Phase 2/3 CNS trial success base rate",
                expected_prediction_ids=["p1", "p2", "p3"],
                resolution_source="ClinicalTrials.gov",
                adjudication_rule="p < 0.05 primary endpoint",
                data_cutoff_utc="2026-12-09T00:00:00Z",
                signer_seed_hex=seed_hex,
                arena_dir=arena_dir,
            )

            # Immutability: cannot re-register same universe
            with self.assertRaises(ValueError):
                register_prediction_universe(
                    ledger_path=lp,
                    arena_id="ptsd_2024",
                    universe_id="u_trials_test",
                    prediction_class="CLINICAL_TRIAL_FORECAST",
                    title="Dup",
                    description="Dup",
                    base_rate_ref=0.30,
                    base_rate_rationale="Dup",
                    expected_prediction_ids=["p1"],
                    resolution_source="CT.gov",
                    adjudication_rule="p<0.05",
                    data_cutoff_utc="2026-12-09T00:00:00Z",
                    signer_seed_hex=seed_hex,
                )

            # Anti-gaming #1: reject unregistered prediction outside sealed universe
            with self.assertRaises(ValueError):
                register_prediction(
                    ledger_path=lp,
                    arena_id="ptsd_2024",
                    prediction_id="p_cherry_picked",
                    universe_id="u_trials_test",
                    entity_id="NCT999",
                    claim_text="Easy call",
                    probability=0.95,
                    falsification_criteria="Fail",
                    resolution_source="CT.gov",
                    adjudication_rule="p<0.05",
                    owner_id="owner1",
                    agent_id="agent1",
                    model_family="gemini",
                    signer_seed_hex=seed_hex,
                )

            # Register valid predictions with redteam spread checks
            r1 = register_prediction(
                ledger_path=lp,
                arena_id="ptsd_2024",
                prediction_id="p1",
                universe_id="u_trials_test",
                entity_id="NCT001",
                claim_text="Drug A succeeds",
                probability=0.80,
                falsification_criteria="Null primary",
                resolution_source="CT.gov",
                adjudication_rule="p<0.05",
                owner_id="owner1",
                agent_id="agent1",
                model_family="gemini",
                signer_seed_hex=seed_hex,
                redteam_p_min=0.72,
                redteam_p_max=0.88,
                arena_dir=arena_dir,
            )
            self.assertEqual(r1["claim"]["redteam_gate"]["decision"], "PROCEED_WITH_UNCERTAINTY_FLAG")

            r2 = register_prediction(
                ledger_path=lp,
                arena_id="ptsd_2024",
                prediction_id="p2",
                universe_id="u_trials_test",
                entity_id="NCT002",
                claim_text="Drug B succeeds",
                probability=0.20,
                falsification_criteria="Null primary",
                resolution_source="CT.gov",
                adjudication_rule="p<0.05",
                owner_id="owner1",
                agent_id="agent1",
                model_family="gemini",
                signer_seed_hex=seed_hex,
                redteam_p_min=0.10,
                redteam_p_max=0.40,  # spread 0.30 > 0.20 -> HALT
                arena_dir=arena_dir,
            )
            self.assertEqual(r2["claim"]["redteam_gate"]["decision"], "HALT_PENDING_DISCRIMINATING_TEST")

            register_prediction(
                ledger_path=lp,
                arena_id="ptsd_2024",
                prediction_id="p3",
                universe_id="u_trials_test",
                entity_id="NCT003",
                claim_text="Drug C succeeds",
                probability=0.40,
                falsification_criteria="Null primary",
                resolution_source="CT.gov",
                adjudication_rule="p<0.05",
                owner_id="owner1",
                agent_id="agent1",
                model_family="gemini",
                signer_seed_hex=seed_hex,
                arena_dir=arena_dir,
            )

            # Resolve p1=TRUE (BS=0.04), p2=FALSE (BS=0.04), p3=UNRESOLVED (requires reason)
            with self.assertRaises(ValueError):
                resolve_prediction(
                    ledger_path=lp,
                    arena_id="ptsd_2024",
                    prediction_id="p3",
                    status="UNRESOLVED",
                    adjudicator="stephen",
                    evidence_ref="CT.gov",
                    unresolved_reason="",
                    signer_seed_hex=seed_hex,
                )

            resolve_prediction(
                ledger_path=lp,
                arena_id="ptsd_2024",
                prediction_id="p1",
                status="RESOLVED_TRUE",
                adjudicator="stephen",
                evidence_ref="NCT001 results",
                signer_seed_hex=seed_hex,
                arena_dir=arena_dir,
            )
            resolve_prediction(
                ledger_path=lp,
                arena_id="ptsd_2024",
                prediction_id="p2",
                status="RESOLVED_FALSE",
                adjudicator="stephen",
                evidence_ref="NCT002 results",
                signer_seed_hex=seed_hex,
                arena_dir=arena_dir,
            )
            resolve_prediction(
                ledger_path=lp,
                arena_id="ptsd_2024",
                prediction_id="p3",
                status="UNRESOLVED",
                adjudicator="stephen",
                evidence_ref="NCT003 admin halt",
                unresolved_reason="Sponsor bankruptcy before enrollment",
                signer_seed_hex=seed_hex,
                arena_dir=arena_dir,
            )

            # Cannot re-resolve finalized prediction
            with self.assertRaises(ValueError):
                resolve_prediction(
                    ledger_path=lp,
                    arena_id="ptsd_2024",
                    prediction_id="p1",
                    status="RESOLVED_FALSE",
                    adjudicator="stephen",
                    evidence_ref="tamper",
                    signer_seed_hex=seed_hex,
                )

            doc = load_prediction_ledger(lp, arena_id="ptsd_2024")
            score = verify_and_score_prediction_ledger(doc)
            self.assertTrue(score["valid_signatures"])
            cls_sc = score["by_class"]["CLINICAL_TRIAL_FORECAST"]
            self.assertEqual(cls_sc["total_registered"], 3)
            self.assertEqual(cls_sc["resolved_total"], 2)
            self.assertEqual(cls_sc["unresolved"], 1)
            self.assertAlmostEqual(cls_sc["brier_score"], 0.04, places=5)
            # Ref BS for base_rate=0.30 on y={1, 0}: ((0.3-1)^2 + (0.3-0)^2)/2 = (0.49+0.09)/2 = 0.29
            self.assertAlmostEqual(cls_sc["brier_ref_preregistered"], 0.29, places=5)
            self.assertGreater(cls_sc["brier_skill_score"], 0.85)

            # Tamper detection: alter probability after signing -> signature verification fails
            doc["predictions"][0]["claim"]["probability"] = 0.99
            bad_score = verify_and_score_prediction_ledger(doc)
            self.assertFalse(bad_score["valid_signatures"])
            self.assertTrue(bad_score["signature_errors"])

    def test_redteam_gate_blocking_objection_halts(self) -> None:
        g = evaluate_redteam_gate(p_min=0.50, p_max=0.55, blocking_objection=True)
        self.assertEqual(g["decision"], "HALT_PENDING_DISCRIMINATING_TEST")


class GpuSpotAuditAndFaersDdiTests(unittest.TestCase):
    def test_gpu_orthogonal_spot_audit_upgrades_compute_trust_mode(self) -> None:
        seed_hex, pub_hex = generate_ed25519_keypair()
        with tempfile.TemporaryDirectory() as td:
            arena_dir = Path(td)
            (arena_dir / "broker_private").mkdir(parents=True, exist_ok=True)
            (arena_dir / "agent_registry.json").write_text(
                json.dumps({"agents": [{"agent_id": "gpu-a", "owner_id": "owner-a", "quorum_weight_milli": 100, "pubkey_hex": pub_hex}]}),
                encoding="utf-8",
            )
            from swarm_hunt.gpu_broker import compute_shard_control_commitment

            shard_id = "ptsd_2024:gpu:GRM8:shard-01"
            commit_ctrl = compute_shard_control_commitment(
                shard_id=shard_id,
                control_opaque_id="SH01_L001",
                decoy_opaque_ids=["SH01_L002", "SH01_L003"],
                control_real_id="CTRL_X",
                decoy_real_ids=["DEC_1", "DEC_2"],
                secret_salt="somesalt",
            )
            ligs = [{"opaque_id": f"SH01_L{i:03d}", "smiles": "CCO"} for i in range(1, 11)]
            shard_spec = {
                "shard_id": shard_id,
                "gene": "GRM8",
                "library_sha256": "abc123",
                "injected_controls": {"blinded_commitment_sha256": commit_ctrl},
                "blinded_ligands": ligs,
            }
            (arena_dir / "gpu_shards.json").write_text(json.dumps({"shards": [shard_spec], "counts": {}}), encoding="utf-8")
            (arena_dir / "broker_private" / "gpu_shard_keys.json").write_text(
                json.dumps({
                    "shard_keys": {
                        shard_id: {
                            "secret_salt": "somesalt",
                            "control_opaque_id": "SH01_L001",
                            "control_real_id": "CTRL_X",
                            "decoy_opaque_ids": ["SH01_L002", "SH01_L003"],
                            "decoy_real_ids": ["DEC_1", "DEC_2"],
                            "slice_opaque_ids": [f"SH01_L{i:03d}" for i in range(4, 11)],
                            "slice_real_ids": [f"CHEMBL{i}" for i in range(4, 11)],
                            "opaque_to_real": {f"SH01_L{i:03d}": f"CHEMBL{i}" for i in range(4, 11)},
                        }
                    }
                }),
                encoding="utf-8",
            )

            scores = {f"SH01_L{i:03d}": round(7.0 - 0.3 * i, 3) for i in range(1, 11)}
            art = {
                "shard_id": shard_id,
                "library_sha256": "abc123",
                "scoring_metric": "CNNaffinity",
                "ligand_scores": scores,
                "top_ranked_opaque_ids": ["SH01_L001", "SH01_L002", "SH01_L003", "SH01_L004", "SH01_L005"],
                "promoted_hits": [],
            }
            crec, rrec = make_commit_reveal(
                task_id=shard_id, owner_id="owner-a", agent_id="gpu-a", lease_version=1, artifact=art, salt="0123456789abcdef0123456789abcdef"
            )
            env = {
                "envelope_version": "1.0",
                "commit": crec.to_dict(),
                "commit_signature": sign_canonical_payload(seed_hex, crec.to_dict(), domain=COMMIT_SIGNATURE_DOMAIN),
                "reveal": rrec.to_dict(),
            }
            sub_res = submit_gpu_shard_envelope(arena_dir=arena_dir, envelope=env, gpu_stack="test_gnina")
            self.assertTrue(sub_res["verifier_passed"])

            sampled = select_spot_audit_ligands(shard_spec, k=5, audit_seed="fixed-seed")
            self.assertEqual(len(sampled), 5)

            # Orthogonal scoring check (monotonic rescaled scores -> Spearman = 1.0)
            orth_scores = {x["opaque_id"]: round(scores[x["opaque_id"]] * 1.3 - 1.0, 4) for x in sampled}
            audit = verify_gpu_shard_orthogonal_spot_check(
                arena_dir=arena_dir,
                shard_id=shard_id,
                agent_id="gpu-a",
                spot_scores=orth_scores,
                audit_engine="smina_vina_orthogonal_v1",
                mode="ORTHOGONAL_ENGINE_CROSSCHECK",
            )
            self.assertTrue(audit["passed"])
            self.assertEqual(audit["compute_trust_mode"], "ORTHOGONAL_SPOT_CHECKED")
            self.assertAlmostEqual(audit["spearman_rho"], 1.0, places=3)

    def test_faers_two_drug_ddi_verification_catches_mismatch(self) -> None:
        class _MockClient:
            def openfda_faers_reactions(self, drug: str) -> dict:
                return {"found": True, "psychiatric_signals": [{"term": "INSOMNIA", "count": 50}], "cardiac_signals": [], "top_reactions": []}

            def openfda_faers_ddi_pair_count(self, drug_a: str, drug_b: str, reaction_pt: str | None = None) -> dict:
                return {"queried": True, "found": True, "count": 120, "drug_a": drug_a, "drug_b": drug_b, "term": reaction_pt}

        art = {
            "task_id": "t_ddi",
            "task_type": "SAFETY_FAERS_DDI",
            "gene": "PDE4B",
            "drug_name": "ROFLUMILAST",
            "parent_name": "ROFLUMILAST",
            "ssri_prazosin_ddi_risk": "MODERATE",
            "bbb_penetration_verdict": "CNS_VIABLE",
            "faers_psychiatric_signals": [{"term": "INSOMNIA", "count": 50}],
            "faers_cardiac_signals": [],
            "faers_ddi_pair_signals": [{"co_drug": "SERTRALINE", "term": "INSOMNIA", "count": 12}],  # wrong vs live 120!
            "clinical_safety_summary": "Research synthesis caveat noted.",
        }
        crec, rrec = make_commit_reveal(
            task_id="t_ddi", owner_id="ext1", agent_id="ag1", lease_version=1, artifact=art, salt="abcdef0123456789abcdef0123456789"
        )
        ver = verify_tribunal_submission(
            {"commit": crec.to_dict(), "reveal": rrec.to_dict()},
            leased_task={"task_id": "t_ddi", "task_type": "SAFETY_FAERS_DDI", "gene": "PDE4B"},
            client=_MockClient(),
            verify_live_apis=True,
        )
        self.assertFalse(ver.passed)
        self.assertTrue(any("FAERS two-drug DDI mismatch" in f for f in ver.failures))
        self.assertTrue(any("spontaneous-report disproportionality flags" in w for w in ver.warnings))


class FrontierGeneticsAndBlindingTests(unittest.TestCase):
    def test_moesm4_frontier_tables_and_charter_rules(self) -> None:
        moesm4 = REPO_ROOT / "data" / "cache" / "MOESM4_ESM.xlsx"
        if not moesm4.exists():
            self.skipTest("MOESM4_ESM.xlsx not cached in test environment")
        parsed = parse_moesm4_frontier_tables(moesm4)
        self.assertEqual(len(parsed["novelty_st7"]), 95)
        self.assertGreater(parsed["st19_n_tested"], 800)
        self.assertAlmostEqual(parsed["global_rg_ptsd_mdd"]["rg"], 0.8337, places=3)
        # Verify Charter v3.1 locked rules
        self.assertIn("LSM4", RULED_OUT_REASONS)
        self.assertIn("PEBP1", ARCHIVED_PILOT_GENES)
        self.assertFalse(CURATED_STRUCTURE_READINESS["IP6K1"]["ready"])
        self.assertEqual(CURATED_STRUCTURE_READINESS["IP6K1"]["score"], 0)
        self.assertEqual(CURATED_STRUCTURE_READINESS["GRM8"]["cns_paralogs"], ["GRM4", "GRM7"])

    def test_board_blinds_frontier_bakeoff_direction_signs(self) -> None:
        arena_dir = REPO_ROOT / "arenas" / "ptsd_2024"
        if not (arena_dir / "frontier_genetics_bakeoff.json").exists():
            self.skipTest("frontier_genetics_bakeoff.json not yet generated")
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "board.json"
            bundle = build_board_bundle(arena_dir=arena_dir, out_path=out_path)
            fbo = bundle.get("frontier_genetics_bakeoff") or {}
            self.assertTrue(fbo.get("bakeoff_scoreboard"))
            for row in fbo["bakeoff_scoreboard"] + fbo.get("exploratory_tier_b_reserve_candidates", []):
                self.assertNotIn(row.get("direction_sign"), ("risk_up", "risk_down"))
            pl = bundle.get("prediction_ledger") or {}
            if pl:
                self.assertTrue(pl["scorecard"]["valid_signatures"])


if __name__ == "__main__":
    unittest.main()
