"""End-to-end tests for the 2-minute PDE4B CR3 canary Rung-3 onboarding wedge."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

from swarm_hunt.canary import (
    canary_shard_id,
    get_pde4b_canary_spec,
    verify_pde4b_canary_submission,
)
from swarm_hunt.canary_cli import main as swarmhunt_main
from swarm_hunt.server import (
    attest_owner,
    create_live_server,
    mint_registration_token,
    promote_owner,
)


class TestPDE4BCanaryWedge(unittest.TestCase):
    def _make_sample_artifact(self, spec: dict, *, engine: str = "gnina") -> dict:
        return {
            "shard_id": spec["shard_id"],
            "canary_spec_sha256": spec["canary_spec_sha256"],
            "scoring_engine": engine,
            "scoring_metric": "CNNaffinity" if engine == "gnina" else "Vina_neg_kcal",
            "metals_retained": True,
            "cr3_retained": True,
            "pde4b_scores": {
                "CHEMBL1782306": 7.62,
                "CHEMBL193240": 7.18,
                "CHEMBL4541964": 6.24,
            },
            "pde4d_scores": {
                "CHEMBL1782306": 6.81,
                "CHEMBL193240": 7.12,
                "CHEMBL4541964": 6.69,
            },
        }

    def test_offline_cli_roundtrip_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            key_p = d / "alice.key.json"
            task_p = d / "task.json"
            art_p = d / "art.json"
            env_p = d / "sealed.json"

            self.assertEqual(swarmhunt_main(["keygen", "--owner", "alice-lab", "--agent", "alice-t4-01", "--out", str(key_p)]), 0)
            self.assertEqual(swarmhunt_main(["claim", "--canary", "--offline", "--out", str(task_p)]), 0)

            spec = json.loads(task_p.read_text(encoding="utf-8"))["task"]
            self.assertEqual(spec["shard_id"], canary_shard_id("ptsd_2024"))
            self.assertEqual(len(spec["compounds"]), 3)
            art_p.write_text(json.dumps(self._make_sample_artifact(spec)), encoding="utf-8")

            self.assertEqual(
                swarmhunt_main(["submit", "--key", str(key_p), "--task", str(task_p), "--artifact", str(art_p), "--out", str(env_p)]),
                0,
            )
            env = json.loads(env_p.read_text(encoding="utf-8"))
            key_doc = json.loads(key_p.read_text(encoding="utf-8"))
            ok, fails, digest = verify_pde4b_canary_submission(env, expected_pubkey_hex=key_doc["pubkey_hex"])
            self.assertTrue(ok, fails)
            self.assertEqual(len(digest), 64)

            # Tampering a score after signing MUST fail commit-reveal verification
            tampered = json.loads(json.dumps(env))
            tampered["reveal"]["artifact"]["pde4b_scores"]["CHEMBL1782306"] = 9.99
            ok_t, fails_t, _ = verify_pde4b_canary_submission(tampered, expected_pubkey_hex=key_doc["pubkey_hex"])
            self.assertFalse(ok_t)
            self.assertTrue(any("digest mismatch" in f.lower() for f in fails_t))

            # Missing metals_retained MUST fail
            bad_art = self._make_sample_artifact(spec)
            bad_art["metals_retained"] = False
            art_bad_p = d / "art_bad.json"
            art_bad_p.write_text(json.dumps(bad_art), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                swarmhunt_main(["submit", "--key", str(key_p), "--task", str(task_p), "--artifact", str(art_bad_p), "--out", str(d / "bad.json")])

    def test_live_server_single_owner_stays_rung2_and_two_independent_owners_reach_rung3(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            arena_dir = root / "arenas" / "ptsd_2024"
            arena_dir.mkdir(parents=True)
            (root / "site" / "data").mkdir(parents=True)

            # Two distinct attested & promoted independent external owners
            for owner, agent in (("ext-owner-alpha", "alpha-t4"), ("ext-owner-beta", "beta-l4")):
                attest_owner(
                    arena_dir,
                    owner_id=owner,
                    attested_model_family="cuda_gnina_v1",
                    vetted_by="stephen",
                    method="direct_canary_test",
                )
            tok_a = mint_registration_token(arena_dir, owner_id="ext-owner-alpha", agent_id="alpha-t4", max_uses=1)["token"]
            tok_b = mint_registration_token(arena_dir, owner_id="ext-owner-beta", agent_id="beta-l4", max_uses=1)["token"]

            httpd, _state = create_live_server(
                root=root,
                arena_id="ptsd_2024",
                host="127.0.0.1",
                port=0,
                require_registration_token=True,
                verify_live_apis=False,
                rate_limit_enabled=False,
            )
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            thr = threading.Thread(target=httpd.serve_forever, daemon=True)
            thr.start()
            try:
                spec = get_pde4b_canary_spec("ptsd_2024")
                work = root / "client_work"
                work.mkdir()

                # Owner 1: keygen -> register -> promote -> claim --canary -> submit
                k1 = work / "alpha.key.json"
                t1 = work / "alpha.task.json"
                a1 = work / "alpha.art.json"
                e1 = work / "alpha.env.json"
                self.assertEqual(swarmhunt_main(["keygen", "--owner", "ext-owner-alpha", "--agent", "alpha-t4", "--out", str(k1)]), 0)
                self.assertEqual(swarmhunt_main(["register", "--base-url", base, "--key", str(k1), "--model-family", "cuda_gnina_v1", "--token", tok_a]), 0)
                promote_owner(arena_dir, owner_id="ext-owner-alpha", weight_milli=500, vetted_by="stephen", reason="canary test")
                self.assertEqual(swarmhunt_main(["claim", "--canary", "--base-url", base, "--key", str(k1), "--out", str(t1)]), 0)
                a1.write_text(json.dumps(self._make_sample_artifact(spec)), encoding="utf-8")
                self.assertEqual(swarmhunt_main(["submit", "--key", str(k1), "--task", str(t1), "--artifact", str(a1), "--base-url", base, "--out", str(e1)]), 0)

                # After 1 owner: MUST remain Rung 2 (0 shards at Rung 3 — single-owner != replication!)
                sub_doc_1 = json.loads((arena_dir / "gpu_submissions.json").read_text(encoding="utf-8"))
                self.assertEqual(sub_doc_1["verified_submissions"], 1)
                self.assertEqual(sub_doc_1["shards_at_rung3"], 0)
                self.assertEqual(sub_doc_1["tallies"][spec["shard_id"]]["granted_rung"], 2)

                # Owner 2 (independent Ed25519 owner): keygen -> register -> promote -> claim --canary -> submit
                k2 = work / "beta.key.json"
                t2 = work / "beta.task.json"
                a2 = work / "beta.art.json"
                e2 = work / "beta.env.json"
                self.assertEqual(swarmhunt_main(["keygen", "--owner", "ext-owner-beta", "--agent", "beta-l4", "--out", str(k2)]), 0)
                self.assertEqual(swarmhunt_main(["register", "--base-url", base, "--key", str(k2), "--model-family", "cuda_gnina_v1", "--token", tok_b]), 0)
                promote_owner(arena_dir, owner_id="ext-owner-beta", weight_milli=500, vetted_by="stephen", reason="canary test")
                self.assertEqual(swarmhunt_main(["claim", "--canary", "--base-url", base, "--key", str(k2), "--out", str(t2)]), 0)
                # Slightly jittered GPU scores (+/- 0.02) preserving exact physical ranking order -> MUST replicate cleanly!
                art2 = self._make_sample_artifact(spec)
                art2["pde4b_scores"]["CHEMBL1782306"] = 7.60
                a2.write_text(json.dumps(art2), encoding="utf-8")
                self.assertEqual(swarmhunt_main(["submit", "--key", str(k2), "--task", str(t2), "--artifact", str(a2), "--base-url", base, "--out", str(e2)]), 0)

                # After 2 independent attested owners agreeing: promotes to Rung 3!
                sub_doc_2 = json.loads((arena_dir / "gpu_submissions.json").read_text(encoding="utf-8"))
                self.assertEqual(sub_doc_2["verified_submissions"], 2)
                self.assertEqual(sub_doc_2["shards_at_rung3"], 1)
                tally = sub_doc_2["tallies"][spec["shard_id"]]
                self.assertEqual(tally["granted_rung"], 3)
                self.assertEqual(tally["independent_gpu_owners"], 2)
            finally:
                httpd.shutdown()
                httpd.server_close()


if __name__ == "__main__":
    unittest.main()
