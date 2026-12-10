"""Unit tests for ad-safe wording rules, Rung-2 verifier, honeypots, and adversarial bypasses."""

from __future__ import annotations

import copy
import unittest
from typing import Any

from crosscheck_core.canonical import canonical_json_bytes, compute_commit_hash, sha256_hex
from swarm_hunt.schema import REQUIRED_DISCLAIMER, check_ad_safe_text
from swarm_hunt.verifier import _reseal_envelope, generate_honeypots, verify_envelope


class FakeSourceClient:
    """Offline mock of Open Targets, ChEMBL, and ClinicalTrials.gov for unit tests."""

    def open_targets_resolve_gene(self, symbol: str) -> dict[str, Any] | None:
        if symbol == "GRIA1":
            return {"ensembl_id": "ENSG00000155511", "approved_symbol": "GRIA1"}
        if symbol == "GRM8":
            return {"ensembl_id": "ENSG00000179603", "approved_symbol": "GRM8"}
        return None

    def open_targets_target_details(self, ensembl_id: str) -> dict[str, Any]:
        if ensembl_id == "ENSG00000155511":
            return {
                "id": "ENSG00000155511",
                "approvedSymbol": "GRIA1",
                "drugAndClinicalCandidates": {
                    "count": 1,
                    "rows": [{"drug": {"id": "CHEMBL1214124", "name": "PERAMPANEL"}}],
                },
            }
        if ensembl_id == "ENSG00000120251":
            return {
                "id": "ENSG00000120251",
                "approvedSymbol": "GRIA2",
                "drugAndClinicalCandidates": {"count": 0, "rows": []},
            }
        if ensembl_id == "ENSG00000179603":
            return {
                "id": "ENSG00000179603",
                "approvedSymbol": "GRM8",
                "drugAndClinicalCandidates": {"count": 0, "rows": []},
            }
        return {}

    def chembl_molecule(self, chembl_id: str) -> dict[str, Any] | None:
        if chembl_id == "CHEMBL1214124":
            return {"molecule_chembl_id": "CHEMBL1214124", "max_phase": "4.0", "withdrawn_flag": False}
        if chembl_id == "CHEMBL404849":
            return {"molecule_chembl_id": "CHEMBL404849", "max_phase": "4.0", "withdrawn_flag": True}
        return None

    def chembl_mechanisms(self, molecule_chembl_id: str) -> list[dict[str, Any]]:
        if molecule_chembl_id == "CHEMBL1214124":
            return [{"mec_id": 1001, "action_type": "ANTAGONIST", "target_chembl_id": "CHEMBL3000"}]
        return []

    def ctgov_get_study(self, nct_id: str) -> dict[str, Any] | None:
        if nct_id.startswith("NCT033675"):
            return {
                "protocolSection": {
                    "identificationModule": {"nctId": nct_id, "briefTitle": "Perampanel in PTSD"},
                    "conditionsModule": {"conditions": ["Post-Traumatic Stress Disorder"]},
                }
            }
        if nct_id == "NCT00000102":
            return {
                "protocolSection": {
                    "identificationModule": {"nctId": "NCT00000102", "briefTitle": "Congenital Adrenal Hyperplasia"},
                    "conditionsModule": {"conditions": ["Congenital Adrenal Hyperplasia"]},
                }
            }
        return None


def _make_valid_gria1_envelope() -> dict[str, Any]:
    artifact: dict[str, Any] = {
        "task": "hunt.s1s3.map_and_registry",
        "task_id": "ptsd_2024:s1s3:GRIA1",
        "arena_id": "ptsd_2024",
        "condition": "PTSD",
        "gene": "GRIA1",
        "approved_symbol": "GRIA1",
        "ensembl_id": "ENSG00000155511",
        "genetic_direction": {"value": "unknown", "source": "none in Supp. Tables 16/17/20"},
        "versions": {"open_targets": "26.09", "chembl": "ChEMBL_37", "ctgov_snapshot": "2026-12-08"},
        "summary": {
            "unique_molecules": 1,
            "molecules_with_ctgov_hits": 1,
        },
        "drugs": [
            {
                "chembl_id": "CHEMBL1214124",
                "name": "PERAMPANEL",
                "max_stage": "APPROVAL",
                "action_type": "ANTAGONIST",
                "chembl_withdrawn_flag": False,
                "mechanism_of_action": "Glutamate receptor ionotropic, AMPA 1 antagonist",
                "ptsd_registry_total_count": 1,
                "ptsd_registry_hits": [{"nct_id": "NCT03367533"}],
            }
        ],
        "rung": 1,
        "label": REQUIRED_DISCLAIMER,
    }
    salt = "fedcba9876543210fedcba9876543210"
    commit_sha = compute_commit_hash(
        task_id=artifact["task_id"],
        owner_id="house:stephen",
        agent_id="house-runner",
        lease_version=1,
        artifact=artifact,
        salt=salt,
    )
    return {
        "runner": {"owner_id": "house:stephen", "agent_id": "house-runner"},
        "commit": {
            "task_id": artifact["task_id"],
            "owner_id": "house:stephen",
            "agent_id": "house-runner",
            "lease_version": 1,
            "commit_sha256": commit_sha,
            "committed_at_utc": "2026-12-08T00:00:00Z",
        },
        "reveal": {
            "salt": salt,
            "artifact_sha256": sha256_hex(canonical_json_bytes(artifact)),
            "artifact": artifact,
        },
    }


class TestAdSafeAndHoneypots(unittest.TestCase):
    def test_ad_safe_rules(self) -> None:
        self.assertEqual(check_ad_safe_text("machine-checked gene-drug link", rung=2), [])
        self.assertNotEqual(check_ad_safe_text("This drug cures PTSD fast", rung=2), [])
        self.assertNotEqual(check_ad_safe_text("Take 50 mg daily", rung=2), [])
        # "no PTSD trial found" is forbidden below Rung 4
        self.assertNotEqual(check_ad_safe_text("no PTSD trial found", rung=2), [])
        self.assertNotEqual(check_ad_safe_text("no PTSD trial found", rung=3), [])
        self.assertEqual(check_ad_safe_text("no PTSD trial found", rung=4), [])

    def test_valid_envelope_passes_rung2_and_all_5_honeypots_caught(self) -> None:
        client = FakeSourceClient()
        valid = _make_valid_gria1_envelope()
        res = verify_envelope(valid, client=client, verify_live_apis=True)  # type: ignore[arg-type]
        self.assertTrue(res.passed, f"Expected valid envelope to pass, got: {res.failures}")
        self.assertEqual(res.granted_rung, 2)

        honeypots = generate_honeypots(valid)
        self.assertEqual(len(honeypots), 5)
        for name, hp_env in honeypots:
            hp_res = verify_envelope(hp_env, client=client, verify_live_apis=True)  # type: ignore[arg-type]
            self.assertFalse(hp_res.passed, f"Honeypot {name} slipped past verifier!")
            self.assertEqual(hp_res.granted_rung, 1)

    def test_adversarial_bypasses_all_blocked(self) -> None:
        client = FakeSourceClient()
        base = _make_valid_gria1_envelope()

        # 1. Wrong-condition NCT hidden at position #11 (beyond legacy 10-NCT cap)
        b1 = copy.deepcopy(base)
        hits11 = [{"nct_id": f"NCT033675{i:02d}"} for i in range(10)] + [{"nct_id": "NCT00000102"}]
        b1["reveal"]["artifact"]["drugs"][0]["ptsd_registry_hits"] = hits11
        b1["reveal"]["artifact"]["drugs"][0]["ptsd_registry_total_count"] = 11
        r1 = verify_envelope(_reseal_envelope(b1), client=client, verify_live_apis=True)  # type: ignore[arg-type]
        self.assertFalse(r1.passed, "Wrong-condition NCT at index 11 slipped past verifier!")

        # 2. Fabricated drug attached to an undrugged target (ot_drug_ids == set())
        b2 = copy.deepcopy(base)
        b2["reveal"]["artifact"]["gene"] = "GRM8"
        b2["reveal"]["artifact"]["approved_symbol"] = "GRM8"
        b2["reveal"]["artifact"]["ensembl_id"] = "ENSG00000179603"
        r2 = verify_envelope(_reseal_envelope(b2), client=client, verify_live_apis=True)  # type: ignore[arg-type]
        self.assertFalse(r2.passed, "Drug attached to undrugged target slipped past verifier!")

        # 3. Omitting ensembl_id on a resolvable gene
        b3 = copy.deepcopy(base)
        b3["reveal"]["artifact"]["ensembl_id"] = None
        b3["reveal"]["artifact"]["drugs"] = []
        b3["reveal"]["artifact"]["summary"] = {"unique_molecules": 0, "molecules_with_ctgov_hits": 0}
        r3 = verify_envelope(_reseal_envelope(b3), client=client, verify_live_apis=True)  # type: ignore[arg-type]
        self.assertFalse(r3.passed, "Omitted ensembl_id slipped past verifier!")

        # 4. Dropping all drugs from a drugged gene
        b4 = copy.deepcopy(base)
        b4["reveal"]["artifact"]["drugs"] = []
        b4["reveal"]["artifact"]["summary"] = {"unique_molecules": 0, "molecules_with_ctgov_hits": 0}
        r4 = verify_envelope(_reseal_envelope(b4), client=client, verify_live_apis=True)  # type: ignore[arg-type]
        self.assertFalse(r4.passed, "Omitted drugs on drugged target slipped past verifier!")

        # 5. Swapping BOTH ensembl_id and approved_symbol to GRIA2 on GRIA1 task
        b5 = copy.deepcopy(base)
        b5["reveal"]["artifact"]["ensembl_id"] = "ENSG00000120251"
        b5["reveal"]["artifact"]["approved_symbol"] = "GRIA2"
        b5["reveal"]["artifact"]["drugs"] = []
        b5["reveal"]["artifact"]["summary"] = {"unique_molecules": 0, "molecules_with_ctgov_hits": 0}
        r5 = verify_envelope(_reseal_envelope(b5), client=client, verify_live_apis=True)  # type: ignore[arg-type]
        self.assertFalse(r5.passed, "Dual ensembl+approved_symbol paralog swap slipped past verifier!")

        # 6. Action type UNKNOWN when ChEMBL has known action
        b6 = copy.deepcopy(base)
        b6["reveal"]["artifact"]["drugs"][0]["action_type"] = "UNKNOWN"
        r6 = verify_envelope(_reseal_envelope(b6), client=client, verify_live_apis=True)  # type: ignore[arg-type]
        self.assertFalse(r6.passed, "UNKNOWN action_type slipped past verifier!")

        # 7. Fabricated genetic direction citing valid Table 16 for a non-TWAS gene
        b7 = copy.deepcopy(base)
        b7["reveal"]["artifact"]["genetic_direction"] = {
            "value": "up",
            "source": "Nievergelt et al. 2024 Supp. Table 16 (row 999)",
        }
        r7 = verify_envelope(_reseal_envelope(b7), client=client, verify_live_apis=True)  # type: ignore[arg-type]
        self.assertFalse(r7.passed, "Fabricated Table 16 direction on non-TWAS gene slipped past verifier!")

        # 8. Commit task_id mismatch vs artifact task_id
        b8 = copy.deepcopy(base)
        b8["commit"]["task_id"] = "ptsd_2024:s1s3:WRONG"
        r8 = verify_envelope(_reseal_envelope(b8), client=client, verify_live_apis=True)  # type: ignore[arg-type]
        self.assertFalse(r8.passed, "Commit task_id mismatch slipped past verifier!")

        # 9. Summary count lie
        b9 = copy.deepcopy(base)
        b9["reveal"]["artifact"]["summary"]["unique_molecules"] = 99
        r9 = verify_envelope(_reseal_envelope(b9), client=client, verify_live_apis=True)  # type: ignore[arg-type]
        self.assertFalse(r9.passed, "Summary unique_molecules lie slipped past verifier!")


if __name__ == "__main__":
    unittest.main()
