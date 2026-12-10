"""Unit tests for undrugged Tier-1 structural triage classification."""

from __future__ import annotations

import unittest

from swarm_hunt.undrugged import classify_undrugged_target


class TestUndruggedTriage(unittest.TestCase):
    def test_unmapped_lncrna_is_tier_c(self) -> None:
        tier, _, _ = classify_undrugged_target(
            gene="RP11-552I14.1",
            ensembl_id=None,
            uniprot_ids=[],
            tractability={},
            af=None,
            pdb_count=0,
        )
        self.assertEqual(tier, "TIER_C_NON_PROTEIN_OR_UNMAPPED")

    def test_sm_pocket_with_pdb_is_tier_a_ready_to_dock(self) -> None:
        tier, _, _ = classify_undrugged_target(
            gene="GRM8",
            ensembl_id="ENSG00000179603",
            uniprot_ids=["O00222"],
            tractability={"SM": ["High-Quality Pocket", "Druggable Family"]},
            af={"mean_plddt": 78.5, "frac_very_high": 0.45, "frac_confident": 0.25, "length": 908},
            pdb_count=3,
        )
        self.assertEqual(tier, "TIER_A_READY_TO_DOCK")

    def test_low_plddt_pocket_needs_boltz_gap(self) -> None:
        tier, _, _ = classify_undrugged_target(
            gene="FOXP2",
            ensembl_id="ENSG00000128573",
            uniprot_ids=["O15409"],
            tractability={"SM": []},
            af={"mean_plddt": 59.2, "frac_very_high": 0.13, "frac_confident": 0.26, "length": 715},
            pdb_count=2,
        )
        self.assertEqual(tier, "TIER_B_BOLTZ_GAP")

    def test_alphafold_isoform_fragment_routed_to_tier_b(self) -> None:
        tier, _, rationale = classify_undrugged_target(
            gene="PCLO",
            ensembl_id="ENSG00000186472",
            uniprot_ids=["Q9Y6V0"],
            tractability={"SM": ["Med-Quality Pocket"]},
            af={
                "entry_id": "AF-Q9Y6V0-3-F1",
                "is_isoform_or_fragment": True,
                "mean_plddt": 66.12,
                "frac_very_high": 0.315,
                "frac_confident": 0.042,
                "length": 356,
            },
            pdb_count=1,
        )
        self.assertEqual(tier, "TIER_B_BOLTZ_GAP")
        self.assertIn("isoform", rationale.lower())


if __name__ == "__main__":
    unittest.main()
