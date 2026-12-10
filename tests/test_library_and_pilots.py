"""Unit tests for CNS MPO scoring, library curation filters, B3DB/openFDA parsers, and pilot specs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from swarm_hunt.library import (
    build_cns_repurposing_library,
    compute_cns_mpo_4param,
    compute_pfizer_cns_mpo,
    has_permanently_charged_cation,
)
from swarm_hunt.pilots import PILOT_SPECS, _slice_sequence, build_boltz2_yaml
from swarm_hunt.sources import parse_b3db_tsv, parse_openfda_dea_schedule, select_best_openfda_label
from swarm_hunt.undrugged import classify_undrugged_target


class _FakeLibClient:
    def chembl_clinical_small_molecules(self, *, min_phase: int = 3, max_records: int = 4000):
        return [
            # Clean approved CNS drug
            {
                "molecule_chembl_id": "CHEMBL113",
                "pref_name": "CAFFEINE",
                "max_phase": "4.0",
                "withdrawn_flag": False,
                "oral": True,
                "black_box_warning": False,
                "molecule_structures": {"canonical_smiles": "Cn1c(=O)c2c(ncn2C)n(C)c1=O"},
                "molecule_properties": {"mw_freebase": "194.19", "alogp": "-1.03", "psa": "61.82", "hbd": 0},
                "molecule_hierarchy": {"parent_chembl_id": "CHEMBL113"},
                "atc_classifications": ["N06BC01"],
            },
            # Empirical BBB- must be excluded even with high 4-param score
            {
                "molecule_chembl_id": "CHEMBL550",
                "pref_name": "PILOCARPINE",
                "max_phase": "4.0",
                "withdrawn_flag": False,
                "oral": True,
                "black_box_warning": False,
                "molecule_structures": {"canonical_smiles": "CC[C@H]1[C@@H](Cc2cncn2C)COC1=O"},
                "molecule_properties": {"mw_freebase": "208.26", "alogp": "0.5", "psa": "44.12", "hbd": 0},
                "molecule_hierarchy": {"parent_chembl_id": "CHEMBL550"},
                "atc_classifications": ["N07AX01"],
            },
            # Radiotracer [18F] must be excluded
            {
                "molecule_chembl_id": "CHEMBL2030434",
                "pref_name": "FLUDEOXYGLUCOSE F 18",
                "max_phase": "4.0",
                "withdrawn_flag": False,
                "oral": False,
                "black_box_warning": False,
                "molecule_structures": {"canonical_smiles": "OC[C@H]1OC(O)[C@H]([18F])[C@@H](O)[C@@H]1O"},
                "molecule_properties": {"mw_freebase": "181.15", "alogp": "-1.5", "psa": "90.0", "hbd": 4},
                "molecule_hierarchy": {"parent_chembl_id": "CHEMBL2030434"},
                "atc_classifications": ["V09IX04"],
            },
            # Cytotoxic alkylator ATC L01 (Busulfan) must be excluded
            {
                "molecule_chembl_id": "CHEMBL820",
                "pref_name": "BUSULFAN",
                "max_phase": "4.0",
                "withdrawn_flag": False,
                "oral": True,
                "black_box_warning": True,
                "molecule_structures": {"canonical_smiles": "CS(=O)(=O)OCCCCOS(C)(=O)=O"},
                "molecule_properties": {"mw_freebase": "246.31", "alogp": "-0.28", "psa": "86.74", "hbd": 0},
                "molecule_hierarchy": {"parent_chembl_id": "CHEMBL820"},
                "atc_classifications": ["L01AB01"],
            },
            # Permanently charged quaternary cation must be excluded
            {
                "molecule_chembl_id": "CHEMBL703",
                "pref_name": "SUXAMETHONIUM",
                "max_phase": "4.0",
                "withdrawn_flag": False,
                "oral": False,
                "black_box_warning": False,
                "molecule_structures": {"canonical_smiles": "C[N+](C)(C)CCOC(=O)CCC(=O)OCC[N+](C)(C)C"},
                "molecule_properties": {"mw_freebase": "290.40", "alogp": "-1.0", "psa": "52.6", "hbd": 0},
                "molecule_hierarchy": {"parent_chembl_id": "CHEMBL703"},
                "atc_classifications": ["M03AB01"],
            },
        ]

    def load_b3db_index(self):
        return {}

    def lookup_b3db(self, *, name: str = "", smiles: str | None = None):
        if name.lower() == "caffeine":
            return {"bbb_class": "BBB+", "log_bb": 0.1, "bbb_conflict": False}
        if name.lower() == "pilocarpine":
            return {"bbb_class": "BBB-", "log_bb": -1.2, "bbb_conflict": False}
        return {}


class TestCnsLibraryAndQualification(unittest.TestCase):
    def test_pfizer_cns_mpo_ideal_cns_drug(self) -> None:
        score = compute_pfizer_cns_mpo(
            alogp=2.5, logd=1.8, mw=300.0, tpsa=60.0, hbd=0, most_basic_pka=7.5
        )
        self.assertEqual(score, 6.0)

    def test_pfizer_cns_mpo_poor_peripheral_drug(self) -> None:
        score = compute_pfizer_cns_mpo(
            alogp=6.0, logd=5.0, mw=600.0, tpsa=160.0, hbd=5, most_basic_pka=11.0
        )
        self.assertEqual(score, 0.0)

    def test_pfizer_cns_mpo_requires_logd_and_4param_honest(self) -> None:
        self.assertIsNone(
            compute_pfizer_cns_mpo(alogp=2.5, logd=None, mw=300.0, tpsa=60.0, hbd=0, most_basic_pka=None)
        )
        self.assertEqual(compute_cns_mpo_4param(alogp=2.5, mw=300.0, tpsa=60.0, hbd=0), 4.0)

    def test_quaternary_cation_filter_preserves_neutral_dipoles(self) -> None:
        self.assertTrue(has_permanently_charged_cation("C[N+](C)(C)CCOC(=O)CCC(=O)OCC[N+](C)(C)C"))
        self.assertTrue(has_permanently_charged_cation("CC(C[N+](C)(C)C)OC(N)=O"))
        # Neutral sulfoxide (modafinil), nitro, azide, N-oxide must pass
        self.assertFalse(has_permanently_charged_cation("NC(=O)C[S+]([O-])C(c1ccccc1)c1ccccc1"))
        self.assertFalse(has_permanently_charged_cation("O=[N+]([O-])c1ccccc1"))
        self.assertFalse(has_permanently_charged_cation("Cc1cn([C@H]2C[C@H](N=[N+]=[N-])[C@@H](CO)O2)c(=O)[nH]c1=O"))
        self.assertFalse(has_permanently_charged_cation("CNC1=Nc2ccc(Cl)cc2C(c2ccccc2)=[N+]([O-])C1"))

    def test_library_builder_excludes_bbb_minus_radiotracers_chemo_and_cations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = build_cns_repurposing_library(client=_FakeLibClient(), out_dir=Path(tmp))  # type: ignore[arg-type]
            self.assertEqual(summary["counts"]["curated_total"], 1)
            self.assertEqual(summary["counts"]["empirical_bbb_minus"], 0)
            self.assertEqual(summary["rejected"]["empirical_bbb_minus"], 1)
            self.assertEqual(summary["rejected"]["radioisotope"], 1)
            self.assertEqual(summary["rejected"]["excluded_atc_chemo_diagnostic_topical"], 1)
            self.assertEqual(summary["rejected"]["permanently_charged_cation"], 1)
            full = json.loads((Path(tmp) / "cns_repurposing_library_v1_full.json").read_text(encoding="utf-8"))
            self.assertEqual([r["chembl_id"] for r in full], ["CHEMBL113"])

    def test_constraint_lethality_demoted_out_of_tier_a(self) -> None:
        tier, _, _ = classify_undrugged_target(
            gene="BPTF",
            ensembl_id="ENSG00000171634",
            uniprot_ids=["Q12830"],
            tractability={"SM": ["High-Quality Pocket"]},
            af={"mean_plddt": 75.7, "frac_very_high": 0.4, "frac_confident": 0.3, "length": 3046},
            pdb_count=21,
            qualification={"gnomad_loeuf": 0.091, "mouse_lethality_flag": True},
        )
        self.assertEqual(tier, "TIER_C_CONSTRAINT_LIABILITY")

    def test_boltz2_yaml_and_pilot_integrity(self) -> None:
        yml = build_boltz2_yaml("MKTAYIAK", "COc1ccccc1")
        self.assertIn("version: 1", yml)
        self.assertIn("sequence: MKTAYIAK", yml)
        self.assertIn("smiles: 'COc1ccccc1'", yml)
        self.assertIn("affinity:", yml)
        # Apo template works without ligand
        apo = build_boltz2_yaml("MKTAYIAK", None)
        self.assertNotIn("affinity:", apo)
        # Core-essential BPTF must NOT be in active PILOT_SPECS
        self.assertNotIn("BPTF", PILOT_SPECS)
        self.assertIn("ARHGAP15", PILOT_SPECS)
        # SNRK domain slice must include stabilizing UBA domain (residues 11-340)
        seq, s, e, lbl = _slice_sequence({"sequence": "A" * 765}, PILOT_SPECS["SNRK"]["domain_slice_mode"])
        self.assertEqual((s, e, len(seq)), (11, 340, 330))
        self.assertIn("UBA", lbl)

    def test_openfda_negation_and_homeopathic_filtering(self) -> None:
        gabapentin_rec = {
            "controlled_substance": ["9.1 Controlled Substance Gabapentin is not a scheduled drug."],
            "drug_abuse_and_dependence": ["9.1 Controlled Substance Gabapentin is not a scheduled drug."],
        }
        self.assertEqual(parse_openfda_dea_schedule(gabapentin_rec), "Non-scheduled (FDA label)")

        perampanel_rec = {
            "controlled_substance": ["Perampanel tablets are listed as a Schedule III controlled substance."],
        }
        self.assertEqual(parse_openfda_dea_schedule(perampanel_rec), "Schedule III (FDA label)")

        homeo = {
            "openfda": {
                "product_type": ["HUMAN OTC DRUG"],
                "generic_name": ["A, B, C, D, DIETHYLSTILBESTROL, TEFLON"],
            },
            "spl_product_data_elements": ["HPUS"],
        }
        rec, kind = select_best_openfda_label([homeo], "DIETHYLSTILBESTROL")
        self.assertIsNone(rec)
        self.assertEqual(kind, "none")

    def test_b3db_quality_group_and_logbb_preservation(self) -> None:
        tsv = (
            "NO.\tcompound_name\tIUPAC_name\tSMILES\tCID\tlogBB\tBBB+/BBB-\tInchi\tthreshold\treference\tgroup\tcomments\n"
            "1\testradiol\tx\tSMI_E2\t1\t\tBBB+\t\t\t\tB\t\n"
            "2\testradiol\tx\tSMI_E2\t1\t\tBBB-\t\t\t\tC\t\n"
            "3\tsertraline\tx\tSMI_SERT\t2\t1.6\tBBB+\t\t\t\tA\t\n"
            "4\tsertraline\tx\tSMI_SERT\t2\t\tBBB+\t\t\t\tB\t\n"
        )
        by_name, by_smiles = parse_b3db_tsv(tsv)
        self.assertEqual(by_name["estradiol"]["bbb_class"], "BBB+")
        self.assertEqual(by_name["sertraline"]["log_bb"], 1.6)
        self.assertEqual(by_smiles["SMI_SERT"]["log_bb"], 1.6)


if __name__ == "__main__":
    unittest.main()
