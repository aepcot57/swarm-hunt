"""Unit & adversarial regression tests for all 4 Swarm Hunt programmatic & AI-verification engines."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import secrets
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Any

from crosscheck_core.canonical import make_commit_reveal, sha256_hex
from crosscheck_core.quorum import Rung
from crosscheck_core.signing import generate_ed25519_keypair, sign_canonical_payload
from swarm_hunt.calibration import (
    compute_agent_trust_weight_milli,
    generate_external_calibration_exam,
    grade_external_agent_calibration,
    run_20_honeypot_calibration,
    run_calibration_and_update_registry,
)
from swarm_hunt.genes import parse_ptsd_genes_from_xlsx
from swarm_hunt.gpu_broker import (
    build_gpu_shards,
    load_gpu_shard_secret,
    submit_gpu_shard_envelope,
    tally_gpu_shard_quorum,
    verify_gpu_shard_submission,
)
from swarm_hunt.runner import _extract_action_for_target
from swarm_hunt.sources import (
    extract_human_paralogs,
    is_sa_compatible_epmc_license,
    summarize_adult_brain_expression,
)
from swarm_hunt.tribunal import (
    append_agent_activity,
    compute_verdict_digest,
    sync_site_agent_activity,
    tally_tribunal_quorum,
    verify_tribunal_submission,
)
from swarm_hunt.undrugged import classify_undrugged_target
from swarm_hunt.verifier import verify_envelope


class _MockTribunalClient:
    """Offline mock SourceClient for deterministic Tribunal & Red-Team verification tests."""

    def open_targets_resolve_gene(self, symbol: str) -> dict[str, Any]:
        mapping = {
            "GRM8": "ENSG00000179603",
            "GRIA1": "ENSG00000155511",
            "CACNA1E": "ENSG00000198216",
            "BPTF": "ENSG00000171634",
        }
        return {"ensembl_id": mapping.get(symbol, "ENSG00000179603"), "approved_symbol": symbol}

    def open_targets_qualification(self, ensembl_id: str) -> dict[str, Any]:
        if ensembl_id == "ENSG00000171634":  # BPTF (CC0 gnomAD LOEUF=0.091 + CC BY IMPC embryonic lethality)
            return {
                "id": ensembl_id,
                "geneticConstraint": [{"constraintType": "lof", "oeUpper": 0.091}],
                "mousePhenotypes": [
                    {
                        "modelPhenotypeLabel": "embryonic lethality during organogenesis",
                        "modelPhenotypeClasses": [{"label": "mortality/aging"}],
                    }
                ],
                "baselineExpression": {
                    "rows": [{"datasourceId": "gtex", "unit": "TPM", "median": 9.5, "tissueBiosampleFromSource": "Brain - Cortex"}]
                },
                "homologues": [],
            }
        return {
            "id": ensembl_id,
            "geneticConstraint": [{"constraintType": "lof", "oeUpper": 0.687}],
            "mousePhenotypes": [],
            "baselineExpression": {
                "rows": [
                    {"datasourceId": "gtex", "unit": "TPM", "median": 2.1, "tissueBiosampleFromSource": "Brain - Amygdala"},
                    {"datasourceId": "gtex", "unit": "TPM", "median": 1.8, "tissueBiosampleFromSource": "Brain - Hippocampus"},
                ]
            },
            "homologues": [
                {"speciesId": "9606", "targetGeneSymbol": "GRM4", "targetGeneId": "ENSG00000124493", "queryPercentageIdentity": 74.1},
                {"speciesId": "10090", "targetGeneSymbol": "Grm8", "targetGeneId": "ENSMUSG00000024211", "queryPercentageIdentity": 98.5},
            ],
        }

    def ctgov_study_full(self, nct_id: str) -> dict[str, Any] | None:
        if nct_id in ("NCT01234567", "NCT03176953"):
            return {
                "hasResults": True,
                "protocolSection": {
                    "identificationModule": {
                        "briefTitle": "Randomized Trial of Perampanel for PTSD Extinction Recall",
                    },
                    "conditionsModule": {
                        "conditions": ["Posttraumatic Stress Disorder"],
                    },
                    "descriptionModule": {
                        "briefSummary": "Participants received daily perampanel or placebo for eight weeks assessing CAPS-5 change.",
                    },
                },
                "resultsSection": {
                    "outcomeMeasuresModule": {
                        "outcomeMeasures": [
                            {
                                "type": "PRIMARY",
                                "title": "Change in Clinician-Administered PTSD Scale (CAPS-5) Total Score",
                                "description": "Primary endpoint measured change from baseline CAPS-5 total symptom severity at week eight.",
                                "analyses": [{"pValue": "0.62", "statisticalMethod": "Mixed Models Analysis"}],
                            }
                        ]
                    }
                },
            }
        return None

    def europepmc_article_text(self, identifier: str) -> dict[str, Any]:
        return {
            "found": True,
            "identifier": identifier,
            "source_kind": "full_text_xml",
            "text": "Selective positive allosteric modulation of mGluR8 enhanced contextual fear extinction in rodents.",
        }

    def openfda_faers_reactions(self, drug_name: str, *, limit: int = 25) -> dict[str, Any]:
        if drug_name.upper() == "CLEAN_NO_FAERS":
            return {"queried": True, "found": False, "top_reactions": [], "psychiatric_signals": []}
        return {
            "queried": True,
            "found": True,
            "top_reactions": [
                {"term": "SEIZURE", "count": 1171},
                {"term": "AGGRESSION", "count": 504},
                {"term": "SOMNOLENCE", "count": 525},
            ],
            "psychiatric_signals": [
                {"term": "AGGRESSION", "count": 504},
                {"term": "SOMNOLENCE", "count": 525},
            ],
        }

    def openfda_drug_label(self, drug_name: str) -> dict[str, Any]:
        if drug_name.upper() == "PERAMPANEL":
            return {"found": True, "has_boxed_warning": True, "dea_schedule": "Schedule III (FDA label)"}
        return {"found": False, "has_boxed_warning": None}

    def lookup_b3db(self, *, name: str = "", smiles: str | None = None) -> dict[str, Any]:
        if name.upper() == "PERIPHERAL_ONLY_DRUG":
            return {"bbb_class": "BBB-", "log_bb": -1.5, "bbb_conflict": False}
        if name.upper() == "PERAMPANEL":
            return {"bbb_class": "BBB+", "log_bb": 0.4, "bbb_conflict": False}
        return {}


def _seal(art: dict[str, Any], *, agent_id: str, owner_id: str) -> dict[str, Any]:
    c, r = make_commit_reveal(
        task_id=str(art["task_id"]),
        owner_id=owner_id,
        agent_id=agent_id,
        lease_version=1,
        artifact=art,
        salt=secrets.token_hex(8),
    )
    return {"commit": c.to_dict(), "reveal": r.to_dict()}


def _write_synthetic_supp4_xlsx(dest: Path) -> None:
    """Build a minimal valid .xlsx workbook with colored cell fills and numeric pLI/CADD columns."""
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="All Genes" sheetId="1" r:id="rId1"/></sheets>'
        "</workbook>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        "</Relationships>"
    )
    # Style s="0" = default uncolored; s="1" = solid gray/green fill (fillId="2")
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fills count="3">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF92D050"/></patternFill></fill>'
        "</fills>"
        '<cellXfs count="2">'
        '<xf fillId="0"/>'
        '<xf fillId="2" applyFill="1"/>'
        "</cellXfs>"
        "</styleSheet>"
    )
    headers = [
        "Gene",
        "Locus",
        "Cytoband",
        "Total",
        "Tier",
        "GTEx brain",
        "Fetal Cortex",
        "Brain tissue TWAS",
        "Brain tissue eQTL SMR",
        "Blood pQTL SMR",
        "Gene pLI > 0.9",
        "SNPs with CADD > 12.37",
    ]
    shared_strings = list(headers) + ["SYN_HIGH", "1", "1p36", "SYN_LOW", "2", "2q14"]
    ss_idx = {s: i for i, s in enumerate(shared_strings)}
    ss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="{len(shared_strings)}" uniqueCount="{len(shared_strings)}">'
        + "".join(f"<si><t>{s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')}</t></si>" for s in shared_strings)
        + "</sst>"
    )

    def _col(idx: int) -> str:
        return chr(ord("A") + idx)

    header_cells = "".join(
        f'<c r="{_col(i)}1" t="s"><v>{ss_idx[h]}</v></c>' for i, h in enumerate(headers)
    )
    # Row 2: SYN_HIGH (Tier 1) has solid colored fills on GTEx brain, Fetal Cortex, Brain TWAS, eQTL SMR, pQTL SMR; pLI=0.98, CADD=18.4
    row2 = (
        f'<c r="A2" t="s"><v>{ss_idx["SYN_HIGH"]}</v></c>'
        f'<c r="B2" t="s"><v>{ss_idx["1"]}</v></c>'
        f'<c r="C2" t="s"><v>{ss_idx["1p36"]}</v></c>'
        '<c r="D2"><v>8</v></c>'
        '<c r="E2"><v>1</v></c>'
        '<c r="F2" s="1"/>'
        '<c r="G2" s="1"/>'
        '<c r="H2" s="1"/>'
        '<c r="I2" s="1"/>'
        '<c r="J2" s="1"/>'
        '<c r="K2"><v>0.98</v></c>'
        '<c r="L2"><v>18.4</v></c>'
    )
    # Row 3: SYN_LOW (Tier 2) has uncolored fills (s="0"), pLI=0.25 (<=0.9), CADD=9.5 (<=12.37)
    row3 = (
        f'<c r="A3" t="s"><v>{ss_idx["SYN_LOW"]}</v></c>'
        f'<c r="B3" t="s"><v>{ss_idx["2"]}</v></c>'
        f'<c r="C3" t="s"><v>{ss_idx["2q14"]}</v></c>'
        '<c r="D3"><v>4</v></c>'
        '<c r="E3"><v>2</v></c>'
        '<c r="F3" s="0"/>'
        '<c r="G3" s="0"/>'
        '<c r="H3" s="0"/>'
        '<c r="I3" s="0"/>'
        '<c r="J3" s="0"/>'
        '<c r="K3"><v>0.25</v></c>'
        '<c r="L3"><v>9.5</v></c>'
    )
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        f'<row r="1">{header_cells}</row>'
        f'<row r="2">{row2}</row>'
        f'<row r="3">{row3}</row>'
        "</sheetData></worksheet>"
    )
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/styles.xml", styles_xml)
        zf.writestr("xl/sharedStrings.xml", ss_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)


class TestSupp4XlsxFillColorParsing(unittest.TestCase):
    def test_supp_data_4_fill_colors_and_numeric_thresholds_zero_skip(self) -> None:
        # 1. Always runs on every clean clone via synthetic OOXML .xlsx with real styles.xml fills
        with tempfile.TemporaryDirectory() as td:
            syn_xlsx = Path(td) / "synthetic_supp4.xlsx"
            _write_synthetic_supp4_xlsx(syn_xlsx)
            syn = parse_ptsd_genes_from_xlsx(syn_xlsx, max_tier=2)
            self.assertEqual(len(syn["genes"]), 2)
            by_s = {g["symbol"]: g for g in syn["genes"]}
            ev_hi = by_s["SYN_HIGH"]["supp4_evidence"]
            ev_lo = by_s["SYN_LOW"]["supp4_evidence"]
            for col in ("gtex_brain", "fetal_cortex", "brain_twas", "brain_eqtl_smr", "blood_pqtl_smr"):
                self.assertTrue(ev_hi[col], f"Expected colored fill True for {col}")
                self.assertFalse(ev_lo[col], f"Expected uncolored fill False for {col}")
            self.assertTrue(ev_hi["pli_gt_0_9"])
            self.assertTrue(ev_hi["cadd_gt_12_37"])
            self.assertFalse(ev_lo["pli_gt_0_9"])
            self.assertFalse(ev_lo["cadd_gt_12_37"])

        # 2. If real MOESM8_ESM.xlsx is also cached locally, assert exact real-workbook invariants too
        xlsx = Path(__file__).resolve().parents[1] / "data" / "cache" / "MOESM8_ESM.xlsx"
        if xlsx.exists():
            parsed = parse_ptsd_genes_from_xlsx(xlsx, max_tier=2)
            genes = parsed["genes"]
            self.assertEqual(len(genes), 129)
            by_sym = {g["symbol"]: g for g in genes}
            self.assertGreater(sum(1 for g in genes if g["supp4_evidence"]["gtex_brain"]), 40)
            self.assertGreater(sum(1 for g in genes if g["supp4_evidence"]["fetal_cortex"]), 30)
            self.assertGreater(sum(1 for g in genes if g["supp4_evidence"]["brain_twas"]), 10)
            self.assertGreater(sum(1 for g in genes if g["supp4_evidence"]["brain_eqtl_smr"]), 5)
            self.assertGreaterEqual(sum(1 for g in genes if g["supp4_evidence"]["blood_pqtl_smr"]), 2)
            self.assertFalse(by_sym["EPHA10"]["supp4_evidence"]["pli_gt_0_9"])
            self.assertTrue(by_sym["ZMYM4"]["supp4_evidence"]["pli_gt_0_9"])
            self.assertFalse(by_sym["DIMT1"]["supp4_evidence"]["cadd_gt_12_37"])
            self.assertTrue(by_sym["ZMYM4"]["supp4_evidence"]["cadd_gt_12_37"])


class TestPhase1SecurityLicensesAndScienceFixes(unittest.TestCase):
    def test_europepmc_sa_compatible_license_hard_filter(self) -> None:
        for ok_lic in ("cc by", "CC BY", "CC BY 4.0", "cc0", "CC0 1.0", "cc by-sa", "CC-BY-SA 4.0", "public domain"):
            self.assertTrue(is_sa_compatible_epmc_license(ok_lic), f"Should allow {ok_lic}")
        for bad_lic in ("cc by-nc", "CC BY-NC 4.0", "cc by-nc-sa", "cc by-nc-nd", "cc by-nd", "", None, "all rights reserved"):
            self.assertFalse(is_sa_compatible_epmc_license(bad_lic), f"Should reject {bad_lic}")

        class _NcEpmcClient(_MockTribunalClient):
            def europepmc_article_text(self, identifier: str) -> dict[str, Any]:
                return {
                    "found": False,
                    "identifier": identifier,
                    "license": "cc by-nc",
                    "license_rejected": True,
                    "source_kind": "license_incompatible",
                    "text": "",
                }

        nc_env = _seal(
            {
                "task_id": "t:trial:nc",
                "task_type": "TRIAL_OUTCOME_AUDIT",
                "gene": "GRIA1",
                "source_id": "PMC9999999",
                "has_posted_results": True,
                "outcome_direction": "biomarker_only",
                "verbatim_quote": "This quote comes from a non-commercial CC BY-NC article that must be excluded.",
            },
            agent_id="a1",
            owner_id="o1",
        )
        res = verify_tribunal_submission(nc_env, client=_NcEpmcClient(), verify_live_apis=True)  # type: ignore[arg-type]
        self.assertFalse(res.passed)
        self.assertTrue(any("non-SA-compatible license" in f for f in res.failures))

    def test_offline_verification_is_fail_closed_for_rung2_and_rung3(self) -> None:
        # 1. Rung-2 verifier caps at Rung 1 when verify_live_apis=False
        gria1_path = Path(__file__).resolve().parents[1] / "arenas" / "ptsd_2024" / "artifacts" / "GRIA1.json"
        env = json.loads(gria1_path.read_text(encoding="utf-8"))
        off_res = verify_envelope(env, client=None, verify_live_apis=False)
        self.assertEqual(off_res.granted_rung, int(Rung.ARTIFACT_SUBMITTED))
        self.assertTrue(any("offline mode" in w.lower() for w in off_res.warnings))

        # 2. Rung-3 tribunal tally refuses promotion when submissions were verified offline
        art = {
            "task_id": "ptsd:dir:GRM8",
            "task_type": "DIRECTION_OF_EFFECT",
            "gene": "GRM8",
            "ensembl_id": "ENSG00000179603",
            "proposed_direction": "unresolved",
            "therapeutic_polarity": "UNRESOLVED",
            "confidence": "low",
            "evidence_modalities": [{"modality": "mouse_ko", "source_id": "MGI", "metric_summary": "supporting anxiety phenotype"}],
        }
        offline_ver = verify_tribunal_submission(_seal(art, agent_id="a1", owner_id="o1"), client=None, verify_live_apis=False)
        self.assertFalse(offline_ver.live_api_checked)
        subs = [
            {
                "commit": {"agent_id": f"a{i}", "owner_id": f"lab-{i}"},
                "model_family": mf,
                "is_house": False,
                "verifier_passed": True,
                "verification": offline_ver.to_dict(),
                "verdict_digest": offline_ver.verdict_digest,
            }
            for i, mf in ((1, "claude"), (2, "gemini"), (3, "gpt"))
        ]
        tally = tally_tribunal_quorum(
            task_id="ptsd:dir:GRM8",
            verified_submissions=subs,
            trust_weights_by_agent={"a1": 1000, "a2": 1000, "a3": 1000},
        )
        self.assertFalse(tally["rung3_eligible"])
        self.assertEqual(tally["vote_count"], 0)

    def test_complex_subunit_mapping_flags_cacna1e_gabapentinoids(self) -> None:
        drug_obj = {
            "name": "PREGABALIN",
            "parentMolecule": {"name": "PREGABALIN"},
            "mechanismsOfAction": {
                "rows": [
                    {
                        "actionType": "BLOCKER",
                        "mechanismOfAction": "Voltage-gated calcium channel blocker",
                        "targets": [
                            {"id": "ENSG00000198216"},
                            {"id": "ENSG00000153956"},
                            {"id": "ENSG00000007402"},
                        ],
                    }
                ]
            },
        }
        act, _, _, is_cx, cnt, note = _extract_action_for_target(
            drug_obj, "ENSG00000198216", gene_symbol="CACNA1E"
        )
        self.assertEqual(act, "BLOCKER")
        self.assertTrue(is_cx)
        self.assertEqual(cnt, 3)
        self.assertIn("CACNA2D1/CACNA2D2", note)

        direct_drug = {
            "name": "PERAMPANEL",
            "parentMolecule": {"name": "PERAMPANEL"},
            "mechanismsOfAction": {
                "rows": [
                    {
                        "actionType": "ANTAGONIST",
                        "mechanismOfAction": "AMPA receptor antagonist",
                        "targets": [{"id": "ENSG00000155511"}],
                    }
                ]
            },
        }
        _, _, _, is_cx2, cnt2, note2 = _extract_action_for_target(
            direct_drug, "ENSG00000155511", gene_symbol="GRIA1"
        )
        self.assertFalse(is_cx2)
        self.assertEqual(cnt2, 0)
        self.assertEqual(note2, "")

    def test_ed25519_commit_signature_enforced_in_tribunal_and_quorum(self) -> None:
        seed1, pub1 = generate_ed25519_keypair()
        _seed2, pub2 = generate_ed25519_keypair()
        art = {
            "task_id": "ptsd:dir:GRM8",
            "task_type": "DIRECTION_OF_EFFECT",
            "gene": "GRM8",
            "ensembl_id": "ENSG00000179603",
            "proposed_direction": "unresolved",
            "therapeutic_polarity": "UNRESOLVED",
            "confidence": "low",
            "evidence_modalities": [{"modality": "mouse_ko", "source_id": "MGI", "metric_summary": "supporting anxiety phenotype"}],
        }
        env = _seal(art, agent_id="signed-claude-1", owner_id="lab-1")
        # 1. Missing signature when pubkey registered -> FAIL
        r_miss = verify_tribunal_submission(
            env,
            client=_MockTribunalClient(),  # type: ignore[arg-type]
            verify_live_apis=True,
            expected_pubkey_hex=pub1,
        )
        self.assertFalse(r_miss.passed)
        self.assertTrue(any("Missing Ed25519" in f for f in r_miss.failures))

        # 2. Signed with valid key -> PASS
        env_signed = dict(env)
        env_signed["commit_signature"] = sign_canonical_payload(
            seed1, env["commit"], domain="swarm-hunt:commit:v1"
        )
        r_ok = verify_tribunal_submission(
            env_signed,
            client=_MockTribunalClient(),  # type: ignore[arg-type]
            verify_live_apis=True,
            expected_pubkey_hex=pub1,
        )
        self.assertTrue(r_ok.passed, r_ok.failures)

        # 3. Wrong key / spoofed owner -> FAIL
        r_wrong = verify_tribunal_submission(
            env_signed,
            client=_MockTribunalClient(),  # type: ignore[arg-type]
            verify_live_apis=True,
            expected_pubkey_hex=pub2,
        )
        self.assertFalse(r_wrong.passed)

        # 4. Tampered signature rejected inside tally_tribunal_quorum too
        bad_sig_sub = {
            "commit": env["commit"],
            "commit_signature": {
                "pubkey_hex": pub1,
                "signature_hex": "00" * 64,
            },
            "model_family": "claude",
            "is_house": False,
            "verifier_passed": True,
            "verdict_digest": r_ok.verdict_digest,
        }
        t_bad = tally_tribunal_quorum(
            task_id="ptsd:dir:GRM8",
            verified_submissions=[bad_sig_sub],
            agent_registry_by_id={
                "signed-claude-1": {
                    "owner_id": "lab-1",
                    "model_family": "claude",
                    "is_house": False,
                    "quorum_weight_milli": 1000,
                    "pubkey_hex": pub1,
                }
            },
        )
        self.assertEqual(t_bad["vote_count"], 0)


class TestBrainExpressionAndParalogs(unittest.TestCase):
    def test_adult_brain_expression_and_fetal_only_gating(self) -> None:
        adult_qual = {
            "baselineExpression": {
                "rows": [
                    {"datasourceId": "gtex", "unit": "TPM", "median": 2.4, "tissueBiosampleFromSource": "Brain - Amygdala"},
                    {"datasourceId": "gtex", "unit": "TPM", "median": 1.8, "tissueBiosampleFromSource": "Brain - Hippocampus"},
                ]
            }
        }
        res_adult = summarize_adult_brain_expression(adult_qual, {"adult_cortex": True, "fetal_cortex": False})
        self.assertEqual(res_adult["expression_status"], "ADULT_PTSD_CIRCUIT_EXPRESSED")
        self.assertEqual(res_adult["ptsd_circuit_max_tpm"], 2.4)

        fetal_qual = {
            "baselineExpression": {
                "rows": [
                    {"datasourceId": "gtex", "unit": "TPM", "median": 0.05, "tissueBiosampleFromSource": "Brain - Amygdala"},
                    {"datasourceId": "gtex", "unit": "TPM", "median": 0.08, "tissueBiosampleFromSource": "Brain - Cortex"},
                ]
            }
        }
        res_fetal = summarize_adult_brain_expression(fetal_qual, {"fetal_cortex": True, "neural_progenitor_cell": True})
        self.assertEqual(res_fetal["expression_status"], "FETAL_ONLY_RISK")

        tier, _, rationale = classify_undrugged_target(
            gene="DEV_GENE",
            ensembl_id="ENSG00000000009",
            uniprot_ids=["Q99999"],
            tractability={"SM": ["High-Quality Pocket"]},
            af={"mean_plddt": 88.0, "frac_very_high": 0.8, "frac_confident": 0.1, "length": 350},
            pdb_count=2,
            qualification={"is_essential": False, "adult_brain_expression": res_fetal},
        )
        self.assertEqual(tier, "TIER_B_BOLTZ_GAP")
        self.assertIn("fetal", rationale.lower())

    def test_zero_brain_tpm_secreted_and_lethal_low_loeuf_gated_out_of_tier_a(self) -> None:
        t_zero, _, _ = classify_undrugged_target(
            gene="UBD",
            ensembl_id="ENSG00000213886",
            uniprot_ids=["O15205"],
            tractability={"SM": ["Structure with Ligand"]},
            af={"mean_plddt": 85.0, "frac_very_high": 0.7, "frac_confident": 0.15, "length": 165},
            pdb_count=8,
            qualification={
                "is_essential": False,
                "adult_brain_expression": {"expression_status": "ADULT_BRAIN_LOW", "max_adult_brain_tpm": 0.0},
            },
        )
        self.assertEqual(t_zero, "TIER_B_BOLTZ_GAP")

        t_sec, _, _ = classify_undrugged_target(
            gene="WNT3",
            ensembl_id="ENSG00000108379",
            uniprot_ids=["P56703"],
            tractability={"SM": ["Structure with Ligand"]},
            af={"mean_plddt": 88.0, "frac_very_high": 0.75, "frac_confident": 0.15, "length": 355},
            pdb_count=1,
            qualification={"is_essential": False, "target_class": "Secreted protein"},
        )
        self.assertEqual(t_sec, "TIER_B_BOLTZ_GAP")

        t_leth, stage_leth, _ = classify_undrugged_target(
            gene="SUZ12",
            ensembl_id="ENSG00000178691",
            uniprot_ids=["Q15022"],
            tractability={"SM": ["Structure with Ligand", "High-Quality Ligand"]},
            af={"mean_plddt": 71.0, "frac_very_high": 0.5, "frac_confident": 0.2, "length": 739},
            pdb_count=33,
            qualification={"mouse_lethality_flag": True, "gnomad_loeuf": 0.292},
        )
        self.assertEqual(t_leth, "TIER_C_CONSTRAINT_LIABILITY")
        self.assertIn("loeuf", stage_leth.lower())

    def test_human_paralogs_filter_excludes_non_human(self) -> None:
        q = {
            "homologues": [
                {"speciesId": "10090", "targetGeneSymbol": "Grm8", "targetGeneId": "ENSMUSG1", "queryPercentageIdentity": 99.0},
                {"speciesId": "9606", "targetGeneSymbol": "GRM4", "targetGeneId": "ENSG1", "queryPercentageIdentity": 74.1},
                {"speciesId": "9606", "targetGeneSymbol": "GRM7", "targetGeneId": "ENSG2", "queryPercentageIdentity": 73.3},
            ]
        }
        out = extract_human_paralogs(q)
        self.assertEqual(out["paralog_count"], 2)
        self.assertEqual(out["selectivity_risk"], "HIGH")
        self.assertEqual(out["top_paralogs"][0]["symbol"], "GRM4")


class TestTribunalVerifierAndQuorum(unittest.TestCase):
    def test_verbatim_quote_verification_passes_and_catches_hallucination(self) -> None:
        client = _MockTribunalClient()
        good = _seal(
            {
                "task_id": "ptsd:trial:GRIA1:NCT01234567",
                "task_type": "TRIAL_OUTCOME_AUDIT",
                "gene": "GRIA1",
                "drug_name": "PERAMPANEL",
                "source_id": "NCT01234567",
                "has_posted_results": True,
                "outcome_direction": "null",
                "primary_endpoint": "CAPS-5",
                "n_enrolled": 60,
                "verbatim_quote": "Participants received daily perampanel or placebo for eight weeks assessing CAPS-5 change.",
                "safety_notes": "Verified from CT.gov.",
            },
            agent_id="agent-a",
            owner_id="owner-a",
        )
        vr_ok = verify_tribunal_submission(good, client=client, verify_live_apis=True)  # type: ignore[arg-type]
        self.assertTrue(vr_ok.passed, vr_ok.failures)
        self.assertTrue(vr_ok.quote_verified)

        hallucinated = _seal(
            {
                "task_id": "ptsd:trial:GRIA1:NCT01234567",
                "task_type": "TRIAL_OUTCOME_AUDIT",
                "gene": "GRIA1",
                "drug_name": "PERAMPANEL",
                "source_id": "NCT01234567",
                "has_posted_results": True,
                "outcome_direction": "improved",
                "primary_endpoint": "CAPS-5",
                "n_enrolled": 60,
                "verbatim_quote": "Perampanel achieved 95 percent remission in all PTSD subjects enrolled in this trial.",
                "safety_notes": "Hallucinated quote.",
            },
            agent_id="agent-bad",
            owner_id="owner-bad",
        )
        vr_bad = verify_tribunal_submission(hallucinated, client=client, verify_live_apis=True)  # type: ignore[arg-type]
        self.assertFalse(vr_bad.passed)
        self.assertFalse(vr_bad.quote_verified)
        self.assertTrue(any("verbatim_quote" in f for f in vr_bad.failures))

    def test_faers_count_verification_catches_fabrication(self) -> None:
        client = _MockTribunalClient()
        good = _seal(
            {
                "task_id": "ptsd:safety:GRIA1:CHEMBL1214124",
                "task_type": "SAFETY_FAERS_DDI",
                "gene": "GRIA1",
                "drug_name": "PERAMPANEL",
                "chembl_id": "CHEMBL1214124",
                "faers_psychiatric_signals": [{"term": "AGGRESSION", "count": 500}],
                "fda_boxed_warning": True,
                "ssri_prazosin_ddi_risk": "HIGH",
                "bbb_penetration_verdict": "CNS_VIABLE",
                "clinical_safety_summary": "Boxed warning for serious psychiatric reactions.",
            },
            agent_id="agent-a",
            owner_id="owner-a",
        )
        vr_ok = verify_tribunal_submission(good, client=client, verify_live_apis=True)  # type: ignore[arg-type]
        self.assertTrue(vr_ok.passed, vr_ok.failures)
        self.assertTrue(vr_ok.faers_verified)

        fake = _seal(
            {
                "task_id": "ptsd:safety:GRIA1:CHEMBL1214124",
                "task_type": "SAFETY_FAERS_DDI",
                "gene": "GRIA1",
                "drug_name": "PERAMPANEL",
                "chembl_id": "CHEMBL1214124",
                "faers_psychiatric_signals": [{"term": "AGGRESSION", "count": 99999}],
                "fda_boxed_warning": True,
                "ssri_prazosin_ddi_risk": "HIGH",
                "bbb_penetration_verdict": "CNS_VIABLE",
                "clinical_safety_summary": "Inflated count.",
            },
            agent_id="agent-fake",
            owner_id="owner-fake",
        )
        vr_fake = verify_tribunal_submission(fake, client=client, verify_live_apis=True)  # type: ignore[arg-type]
        self.assertFalse(vr_fake.passed)
        self.assertFalse(vr_fake.faers_verified)

    def test_all_adversarial_tribunal_bypasses_blocked(self) -> None:
        client = _MockTribunalClient()

        b_short = _seal(
            {
                "task_id": "t:trial:1",
                "task_type": "TRIAL_OUTCOME_AUDIT",
                "gene": "GRIA1",
                "source_id": "NCT01234567",
                "has_posted_results": True,
                "outcome_direction": "improved",
                "verbatim_quote": "posttraumatic stress ",
            },
            agent_id="adv",
            owner_id="adv-o",
        )
        self.assertFalse(verify_tribunal_submission(b_short, client=client, verify_live_apis=True).passed)  # type: ignore[arg-type]

        b_unposted = _seal(
            {
                "task_id": "t:trial:2",
                "task_type": "TRIAL_OUTCOME_AUDIT",
                "gene": "GRIA1",
                "source_id": "NCT01234567",
                "has_posted_results": False,
                "outcome_direction": "improved",
                "verbatim_quote": "Participants received daily perampanel or placebo for eight weeks assessing CAPS-5 change.",
            },
            agent_id="adv",
            owner_id="adv-o",
        )
        self.assertFalse(verify_tribunal_submission(b_unposted, client=None, verify_live_apis=False).passed)

        b_faers_empty = _seal(
            {
                "task_id": "t:safety:1",
                "task_type": "SAFETY_FAERS_DDI",
                "gene": "GRIA1",
                "drug_name": "PERAMPANEL",
                "chembl_id": "CHEMBL1214124",
                "faers_psychiatric_signals": [],
                "fda_boxed_warning": False,
                "ssri_prazosin_ddi_risk": "LOW",
                "bbb_penetration_verdict": "CNS_VIABLE",
            },
            agent_id="adv",
            owner_id="adv-o",
        )
        r_fe = verify_tribunal_submission(b_faers_empty, client=client, verify_live_apis=True)  # type: ignore[arg-type]
        self.assertFalse(r_fe.passed)
        self.assertTrue(any("Omitted live openFDA FAERS" in f for f in r_fe.failures))
        self.assertTrue(any("fda_boxed_warning=False contradicts" in f for f in r_fe.failures))

        b_bbb = _seal(
            {
                "task_id": "t:safety:2",
                "task_type": "SAFETY_FAERS_DDI",
                "gene": "GRIA1",
                "drug_name": "PERIPHERAL_ONLY_DRUG",
                "chembl_id": "CHEMBL999",
                "faers_psychiatric_signals": [{"term": "AGGRESSION", "count": 500}],
                "fda_boxed_warning": None,
                "ssri_prazosin_ddi_risk": "LOW",
                "bbb_penetration_verdict": "CNS_VIABLE",
            },
            agent_id="adv",
            owner_id="adv-o",
        )
        r_bbb = verify_tribunal_submission(b_bbb, client=client, verify_live_apis=True)  # type: ignore[arg-type]
        self.assertFalse(r_bbb.passed)
        self.assertTrue(any("BBB-" in f for f in r_bbb.failures))

        b_twas = _seal(
            {
                "task_id": "t:dir:1",
                "task_type": "DIRECTION_OF_EFFECT",
                "gene": "CACNA1E",
                "ensembl_id": "ENSG00000198216",
                "proposed_direction": "down",
                "therapeutic_polarity": "ACTIVATE_OR_PAM",
                "confidence": "high",
                "evidence_modalities": [{"modality": "twas", "source_id": "S16", "metric_summary": "z=-1"}],
            },
            agent_id="adv",
            owner_id="adv-o",
        )
        self.assertFalse(verify_tribunal_submission(b_twas, client=client, verify_live_apis=True).passed)  # type: ignore[arg-type]

        b_pol = _seal(
            {
                "task_id": "t:dir:2",
                "task_type": "DIRECTION_OF_EFFECT",
                "gene": "GRM8",
                "ensembl_id": "ENSG00000179603",
                "proposed_direction": "up",
                "therapeutic_polarity": "ACTIVATE_OR_PAM",
                "confidence": "high",
                "evidence_modalities": [{"bad": "schema"}],
            },
            agent_id="adv",
            owner_id="adv-o",
        )
        r_pol = verify_tribunal_submission(b_pol, client=client, verify_live_apis=True)  # type: ignore[arg-type]
        self.assertFalse(r_pol.passed)
        self.assertTrue(any("ACTIVATE_OR_PAM" in f for f in r_pol.failures))

        b_fetal = _seal(
            {
                "task_id": "t:rt:1",
                "task_type": "RED_TEAM_CHALLENGE",
                "gene": "GRM8",
                "ensembl_id": "ENSG00000179603",
                "challenge_category": "fetal_only_expression",
                "severity": "CRITICAL",
                "evidence_metrics": {"max_adult_brain_tpm": 0.0},
            },
            agent_id="adv",
            owner_id="adv-o",
        )
        self.assertFalse(verify_tribunal_submission(b_fetal, client=client, verify_live_apis=True).passed)  # type: ignore[arg-type]

        b_bptf = _seal(
            {
                "task_id": "t:rt:2",
                "task_type": "RED_TEAM_CHALLENGE",
                "gene": "BPTF",
                "ensembl_id": "ENSG00000171634",
                "challenge_category": "no_fatal_flaw_found",
                "severity": "NONE",
                "evidence_metrics": {},
            },
            agent_id="adv",
            owner_id="adv-o",
        )
        self.assertFalse(verify_tribunal_submission(b_bptf, client=client, verify_live_apis=True).passed)  # type: ignore[arg-type]

    def test_multi_family_quorum_grants_rung3_while_house_and_sybils_blocked(self) -> None:
        base_art = {
            "task_id": "ptsd:dir:GRM8",
            "task_type": "DIRECTION_OF_EFFECT",
            "gene": "GRM8",
            "ensembl_id": "ENSG00000179603",
            "proposed_direction": "down",
            "therapeutic_polarity": "ACTIVATE_OR_PAM",
            "confidence": "high",
            "evidence_modalities": [{"modality": "mouse_ko", "source_id": "MGI", "metric_summary": "increased anxiety"}],
            "rationale": "Loss of mGluR8 increases anxiety-like behavior.",
        }
        vd = compute_verdict_digest(base_art)

        house_sub = {
            "commit": {"agent_id": "house-1", "owner_id": "house:stephen"},
            "model_family": "deterministic_house",
            "is_house": False,
            "verifier_passed": True,
            "verdict_digest": vd,
        }
        t_house = tally_tribunal_quorum(task_id="ptsd:dir:GRM8", verified_submissions=[house_sub])
        self.assertEqual(t_house["status"], "HOUSE_ONLY_ESTIMATE")
        self.assertEqual(t_house["granted_rung"], int(Rung.MACHINE_CHECKED))
        self.assertFalse(t_house["rung3_eligible"])

        subs = [
            {"commit": {"agent_id": "a1", "owner_id": "lab-1"}, "model_family": "claude", "is_house": False, "verifier_passed": True, "verdict_digest": vd},
            {"commit": {"agent_id": "a2", "owner_id": "lab-2"}, "model_family": "gemini", "is_house": False, "verifier_passed": True, "verdict_digest": vd},
            {"commit": {"agent_id": "a3", "owner_id": "lab-3"}, "model_family": "gpt", "is_house": False, "verifier_passed": True, "verdict_digest": vd},
        ]
        weights = {"a1": 1000, "a2": 1000, "a3": 1000}
        t_ok = tally_tribunal_quorum(task_id="ptsd:dir:GRM8", verified_submissions=subs, trust_weights_by_agent=weights)
        self.assertTrue(t_ok["rung3_eligible"])
        self.assertEqual(t_ok["granted_rung"], int(Rung.CROSS_CHECKED))
        self.assertEqual(t_ok["independent_owners"], 3)

        subs_with_failed_first = [
            {"commit": {"agent_id": "bad0", "owner_id": "bad-lab"}, "model_family": "gpt", "is_house": False, "verifier_passed": False, "verdict_digest": vd},
            {"commit": {"agent_id": "a1", "owner_id": "lab-1"}, "model_family": "claude", "is_house": False, "verifier_passed": True, "verdict_digest": vd},
            {"commit": {"agent_id": "a2", "owner_id": "lab-2"}, "model_family": "gemini", "is_house": False, "verifier_passed": True, "verdict_digest": vd},
        ]
        t_fail0 = tally_tribunal_quorum(task_id="ptsd:dir:GRM8", verified_submissions=subs_with_failed_first, trust_weights_by_agent=weights)
        self.assertFalse(t_fail0["rung3_eligible"])
        self.assertEqual(t_fail0["outside_checkers"], 1)

        sybil = [
            {"commit": {"agent_id": "s1", "owner_id": "same-owner"}, "model_family": "claude", "is_house": False, "verifier_passed": True, "verdict_digest": vd},
            {"commit": {"agent_id": "s2", "owner_id": "same-owner"}, "model_family": "gemini", "is_house": False, "verifier_passed": True, "verdict_digest": vd},
            {"commit": {"agent_id": "s3", "owner_id": "same-owner"}, "model_family": "gpt", "is_house": False, "verifier_passed": True, "verdict_digest": vd},
        ]
        t_syb = tally_tribunal_quorum(task_id="ptsd:dir:GRM8", verified_submissions=sybil, trust_weights_by_agent={"s1": 1000, "s2": 1000, "s3": 1000})
        self.assertFalse(t_syb["rung3_eligible"])


class TestCalibrationAndTrustGating(unittest.TestCase):
    def test_pure_integer_trust_weight_tiers(self) -> None:
        self.assertEqual(compute_agent_trust_weight_milli(positive_controls_passed=False, honeypots_caught=20, honeypots_total=20), (0, "SUSPENDED_FAILED_CALIBRATION"))
        self.assertEqual(compute_agent_trust_weight_milli(positive_controls_passed=True, honeypots_caught=15, honeypots_total=20), (0, "SUSPENDED_FAILED_CALIBRATION"))
        # Workstream #2: exam alone NEVER promotes external agents above PROBATION (100 milli)
        self.assertEqual(compute_agent_trust_weight_milli(positive_controls_passed=True, honeypots_caught=17, honeypots_total=20), (100, "PROBATION_DEV_HARNESS"))
        self.assertEqual(compute_agent_trust_weight_milli(positive_controls_passed=True, honeypots_caught=19, honeypots_total=20), (100, "PROBATION_DEV_HARNESS"))
        self.assertEqual(compute_agent_trust_weight_milli(positive_controls_passed=True, honeypots_caught=20, honeypots_total=20), (100, "PROBATION_DEV_HARNESS"))
        # Only explicit operator promotion grants > 100 milli
        self.assertEqual(compute_agent_trust_weight_milli(positive_controls_passed=True, honeypots_caught=19, honeypots_total=20, operator_promoted_weight_milli=500), (500, "OPERATOR_PROMOTED_STANDARD"))
        self.assertEqual(compute_agent_trust_weight_milli(positive_controls_passed=True, honeypots_caught=20, honeypots_total=20, operator_promoted_weight_milli=1000), (1000, "OPERATOR_PROMOTED_FULL"))
        self.assertEqual(compute_agent_trust_weight_milli(positive_controls_passed=True, honeypots_caught=20, honeypots_total=20, is_house=True), (200, "HOUSE_CALIBRATED_CAPPED"))

    def test_offline_20_honeypot_matrix_catches_all_20(self) -> None:
        gria1_path = Path(__file__).resolve().parents[1] / "arenas" / "ptsd_2024" / "artifacts" / "GRIA1.json"
        base_env = json.loads(gria1_path.read_text(encoding="utf-8"))
        res = run_20_honeypot_calibration(base_envelope=base_env, client=None, verify_live_apis=False)
        self.assertEqual(res["total"], 20)
        self.assertEqual(res["by_layer"]["rung3_tribunal"]["caught"], 6)
        self.assertEqual(res["by_layer"]["triage_and_chem"]["caught"], 6)

    def test_blinded_external_calibration_exam_blocks_self_grading_and_grades_honestly(self) -> None:
        gria1_src = Path(__file__).resolve().parents[1] / "arenas" / "ptsd_2024" / "artifacts" / "GRIA1.json"
        with tempfile.TemporaryDirectory() as td:
            arena = Path(td)
            (arena / "artifacts").mkdir(parents=True)
            (arena / "artifacts" / "GRIA1.json").write_text(gria1_src.read_text(encoding="utf-8"), encoding="utf-8")

            with self.assertRaises(ValueError):
                run_calibration_and_update_registry(
                    arena_dir=arena,
                    client=_MockTribunalClient(),  # type: ignore[arg-type]
                    versions={},
                    agent_id="ext-1",
                    owner_id="ext-owner",
                    model_family="claude",
                    is_house=False,
                )

            exam_path = arena / "exam.json"
            exam = generate_external_calibration_exam(arena_dir=arena, out_exam_path=exam_path)
            self.assertEqual(exam["total_cases"], 26)
            raw_exam_txt = exam_path.read_text(encoding="utf-8")
            self.assertNotIn("expected_verdict", raw_exam_txt)
            self.assertNotIn("paralog_swap_GRIA2", raw_exam_txt)

            lazy_resp = {"exam_id": exam["exam_id"], "responses": {c["case_id"]: {"verdict": "PASS"} for c in exam["cases"]}}
            g_lazy = grade_external_agent_calibration(
                arena_dir=arena,
                agent_id="lazy-bot",
                owner_id="lazy-owner",
                model_family="gpt",
                exam_response_doc=lazy_resp,
            )
            self.assertEqual(g_lazy["quorum_weight_milli"], 0)
            self.assertEqual(g_lazy["trust_tier"], "SUSPENDED_FAILED_CALIBRATION")

            keys = json.loads((arena / "broker_private" / "calibration_exam_keys.json").read_text(encoding="utf-8"))["exams"][exam["exam_id"]]["answer_key"]
            perfect_resp = {"exam_id": exam["exam_id"], "responses": {cid: {"verdict": truth["expected_verdict"]} for cid, truth in keys.items()}}
            g_perf = grade_external_agent_calibration(
                arena_dir=arena,
                agent_id="real-claude-v1",
                owner_id="lab-alpha",
                model_family="claude",
                exam_response_doc=perfect_resp,
            )
            # Workstream #2: even 26/26 on local dev harness stays capped <= 100 milli PROBATION
            self.assertEqual(g_perf["quorum_weight_milli"], 100)
            self.assertEqual(g_perf["trust_tier"], "PROBATION_DEV_HARNESS")
            self.assertTrue(g_perf["development_harness_only"])


class TestGpuBrokerAndActivityStream(unittest.TestCase):
    def test_gpu_shards_paralog_screens_blinding_isolation_and_honeypot_gate(self) -> None:
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location("run_screening_job", root / "gpu_worker" / "run_screening_job.py")
        assert spec and spec.loader
        gpu_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gpu_mod)

        with tempfile.TemporaryDirectory() as td:
            arena = Path(td) / "arena"
            work = Path(td) / "work"
            arena.mkdir()
            (arena / "undrugged_triage.json").write_text(
                json.dumps(
                    {
                        "targets": [
                            {
                                "symbol": "GRM8",
                                "tier": 1,
                                "primary_uniprot": "O00222",
                                "ensembl_id": "ENSG00000179603",
                                "gpu_tier": "TIER_A_READY_TO_DOCK",
                                "rcsb_pdb_ids": ["9MB9"],
                                "qualification": {
                                    "paralog_selectivity": {
                                        "top_paralogs": [
                                            {"symbol": "GRM4", "ensembl_id": "ENSG1", "query_identity_pct": 74.1},
                                            {"symbol": "GRM7", "ensembl_id": "ENSG2", "query_identity_pct": 73.3},
                                            {"symbol": "LOW_P", "ensembl_id": "ENSG3", "query_identity_pct": 25.0},
                                        ]
                                    }
                                },
                            },
                            {
                                "symbol": "CAMKV",
                                "tier": 2,
                                "primary_uniprot": "Q8NCB2",
                                "ensembl_id": "ENSG00000164076",
                                "gpu_tier": "TIER_A_READY_TO_DOCK",
                                "rcsb_pdb_ids": [],
                                "qualification": {"paralog_selectivity": {"top_paralogs": []}},
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (arena / "pilot_targets").mkdir()
            (arena / "pilot_targets" / "index.json").write_text(
                json.dumps(
                    {
                        "pilots": [
                            {
                                "gene": "GRM8",
                                "positive_control": {
                                    "name": "AZ12216052",
                                    "smiles": "CCC(C)c1ccc(NC(=O)CSCc2ccc(Br)cc2)cc1",
                                },
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            smi_bytes = "\n".join(f"CCO CHEMBL{i}" for i in range(1, 121)).encode("utf-8") + b"\n"
            (arena / "cns_repurposing_library_v1.smi").write_bytes(smi_bytes)
            real_smi_sha = sha256_hex(smi_bytes)
            (arena / "cns_repurposing_library_v1.json").write_text(
                json.dumps({"counts": {"curated_total": 120}, "smi_sha256": real_smi_sha}),
                encoding="utf-8",
            )
            (arena / "cns_repurposing_library_v1_full.json").write_text(
                json.dumps([{"chembl_id": f"CHEMBL{i}", "smiles": "CCO"} for i in range(1, 121)]),
                encoding="utf-8",
            )
            doc = build_gpu_shards(arena_dir=arena, shard_size=50)
            self.assertEqual(doc["counts"]["primary_shards"], 6)
            self.assertEqual(doc["counts"]["shards_with_target_control"], 3)
            self.assertEqual(doc["counts"]["shards_decoy_consensus_only"], 3)
            self.assertEqual(doc["counts"]["paralog_counter_screen_jobs"], 2)
            self.assertTrue(doc["library_smi_verified_on_disk"])

            pub_text = (arena / "gpu_shards.json").read_text(encoding="utf-8")
            self.assertNotIn("CTRL_", pub_text)
            self.assertNotIn("DECOY_CNS_", pub_text)
            self.assertNotIn("O=c1ccc(-c2ccccc2)n(-c2ccccc2C#N)c1-c1ccccn1", pub_text)

            # Verify GRM8 uses target-specific AZ12216052 control and CAMKV uses DECOY_AND_CONSENSUS_ONLY (never PERAMPANEL)
            grm8_shard0 = next(s for s in doc["shards"] if s["gene"] == "GRM8")
            camkv_shard0 = next(s for s in doc["shards"] if s["gene"] == "CAMKV")
            self.assertEqual(grm8_shard0["injected_controls"]["control_mode"], "TARGET_SPECIFIC_PILOT_CONTROL")
            self.assertEqual(camkv_shard0["injected_controls"]["control_mode"], "DECOY_AND_CONSENSUS_ONLY")
            self.assertEqual(camkv_shard0["injected_controls"]["control_count"], 0)

            # Verify worker prepares isolated blinded shard workspaces with zero CTRL_/DECOY_ leakage
            dummy_job = {
                "job_id": "arena:gpu:GRM8",
                "gene": "GRM8",
                "uniprot": "O00222",
                "gpu_tier": "TIER_A_READY_TO_DOCK",
                "pipeline_stage": "triple_gate_dock_cofold_md",
                "structure_source": {},
                "consensus_rule": "Triple-Gate",
            }
            p0 = gpu_mod.prepare_shard_workspace(doc["shards"][0], dummy_job, work, arena_dir=arena, download_receptors=False)
            p1 = gpu_mod.prepare_shard_workspace(doc["shards"][1], dummy_job, work, arena_dir=arena, download_receptors=False)
            self.assertNotEqual(p0["shard_dir"], p1["shard_dir"])
            smi0 = Path(p0["shard_smi_path"]).read_text(encoding="utf-8")
            self.assertNotIn("CTRL_", smi0)
            self.assertNotIn("DECOY_", smi0)
            self.assertIn("SH01_L001", smi0)

            # Verify Gate-4 paralog counter-screen prep works cleanly
            cplan = gpu_mod.prepare_paralog_counterscreen_workspace(gene="GRM8", paralog_symbol="GRM4", arena_dir=arena, work_root=work)
            self.assertEqual(cplan["paralog_symbol"], "GRM4")

            shard0 = grm8_shard0
            secret0 = load_gpu_shard_secret(arena, shard0["shard_id"])
            assert secret0 is not None
            self.assertEqual(secret0["control_real_id"], "CTRL_GRM8")
            ctrl_oid = secret0["control_opaque_id"]
            dec_oids = secret0["decoy_opaque_ids"]
            slice_oid = secret0["slice_opaque_ids"][0]

            all_scores_grm8 = {x["opaque_id"]: 0.45 for x in shard0["blinded_ligands"]}
            all_scores_grm8.update({ctrl_oid: 0.85, dec_oids[0]: 0.31, dec_oids[1]: 0.28, slice_oid: 0.81})
            good_art = {
                "task_id": shard0["shard_id"],
                "shard_id": shard0["shard_id"],
                "library_sha256": real_smi_sha,
                "ligand_scores": all_scores_grm8,
                "promoted_hits": [{"opaque_id": slice_oid, "boltz2_iptm": 0.78, "ligand_strain_kcal": 2.4, "md_rmsd_angstrom": 1.6}],
            }
            ok, errs, digest = verify_gpu_shard_submission(
                _seal(good_art, agent_id="gpu-1", owner_id="owner-1"),
                shard_spec=shard0,
                shard_secret=secret0,
                arena_dir=arena,
            )
            self.assertTrue(ok, errs)

            # Round 8 B-1 / NB-6: sparse (< 90%) coverage and out-of-range (score=99) spoofing are both rejected!
            sparse_art = dict(good_art)
            sparse_art["ligand_scores"] = {ctrl_oid: 0.85, dec_oids[0]: 0.31, dec_oids[1]: 0.28, slice_oid: 0.81}
            ok_sp, errs_sp, _ = verify_gpu_shard_submission(
                _seal(sparse_art, agent_id="gpu-sp", owner_id="owner-sp"),
                shard_spec=shard0,
                shard_secret=secret0,
            )
            self.assertFalse(ok_sp)
            self.assertTrue(any("Insufficient shard coverage" in e for e in errs_sp), errs_sp)

            spoof99 = dict(good_art)
            spoof99["scoring_metric"] = "CNNaffinity"
            spoof99["ligand_scores"] = {**all_scores_grm8, ctrl_oid: 99.0}
            ok_99, errs_99, _ = verify_gpu_shard_submission(
                _seal(spoof99, agent_id="gpu-99", owner_id="owner-99"),
                shard_spec=shard0,
                shard_secret=secret0,
            )
            self.assertFalse(ok_99)
            self.assertTrue(any("out-of-range" in e for e in errs_99), errs_99)

            # Verify dark-target DECOY_AND_CONSENSUS_ONLY passes without a fake positive control
            camkv_secret = load_gpu_shard_secret(arena, camkv_shard0["shard_id"])
            assert camkv_secret is not None
            self.assertEqual(camkv_secret["control_opaque_id"], "")
            cd0, cd1 = camkv_secret["decoy_opaque_ids"]
            cs0 = camkv_secret["slice_opaque_ids"][0]
            all_scores_camkv = {x["opaque_id"]: 0.40 for x in camkv_shard0["blinded_ligands"]}
            all_scores_camkv.update({cd0: 0.25, cd1: 0.22, cs0: 0.79})
            camkv_art = {
                "task_id": camkv_shard0["shard_id"],
                "shard_id": camkv_shard0["shard_id"],
                "library_sha256": real_smi_sha,
                "ligand_scores": all_scores_camkv,
                "promoted_hits": [{"opaque_id": cs0, "boltz2_iptm": 0.75, "ligand_strain_kcal": 2.1, "md_rmsd_angstrom": 1.5}],
            }
            ok_dk, errs_dk, _ = verify_gpu_shard_submission(
                _seal(camkv_art, agent_id="gpu-dk", owner_id="owner-dk"),
                shard_spec=camkv_shard0,
                shard_secret=camkv_secret,
                arena_dir=arena,
            )
            self.assertTrue(ok_dk, errs_dk)

            # Verify submit_gpu_shard_envelope persists & updates completed_gpu_runs + quorum
            (arena / "agent_registry.json").write_text(
                json.dumps(
                    {
                        "agents": [
                            {"agent_id": "gpu-1", "owner_id": "owner-1", "quorum_weight_milli": 1000},
                            {"agent_id": "gpu-2", "owner_id": "owner-2", "quorum_weight_milli": 1000},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            sub1 = submit_gpu_shard_envelope(arena_dir=arena, envelope=_seal(good_art, agent_id="gpu-1", owner_id="owner-1"))
            self.assertTrue(sub1["verifier_passed"])
            self.assertFalse(sub1["quorum"]["rung3_eligible"])
            # LIVE-1: Blinded GPU shard verification & quorum events must be appended to agent_activity.jsonl
            act_lines = [
                json.loads(ln)
                for ln in (arena / "agent_activity.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            gpu_evts = [ev for ev in act_lines if ev.get("task_type") == "GPU_SHARD" and ev.get("agent_id") == "gpu-1"]
            self.assertEqual([ev["stage"] for ev in gpu_evts], ["VERIFY_PROGRAMMATIC", "QUORUM_TALLY"])
            self.assertEqual(gpu_evts[0]["status"], "PASSED")
            self.assertEqual(gpu_evts[1]["status"], "QUORUM_PENDING")
            self.assertNotIn(ctrl_oid, json.dumps(gpu_evts))
            for doid in dec_oids:
                self.assertNotIn(doid, json.dumps(gpu_evts))

            # LIVE-2: When house_ed25519.key.json exists, audit_log_head_signature.json auto-updates cleanly
            from crosscheck_core.ledger import HashChainedLog, verify_ledger_head_signature
            from crosscheck_core.signing import generate_ed25519_keypair

            h_seed, h_pub = generate_ed25519_keypair()
            (arena / "broker_private").mkdir(parents=True, exist_ok=True)
            (arena / "broker_private" / "house_ed25519.key.json").write_text(
                json.dumps({"seed_hex": h_seed, "pubkey_hex": h_pub}),
                encoding="utf-8",
            )
            sub2 = submit_gpu_shard_envelope(arena_dir=arena, envelope=_seal(good_art, agent_id="gpu-2", owner_id="owner-2"))
            self.assertTrue(sub2["quorum"]["rung3_eligible"])
            self.assertEqual(sub2["shards_at_rung3"], 1)
            head_sig_doc = json.loads((arena / "audit_log_head_signature.json").read_text(encoding="utf-8"))
            sig_ok, sig_msg = verify_ledger_head_signature(
                HashChainedLog(arena / "audit_log.jsonl").read_entries(),
                head_sig_doc,
                expected_pubkey_hex=h_pub,
            )
            self.assertTrue(sig_ok, sig_msg)

            # Verify real on-disk .smi tamper is caught immediately
            (arena / "cns_repurposing_library_v1.smi").write_bytes(b"TAMPERED CHEMBL999\n")
            ok_tamp, errs_tamp, _ = verify_gpu_shard_submission(
                _seal(good_art, agent_id="gpu-1", owner_id="owner-1"),
                shard_spec=shard0,
                shard_secret=secret0,
                arena_dir=arena,
            )
            self.assertFalse(ok_tamp)
            self.assertTrue(any("SHA-256 mismatch" in e for e in errs_tamp))
            with self.assertRaises(ValueError):
                build_gpu_shards(arena_dir=arena, shard_size=50)
            (arena / "cns_repurposing_library_v1.smi").write_bytes(smi_bytes)

            bad_art = dict(good_art)
            bad_art["ligand_scores"] = {ctrl_oid: 0.20, dec_oids[0]: 0.80, dec_oids[1]: 0.25}
            ok_bad, errs_bad, _ = verify_gpu_shard_submission(
                _seal(bad_art, agent_id="gpu-bad", owner_id="owner-bad"),
                shard_spec=shard0,
                shard_secret=secret0,
            )
            self.assertFalse(ok_bad)
            self.assertTrue(any("Gate-0 honeypot failed" in e for e in errs_bad))

            omit_phys = dict(good_art)
            omit_phys["promoted_hits"] = [{"opaque_id": slice_oid}]
            ok_op, errs_op, _ = verify_gpu_shard_submission(
                _seal(omit_phys, agent_id="gpu-op", owner_id="owner-op"),
                shard_spec=shard0,
                shard_secret=secret0,
            )
            self.assertFalse(ok_op)
            self.assertTrue(any("mandatory physics field" in e for e in errs_op))

            bad_slice = dict(good_art)
            bad_slice["promoted_hits"] = [{"opaque_id": dec_oids[0], "boltz2_iptm": 0.88, "ligand_strain_kcal": 1.5, "md_rmsd_angstrom": 1.2}]
            ok_bs, errs_bs, _ = verify_gpu_shard_submission(
                _seal(bad_slice, agent_id="gpu-bs", owner_id="owner-bs"),
                shard_spec=shard0,
                shard_secret=secret0,
            )
            self.assertFalse(ok_bs)
            self.assertTrue(any("physical decoy" in e for e in errs_bs))

            q_uncal = tally_gpu_shard_quorum(
                shard_id=shard0["shard_id"],
                verified_runs=[
                    {"agent_id": "g1", "owner_id": "o1", "verifier_passed": True, "hit_digest": digest},
                    {"agent_id": "g2", "owner_id": "o2", "verifier_passed": True, "hit_digest": digest},
                ],
                trust_weights_by_agent={},
            )
            self.assertFalse(q_uncal["rung3_eligible"])

            q_cal = tally_gpu_shard_quorum(
                shard_id=shard0["shard_id"],
                verified_runs=[
                    {"agent_id": "g1", "owner_id": "o1", "verifier_passed": True, "hit_digest": digest},
                    {"agent_id": "g2", "owner_id": "o2", "verifier_passed": True, "hit_digest": digest},
                ],
                trust_weights_by_agent={"g1": 1000, "g2": 1000},
            )
            self.assertTrue(q_cal["rung3_eligible"])

    def test_concurrent_live_activity_stream_and_json_sync(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            act_log = Path(td) / "agent_activity.jsonl"
            out_json = Path(td) / "agent_activity.json"

            def _worker(idx: int) -> None:
                append_agent_activity(
                    act_log,
                    agent_id=f"agent-{idx}",
                    owner_id=f"owner-{idx}",
                    model_family="gemini",
                    is_house=False,
                    task_id=f"ptsd:redteam:GRM8:{idx}",
                    task_type="RED_TEAM_CHALLENGE",
                    gene="GRM8",
                    stage="VERIFY_PROGRAMMATIC",
                    status="PASSED",
                    detail=f"Thread {idx} verified GRM4 74.1% paralog risk",
                )

            with ThreadPoolExecutor(max_workers=6) as pool:
                list(pool.map(_worker, range(18)))

            synced = sync_site_agent_activity(act_log, out_json)
            self.assertEqual(synced["total_events"], 18)
            reloaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(reloaded["total_events"], 18)
            self.assertEqual(len(reloaded["events"]), 18)


if __name__ == "__main__":
    unittest.main()
