"""Cryptographic integrity and guardrail tests for SH-3 (ANAPC4) and SH-1 (Dual-Lid FEP PoC)."""

from __future__ import annotations

import json
import py_compile
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from crosscheck_core.canonical import canonical_json_bytes, sha256_hex
from crosscheck_core.signing import verify_canonical_payload


class SH1AndSH3ArtifactTests(unittest.TestCase):
    def test_anapc4_track_c_dossier_signature_and_guardrails(self) -> None:
        p = REPO / "arenas" / "ptsd_2024" / "anapc4_splicing_dossier_v1.json"
        env = json.loads(p.read_text(encoding="utf-8"))
        manifest = env["manifest"]
        sig = env["signature"]

        self.assertEqual(sha256_hex(canonical_json_bytes(manifest)), env["canonical_jcs_sha256"])
        self.assertEqual(sig["key_id"], "fac71a31e36d3696")
        self.assertTrue(
            verify_canonical_payload(
                sig["pubkey_hex"], manifest, sig["signature_hex"], domain=sig["domain"]
            )
        )
        # Verify mandatory guardrails & findings
        disc = manifest["research_use_only_disclaimer"]
        self.assertIn("988", disc)
        self.assertIn("ZERO CLINICAL", disc.upper())
        u1 = manifest["modality_a_small_molecule_u1_snrnp_glue_evaluation"]
        self.assertEqual(u1["verdict"], "NO_GO_MECHANISTICALLY_INCOMPATIBLE")
        nmd = manifest["alphagenome_and_gencode_v46_splicing_mechanism"]["exon_and_reading_frame_nmd_audit"]["delta_exon20_skipping"]
        self.assertTrue(nmd["nmd_predicted"])
        self.assertEqual(nmd["deleted_nt"], 58)
        leads = manifest["modality_b_tiled_aso_design_and_scoring"]["lead_candidates"]
        self.assertEqual(leads["top_c1_intron20_inclusion_enhancer"]["transcriptome_offtargets_refseq_rna"]["n_0mm_offtargets"], 0)
        self.assertEqual(leads["top_c3_exon20_skipping_nmd_tool"]["transcriptome_offtargets_refseq_rna"]["n_0mm_offtargets"], 0)

    def test_sh1_poc_panel_signature_and_kill_criterion(self) -> None:
        p = REPO / "arenas" / "ptsd_2024" / "sh1_dual_lid_poc_panel_v1.json"
        env = json.loads(p.read_text(encoding="utf-8"))
        manifest = env["manifest"]
        sig = env["signature"]

        self.assertEqual(sha256_hex(canonical_json_bytes(manifest)), env["canonical_jcs_sha256"])
        self.assertEqual(sig["key_id"], "fac71a31e36d3696")
        self.assertTrue(
            verify_canonical_payload(
                sig["pubkey_hex"], manifest, sig["signature_hex"], domain=sig["domain"]
            )
        )
        cids = {c["chembl_id"] for c in manifest["panel"]}
        self.assertEqual(len(cids), 12)
        for req in ("CHEMBL1782306", "CHEMBL5314532", "CHEMBL193240", "CHEMBL4541964"):
            self.assertIn(req, cids)
        kc = manifest["pre_registered_kill_criterion"]
        self.assertAlmostEqual(kc["min_spearman_rho_gain_over_best_static_cr3"], 0.20, places=4)
        self.assertAlmostEqual(kc["zatolmilast_min_ddg_4b_minus_4d_kcal"], 1.20, places=4)

    def test_sh1_gpu_worker_compiles(self) -> None:
        rem = REPO / "gpu_worker" / "sh1_dual_lid_fep_remote.py"
        run = REPO / "gpu_worker" / "sh1_dual_lid_fep_runner.py"
        py_compile.compile(str(rem), doraise=True)
        py_compile.compile(str(run), doraise=True)
        sys.path.insert(0, str(REPO / "gpu_worker"))
        import sh1_dual_lid_fep_remote as m
        compile(m.INNER_ENGINE_SOURCE, "sh1_inner_engine.py", "exec")


if __name__ == "__main__":
    unittest.main()
