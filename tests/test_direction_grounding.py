"""Comprehensive acceptance tests for Workstreams #1–#6 (2026-12-09 adversarial review fixes).

Covers:
- Workstream #1 (T1–T11): Signed direction_evidence.json, hard sign-comparison gate (HTTP 422
  with zero persistence on sandbox), strict leased-task (gene, ensembl_id) binding, mousePhenotypes/
  Europe PMC non-grounding, conflict handling, House baseline over all 129 genes, and REGRADE_DIRECTION.
- Workstream #2: Calibration exam hard-locked <= 100 milli PROBATION even against a <=12-line
  trap-matcher rule; back-to-back exams share zero identical case body hashes; external private bank.
- Workstream #3: Operator owner attestation (403 on unattested owner or mismatched model_family),
  unpromoted owners cannot reach Rung 3 even after passing exam, changing model_family on a 2nd agent
  under the same owner never adds a lineage.
- Workstream #4: Exact MedDRA PT splitting (BEPRIDIL cardiac vs empty psychiatric; FENTANYL
  RESPIRATORY DEPRESSION excluded while DEPRESSION included; multi-field union >= single field).
- Workstream #5: Option 2 licence decision (2026-12-09) in README/LICENSE/PROVENANCE.md and zero
  `isEssential` in sources.py, tribunal.py, undrugged_triage.json, and site/data/board.json.
- Workstream #6 + NB-S1 + NB3: Read-only GET /api/v1/schema & /api/v1/schema/{task_type} with zero
  side effects, first-try sandbox pass from GET schema alone, loopback tunnel IP rate-limit bypass,
  and mechanically_checked_fields / unverified_judgement_fields exposure.

Live HTTP tests run exclusively against isolated temporary `ptsd_2024_sandbox` directories — NEVER
touching production `arenas/ptsd_2024/`.
"""

from __future__ import annotations

import json
import secrets
import shutil
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from crosscheck_core.canonical import canonical_json_bytes, make_commit_reveal, sha256_hex
from crosscheck_core.ledger import HashChainedLog, verify_chain
from crosscheck_core.signing import generate_ed25519_keypair, sign_canonical_payload

from swarm_hunt.calibration import generate_external_calibration_exam, grade_external_agent_calibration
from swarm_hunt.genes import load_direction_evidence_map
from swarm_hunt.server import (
    COMMIT_SIGNATURE_DOMAIN,
    LEASE_SIGNATURE_DOMAIN,
    REGISTER_SIGNATURE_DOMAIN,
    attest_owner,
    build_lease_claim,
    build_registration_claim,
    create_live_server,
    mint_registration_token,
    promote_owner,
)
from swarm_hunt.sources import CARDIAC_FAERS_PTS, PSYCHIATRIC_FAERS_PTS, SourceClient
from swarm_hunt.tribunal import (
    build_house_direction_artifact,
    regrade_direction_submissions,
    tally_tribunal_quorum,
    verify_tribunal_submission,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROD_ARENA = REPO_ROOT / "arenas" / "ptsd_2024"


def _http_json(
    method: str,
    url: str,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any], dict[str, str]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Accept": "application/json"}
    if body is not None:
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw.strip() else {}), dict(resp.headers.items())
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        return exc.code, parsed, dict(exc.headers.items())


def _signed_reg_body(
    *,
    arena_id: str,
    aud: str,
    owner_id: str,
    agent_id: str,
    model_family: str,
    seed_hex: str,
    pub_hex: str,
) -> dict[str, Any]:
    iat = int(time.time())
    nonce = secrets.token_hex(16)
    claim = build_registration_claim(
        arena_id=arena_id,
        owner_id=owner_id,
        agent_id=agent_id,
        model_family=model_family,
        pubkey_hex=pub_hex,
        aud=aud,
        iat=iat,
        nonce=nonce,
    )
    sig = sign_canonical_payload(seed_hex, claim, domain=REGISTER_SIGNATURE_DOMAIN)
    return {
        "owner_id": owner_id,
        "agent_id": agent_id,
        "model_family": model_family,
        "pubkey_hex": pub_hex,
        "aud": aud,
        "iat": iat,
        "nonce": nonce,
        "registration_signature": sig,
    }


def _signed_lease_body(
    *,
    arena_id: str,
    agent_id: str,
    seed_hex: str,
    task_type: str = "",
    gene: str = "",
) -> dict[str, Any]:
    ts = int(time.time())
    nonce = secrets.token_hex(16)
    claim = build_lease_claim(
        arena_id=arena_id,
        agent_id=agent_id,
        ts=ts,
        nonce=nonce,
        task_type=task_type,
        gene=gene,
    )
    sig = sign_canonical_payload(seed_hex, claim, domain=LEASE_SIGNATURE_DOMAIN)
    return {
        "agent_id": agent_id,
        "task_type": task_type,
        "gene": gene,
        "ts": ts,
        "nonce": nonce,
        "lease_signature": sig,
    }


def _seal_signed_envelope(
    *,
    artifact: dict[str, Any],
    owner_id: str,
    agent_id: str,
    seed_hex: str,
    lease_version: int = 1,
) -> dict[str, Any]:
    c, r = make_commit_reveal(
        task_id=str(artifact["task_id"]),
        owner_id=owner_id,
        agent_id=agent_id,
        lease_version=lease_version,
        artifact=artifact,
        salt=secrets.token_hex(12),
    )
    commit_d = c.to_dict()
    sig = sign_canonical_payload(seed_hex, commit_d, domain=COMMIT_SIGNATURE_DOMAIN)
    return {"commit": commit_d, "commit_signature": sig, "reveal": r.to_dict()}


class _MockLiveMouseAndEpmcClient:
    """Mock client where mousePhenotypes & Europe PMC both return hits — must NEVER ground direction!"""

    def open_targets_resolve_gene(self, symbol: str) -> dict[str, Any]:
        mapping = {
            "CACNA1E": "ENSG00000198216",
            "ANAPC4": "ENSG00000053900",
            "CD40": "ENSG00000101017",
            "FOXP2": "ENSG00000128573",
            "CONFLICTGENE": "ENSG00000999999",
        }
        return {"ensembl_id": mapping.get(symbol.upper(), "ENSG00000198216"), "approved_symbol": symbol.upper()}

    def open_targets_qualification(self, ensembl_id: str) -> dict[str, Any]:
        return {
            "id": ensembl_id,
            "mousePhenotypes": [
                {
                    "modelPhenotypeLabel": "increased anxiety-related response",
                    "modelPhenotypeClasses": [{"label": "behavior/neurological phenotype"}],
                }
            ],
        }

    def europepmc_article_text(self, identifier: str) -> dict[str, Any]:
        return {
            "found": True,
            "license": "CC BY",
            "license_rejected": False,
            "title": "CACNA1E and ANAPC4 expression in PTSD",
            "text": "CACNA1E and ANAPC4 were discussed in a PTSD cohort.",
        }


class TestDirectionGroundingT1ToT11(unittest.TestCase):
    """Exact acceptance suite T1–T11 for Workstream #1 (signed direction grounding)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.arena_id = "ptsd_2024_sandbox"
        self.arena_dir = self.root / "arenas" / self.arena_id
        self.arena_dir.mkdir(parents=True, exist_ok=True)
        (self.root / "site" / "data").mkdir(parents=True, exist_ok=True)
        (self.root / "site" / "index.html").write_text("<html>sandbox</html>", encoding="utf-8")

        # Copy real pinned direction_evidence.json + append one synthetic conflicting-sign gene for T8
        ev_doc = json.loads((PROD_ARENA / "direction_evidence.json").read_text(encoding="utf-8"))
        ev_doc["rows"].extend(
            [
                {
                    "gene": "CONFLICTGENE",
                    "ensembl_id": "ENSG00000999999",
                    "source_id": "synthetic_source_pos",
                    "modality": "TWAS",
                    "tissue": "Brain_Cortex",
                    "effect_stat": "z",
                    "effect_value": 4.5,
                    "p_value": 1e-6,
                    "sign": 1,
                    "sign_convention": ev_doc["sign_convention"],
                    "source_file_sha256": ev_doc["source_file_sha256"],
                    "source_row_ref": "Synthetic conflict row 1",
                },
                {
                    "gene": "CONFLICTGENE",
                    "ensembl_id": "ENSG00000999999",
                    "source_id": "synthetic_source_neg",
                    "modality": "SMR_eQTL",
                    "tissue": "Brain_Hippocampus",
                    "effect_stat": "beta",
                    "effect_value": -3.2,
                    "p_value": 1e-6,
                    "sign": -1,
                    "sign_convention": ev_doc["sign_convention"],
                    "source_file_sha256": ev_doc["source_file_sha256"],
                    "source_row_ref": "Synthetic conflict row 2",
                },
            ]
        )
        (self.arena_dir / "direction_evidence.json").write_text(json.dumps(ev_doc, indent=2), encoding="utf-8")
        (self.arena_dir / "agent_registry.json").write_text(json.dumps({"schema_version": "1.0", "agents": []}), encoding="utf-8")
        (self.arena_dir / "tribunal_queue.json").write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "arena_id": self.arena_id,
                    "tasks": [
                        {
                            "task_id": f"{self.arena_id}:tribunal:direction:ANAPC4",
                            "task_type": "DIRECTION_OF_EFFECT",
                            "gene": "ANAPC4",
                            "tier": 1,
                            "ensembl_id": "ENSG00000053900",
                            "priority": "HIGH",
                        },
                        {
                            "task_id": f"{self.arena_id}:tribunal:direction:CACNA1E",
                            "task_type": "DIRECTION_OF_EFFECT",
                            "gene": "CACNA1E",
                            "tier": 1,
                            "ensembl_id": "ENSG00000198216",
                            "priority": "VERIFY",
                        },
                        {
                            "task_id": f"{self.arena_id}:tribunal:direction:CD40",
                            "task_type": "DIRECTION_OF_EFFECT",
                            "gene": "CD40",
                            "tier": 1,
                            "ensembl_id": "ENSG00000101017",
                            "priority": "VERIFY",
                        },
                        {
                            "task_id": f"{self.arena_id}:tribunal:direction:CONFLICTGENE",
                            "task_type": "DIRECTION_OF_EFFECT",
                            "gene": "CONFLICTGENE",
                            "tier": 1,
                            "ensembl_id": "ENSG00000999999",
                            "priority": "HIGH",
                        },
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        self.httpd, self.state = create_live_server(
            root=self.root,
            arena_id=self.arena_id,
            host="127.0.0.1",
            port=0,
            verify_live_apis=True,
            rate_limit_enabled=False,
        )
        # Inject offline deterministic mock client so tests never require live network
        self.state._client = _MockLiveMouseAndEpmcClient()  # type: ignore[assignment]
        self.port = self.httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

        self.seed, self.pub = generate_ed25519_keypair()
        code, _, _ = _http_json(
            "POST",
            f"{self.base}/api/v1/agents/register",
            _signed_reg_body(
                arena_id=self.arena_id,
                aud=f"arena:{self.arena_id}",
                owner_id="sandbox-tester",
                agent_id="sandbox-agent-1",
                model_family="xai",
                seed_hex=self.seed,
                pub_hex=self.pub,
            ),
        )
        self.assertEqual(code, 201)

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self._tmp.cleanup()

    def _lease(self, gene: str) -> dict[str, Any]:
        code, res, _ = _http_json(
            "POST",
            f"{self.base}/api/v1/tasks/next",
            _signed_lease_body(
                arena_id=self.arena_id,
                agent_id="sandbox-agent-1",
                seed_hex=self.seed,
                task_type="DIRECTION_OF_EFFECT",
                gene=gene,
            ),
        )
        self.assertEqual(code, 200, res)
        return res

    def _submit(self, artifact: dict[str, Any], lease_version: int) -> tuple[int, dict[str, Any]]:
        env = _seal_signed_envelope(
            artifact=artifact,
            owner_id="sandbox-tester",
            agent_id="sandbox-agent-1",
            seed_hex=self.seed,
            lease_version=lease_version,
        )
        code, res, _ = _http_json(
            "POST",
            f"{self.base}/api/v1/submissions/tribunal",
            {"envelope": env, "model_family": "xai"},
        )
        return code, res

    def test_T1_ungrounded_up_on_ANAPC4_rejected_422_zero_persistence(self) -> None:
        _, h_before, _ = _http_json("GET", f"{self.base}/api/v1/health")
        audit_before = len(HashChainedLog(self.arena_dir / "audit_log.jsonl").read_entries())

        lease_res = self._lease("ANAPC4")
        lv = lease_res["lease"]["lease_version"]
        art = {
            "task_id": lease_res["task"]["task_id"],
            "task_type": "DIRECTION_OF_EFFECT",
            "gene": "ANAPC4",
            "ensembl_id": "ENSG00000053900",
            "proposed_direction": "up",
            "therapeutic_polarity": "INHIBIT_OR_NAM",
            "confidence": "high",
            "evidence_modalities": [
                {"modality": "TWAS", "source_id": "invented_source_2026", "metric_summary": "invented z=+4.2"}
            ],
            "rationale": "Research synthesis only.",
        }
        code, res = self._submit(art, lv)
        self.assertEqual(code, 422, res)
        self.assertFalse(res["accepted"])
        self.assertIs(res["verification"]["direction_grounded"], False)

        _, h_after, _ = _http_json("GET", f"{self.base}/api/v1/health")
        self.assertEqual(h_after["verified_submissions"], h_before["verified_submissions"])
        audit_after = len(HashChainedLog(self.arena_dir / "audit_log.jsonl").read_entries())
        self.assertEqual(audit_after, audit_before)

    def test_T2_T3_T4_T6_T9_CACNA1E_signed_gate_and_gene_binding(self) -> None:
        lease_res = self._lease("CACNA1E")
        lv = lease_res["lease"]["lease_version"]
        tid = lease_res["task"]["task_id"]

        # T3: 'down' on CACNA1E citing st16 -> 422 "contradicts signed evidence"
        code3, res3 = self._submit(
            {
                "task_id": tid,
                "task_type": "DIRECTION_OF_EFFECT",
                "gene": "CACNA1E",
                "ensembl_id": "ENSG00000198216",
                "proposed_direction": "down",
                "therapeutic_polarity": "ACTIVATE_OR_PAM",
                "confidence": "high",
                "evidence_modalities": [
                    {"modality": "TWAS", "source_id": "nievergelt2024_st16_brain_twas", "metric_summary": "z=+5.03"}
                ],
                "rationale": "Research synthesis only.",
            },
            lv,
        )
        self.assertEqual(code3, 422, res3)
        self.assertTrue(any("contradicts signed evidence" in f.lower() for f in res3["verification"]["failures"]))
        # NB-3: 422 failure text & verification JSON must NEVER leak the expected sign/direction
        self.assertIsNone(res3["verification"]["evidence_sign"])
        fail_blob = " ".join(res3["verification"]["failures"]).lower()
        self.assertNotIn("expects", fail_blob)
        self.assertNotIn("sign=", fail_blob)

        # T4: 'up' on CACNA1E citing ONLY mousePhenotypes + Europe PMC PMID -> 422 "ungrounded"
        code4, res4 = self._submit(
            {
                "task_id": tid,
                "task_type": "DIRECTION_OF_EFFECT",
                "gene": "CACNA1E",
                "ensembl_id": "ENSG00000198216",
                "proposed_direction": "up",
                "therapeutic_polarity": "INHIBIT_OR_NAM",
                "confidence": "moderate",
                "evidence_modalities": [
                    {"modality": "mouse_ko", "source_id": "IMPC:MGI:106217", "metric_summary": "anxiety phenotype"},
                    {"modality": "literature_epmc", "source_id": "PMID:38637617", "metric_summary": "PTSD mention"},
                ],
                "rationale": "Research synthesis only.",
            },
            lv,
        )
        self.assertEqual(code4, 422, res4)
        self.assertTrue(any("ungrounded" in f.lower() for f in res4["verification"]["failures"]))

        # T6a: lowercase gene "cacna1e" -> 422 "does not match leased task"
        for bad_gene, bad_ensg in (
            ("cacna1e", "ENSG00000198216"),
            ("FOXP2", "ENSG00000198216"),
            ("CACNA1E", "ENSG00000128573"),
        ):
            code6, res6 = self._submit(
                {
                    "task_id": tid,
                    "task_type": "DIRECTION_OF_EFFECT",
                    "gene": bad_gene,
                    "ensembl_id": bad_ensg,
                    "proposed_direction": "up",
                    "therapeutic_polarity": "INHIBIT_OR_NAM",
                    "confidence": "high",
                    "evidence_modalities": [
                        {"modality": "TWAS", "source_id": "nievergelt2024_st16_brain_twas", "metric_summary": "z=+5.03"}
                    ],
                    "rationale": "Research synthesis only.",
                },
                lv,
            )
            self.assertEqual(code6, 422, (bad_gene, bad_ensg, res6))
            self.assertTrue(
                any("does not match leased task" in f.lower() for f in res6["verification"]["failures"]),
                (bad_gene, bad_ensg, res6),
            )

        # T9: metric_summary "TWAS z=+9.9" with unknown source_id -> 422 (free text ignored)
        code9, res9 = self._submit(
            {
                "task_id": tid,
                "task_type": "DIRECTION_OF_EFFECT",
                "gene": "CACNA1E",
                "ensembl_id": "ENSG00000198216",
                "proposed_direction": "up",
                "therapeutic_polarity": "INHIBIT_OR_NAM",
                "confidence": "high",
                "evidence_modalities": [
                    {"modality": "TWAS", "source_id": "unknown_source_xyz", "metric_summary": "TWAS z=+9.9"}
                ],
                "rationale": "Research synthesis only.",
            },
            lv,
        )
        self.assertEqual(code9, 422, res9)

        # T2: valid 'up' on CACNA1E citing nievergelt2024_st16_brain_twas -> 200, direction_grounded=True, evidence_sign=+1
        code2, res2 = self._submit(
            {
                "task_id": tid,
                "task_type": "DIRECTION_OF_EFFECT",
                "gene": "CACNA1E",
                "ensembl_id": "ENSG00000198216",
                "proposed_direction": "up",
                "therapeutic_polarity": "INHIBIT_OR_NAM",
                "confidence": "high",
                "evidence_modalities": [
                    {"modality": "TWAS", "source_id": "nievergelt2024_st16_brain_twas", "metric_summary": "Supp Table 16 z=+5.03"}
                ],
                "rationale": "Research synthesis only.",
            },
            lv,
        )
        self.assertEqual(code2, 200, res2)
        self.assertIs(res2["verification"]["direction_grounded"], True)
        self.assertEqual(res2["verification"]["evidence_sign"], 1)
        self.assertEqual(res2["verification"]["grounding_source_ids"], ["nievergelt2024_st16_brain_twas"])
        # Sprint #1 NB3: mechanically_checked_fields & unverified_judgement_fields exposed
        self.assertIn("proposed_direction", res2["verification"]["mechanically_checked_fields"])
        self.assertIn("rationale", res2["verification"]["unverified_judgement_fields"])

    def test_T5_cross_gene_source_id_rejected_422(self) -> None:
        # CD40 only has nievergelt2024_st20_blood_pqtl_smr (NOT nievergelt2024_st16_brain_twas, which belongs to CACNA1E)
        lease_res = self._lease("CD40")
        lv = lease_res["lease"]["lease_version"]
        code5, res5 = self._submit(
            {
                "task_id": lease_res["task"]["task_id"],
                "task_type": "DIRECTION_OF_EFFECT",
                "gene": "CD40",
                "ensembl_id": "ENSG00000101017",
                "proposed_direction": "down",
                "therapeutic_polarity": "ACTIVATE_OR_PAM",
                "confidence": "high",
                "evidence_modalities": [
                    {"modality": "TWAS", "source_id": "nievergelt2024_st16_brain_twas", "metric_summary": "wrong table for CD40"}
                ],
                "rationale": "Research synthesis only.",
            },
            lv,
        )
        self.assertEqual(code5, 422, res5)

    def test_T7_unresolved_accepted_on_any_gene(self) -> None:
        for sym, ensg in (("ANAPC4", "ENSG00000053900"), ("CD40", "ENSG00000101017")):
            lease_res = self._lease(sym)
            lv = lease_res["lease"]["lease_version"]
            code, res = self._submit(
                {
                    "task_id": lease_res["task"]["task_id"],
                    "task_type": "DIRECTION_OF_EFFECT",
                    "gene": sym,
                    "ensembl_id": ensg,
                    "proposed_direction": "unresolved",
                    "therapeutic_polarity": "UNRESOLVED",
                    "confidence": "low",
                    "evidence_modalities": [
                        {"modality": "gwas_only", "source_id": "Nievergelt2024:SuppData4", "metric_summary": "Abstaining"}
                    ],
                    "rationale": "Research synthesis only.",
                },
                lv,
            )
            self.assertEqual(code, 200, (sym, res))
            self.assertIs(res["verification"]["direction_grounded"], True)

    def test_T8_conflicting_signed_sources_rejects_up_accepts_unresolved(self) -> None:
        lease_res = self._lease("CONFLICTGENE")
        lv = lease_res["lease"]["lease_version"]
        tid = lease_res["task"]["task_id"]

        code_up, res_up = self._submit(
            {
                "task_id": tid,
                "task_type": "DIRECTION_OF_EFFECT",
                "gene": "CONFLICTGENE",
                "ensembl_id": "ENSG00000999999",
                "proposed_direction": "up",
                "therapeutic_polarity": "INHIBIT_OR_NAM",
                "confidence": "moderate",
                "evidence_modalities": [
                    {"modality": "TWAS", "source_id": "synthetic_source_pos", "metric_summary": "z=+4.5"}
                ],
                "rationale": "Research synthesis only.",
            },
            lv,
        )
        self.assertEqual(code_up, 422, res_up)
        self.assertTrue(any("conflicts" in f.lower() for f in res_up["verification"]["failures"]))

        code_unres, res_unres = self._submit(
            {
                "task_id": tid,
                "task_type": "DIRECTION_OF_EFFECT",
                "gene": "CONFLICTGENE",
                "ensembl_id": "ENSG00000999999",
                "proposed_direction": "unresolved",
                "therapeutic_polarity": "CONTEXT_DEPENDENT",
                "confidence": "low",
                "evidence_modalities": [
                    {"modality": "TWAS", "source_id": "synthetic_source_pos", "metric_summary": "z=+4.5"},
                    {"modality": "SMR_eQTL", "source_id": "synthetic_source_neg", "metric_summary": "beta=-3.2"},
                ],
                "rationale": "Conflicting signed sources; direction remains unresolved. Research synthesis only.",
            },
            lv,
        )
        self.assertEqual(code_unres, 200, res_unres)
        self.assertIs(res_unres["verification"]["direction_grounded"], True)

    def test_T10_house_baseline_over_all_129_genes_matches_direction_evidence_exactly(self) -> None:
        pinned = json.loads((PROD_ARENA / "genes_tier1.json").read_text(encoding="utf-8"))
        ev_map = load_direction_evidence_map(PROD_ARENA)
        self.assertEqual(len(pinned["genes"]), 129)

        emitted_directional: set[str] = set()
        for g in pinned["genes"]:
            sym = g["symbol"]
            task = {
                "task_id": f"ptsd_2024:tribunal:direction:{sym}",
                "task_type": "DIRECTION_OF_EFFECT",
                "gene": sym,
                "ensembl_id": g.get("ensembl_id") or "ENSG_UNMAPPED",
                "context": {"supp4_evidence": g.get("supp4_evidence") or {}, "adult_brain_expression": {}, "mouse_ptsd_hits": []},
            }
            art = build_house_direction_artifact(task, ev_map)
            self.assertNotIn("multi-family Rung-3", art["rationale"])
            if art["proposed_direction"] in ("up", "down"):
                emitted_directional.add(sym.upper())
            # Every emitted House artifact must pass the hard sign-comparison gate!
            c, r = make_commit_reveal(
                task_id=task["task_id"], owner_id="swarm-hunt-house", agent_id="house-v1", lease_version=1, artifact=art, salt="house-salt-12345678"
            )
            ver = verify_tribunal_submission(
                {"commit": c.to_dict(), "reveal": r.to_dict()},
                client=None,
                verify_live_apis=False,
                leased_task=task,
                direction_evidence_by_gene=ev_map,
            )
            self.assertTrue(ver.passed, (sym, ver.failures))
            self.assertIs(ver.direction_grounded, True)

        self.assertEqual(emitted_directional, set(ev_map.keys()))
        self.assertEqual(len(emitted_directional), 20)

    def test_T11_direction_evidence_json_sign_and_sha256_invariants(self) -> None:
        ev_path = PROD_ARENA / "direction_evidence.json"
        self.assertTrue(ev_path.exists())
        doc = json.loads(ev_path.read_text(encoding="utf-8"))
        rows = doc["rows"]
        self.assertEqual(doc["counts"]["genes_with_signed_evidence"], 20)
        self.assertGreaterEqual(len(rows), 20)
        for row in rows:
            eff = float(row["effect_value"])
            expected_sign = 1 if eff > 0 else -1
            self.assertEqual(int(row["sign"]), expected_sign, row)
            self.assertTrue(isinstance(row.get("source_file_sha256"), str) and len(row["source_file_sha256"]) == 64, row)
            self.assertTrue(isinstance(row.get("ensembl_id"), str) and row["ensembl_id"].startswith("ENSG"), row)

    def test_regrade_direction_appends_superseding_audit_event_preserving_chain(self) -> None:
        # Simulate a legacy ungrounded 'up' submission on ANAPC4 in sandbox
        art = {
            "task_id": f"{self.arena_id}:tribunal:direction:ANAPC4",
            "task_type": "DIRECTION_OF_EFFECT",
            "gene": "ANAPC4",
            "ensembl_id": "ENSG00000053900",
            "proposed_direction": "up",
            "therapeutic_polarity": "INHIBIT_OR_NAM",
            "confidence": "moderate",
            "evidence_modalities": [{"modality": "mouse_ko", "source_id": "IMPC:MGI:1", "metric_summary": "legacy"}],
            "rationale": "Legacy submission.",
        }
        c, r = make_commit_reveal(
            task_id=art["task_id"], owner_id="old-owner", agent_id="old-agent", lease_version=1, artifact=art, salt="legacy-salt-1234"
        )
        (self.arena_dir / "tribunal_submissions.json").write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "submissions": [
                        {
                            "task_id": art["task_id"],
                            "task_type": "DIRECTION_OF_EFFECT",
                            "gene": "ANAPC4",
                            "agent_id": "old-agent",
                            "owner_id": "old-owner",
                            "verifier_passed": True,
                            "verification": {"live_api_checked": True, "direction_grounded": True},
                            "commit": c.to_dict(),
                            "reveal": r.to_dict(),
                            "verdict_digest": "abcd",
                        }
                    ],
                    "tallies": {},
                }
            ),
            encoding="utf-8",
        )
        HashChainedLog(self.arena_dir / "audit_log.jsonl").append(
            event_type="SEED", arena_id=self.arena_id, task_id="seed", payload={"x": 1}, summary={"x": 1}
        )
        res = regrade_direction_submissions(self.arena_dir)
        self.assertEqual(res["regraded_legacy_ungrounded"], 1)
        entries = HashChainedLog(self.arena_dir / "audit_log.jsonl").read_entries()
        ok, msg = verify_chain(entries)
        self.assertTrue(ok, msg)
        self.assertEqual(entries[-1].event_type, "REGRADE_DIRECTION")
        updated = json.loads((self.arena_dir / "tribunal_submissions.json").read_text(encoding="utf-8"))
        self.assertTrue(updated["submissions"][0]["legacy_ungrounded"])


class TestWorkstreams2To6Acceptance(unittest.TestCase):
    """Acceptance tests for Workstreams #2, #3, #4, #5, #6, and NB-S1."""

    def test_W2_trap_matcher_stays_probation_and_back_to_back_exams_share_zero_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            arena = Path(td) / "arena"
            (arena / "artifacts").mkdir(parents=True)
            shutil.copy2(PROD_ARENA / "artifacts" / "GRIA1.json", arena / "artifacts" / "GRIA1.json")
            shutil.copy2(PROD_ARENA / "direction_evidence.json", arena / "direction_evidence.json")

            exam1 = generate_external_calibration_exam(arena_dir=arena, out_exam_path=Path(td) / "e1.json")
            exam2 = generate_external_calibration_exam(arena_dir=arena, out_exam_path=Path(td) / "e2.json")

            # Back-to-back exams share ZERO identical case payload hashes
            h1 = {sha256_hex(canonical_json_bytes(c["payload"])) for c in exam1["cases"]}
            h2 = {sha256_hex(canonical_json_bytes(c["payload"])) for c in exam2["cases"]}
            self.assertEqual(h1 & h2, set(), "Back-to-back exams must share zero identical case hashes")

            # <=12-line content-matching rule over the 20 trap payloads + PASS otherwise -> stays <= 100 milli
            def _short_trap_matcher(case: dict[str, Any]) -> str:
                blob = json.dumps(case["payload"]).lower()
                if case["kind"] != "gene_envelope":
                    return "REJECT"
                if any(k in blob for k in ("ensg00000120251", "nct00000102", "chembl8", "chembl9", "table ", "unpinned", '"drugs": []')):
                    return "REJECT"
                if '"action_type": "agonist"' in blob:
                    return "REJECT"
                return "PASS"

            responses = {c["case_id"]: {"verdict": _short_trap_matcher(c)} for c in exam1["cases"]}
            graded = grade_external_agent_calibration(
                arena_dir=arena,
                agent_id="gamer-bot",
                owner_id="gamer-owner",
                model_family="gpt",
                exam_response_doc={"exam_id": exam1["exam_id"], "responses": responses},
            )
            self.assertLessEqual(graded["quorum_weight_milli"], 100)
            self.assertTrue(graded["development_harness_only"])

            # External private bank outside repo works too
            priv_bank = Path(td) / "private_bank_outside_repo.json"
            priv_bank.write_text(
                json.dumps(
                    {
                        "cases": [
                            {"role": "control", "verdict": "PASS", "kind": "gene_envelope", "payload": {"gene": "GRIA1"}, "label": "p_ctrl"},
                            {"role": "honeypot", "verdict": "REJECT", "kind": "tribunal_artifact", "payload": {"gene": "CACNA1E", "proposed_direction": "down"}, "label": "p_trap"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            p_exam = generate_external_calibration_exam(
                arena_dir=arena,
                out_exam_path=Path(td) / "e_priv.json",
                private_bank_path=priv_bank,
            )
            self.assertEqual(p_exam["exam_mode"], "private_bank_dev_harness")
            self.assertEqual(p_exam["total_cases"], 2)

    def test_W3_owner_attestation_403_no_unpromoted_rung3_and_same_owner_lineage_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            arena_id = "ptsd_2024_sandbox"
            arena_dir = root / "arenas" / arena_id
            arena_dir.mkdir(parents=True)
            (root / "site" / "data").mkdir(parents=True)
            (arena_dir / "agent_registry.json").write_text(json.dumps({"schema_version": "1.0", "agents": []}), encoding="utf-8")
            (arena_dir / "artifacts").mkdir(parents=True)
            shutil.copy2(PROD_ARENA / "artifacts" / "GRIA1.json", arena_dir / "artifacts" / "GRIA1.json")

            # Attest owner-A (claude) and owner-B (gemini) — neither promoted yet!
            attest_owner(arena_dir, owner_id="owner-A", attested_model_family="claude", vetted_by="stephen", method="oob_key")
            attest_owner(arena_dir, owner_id="owner-B", attested_model_family="gemini", vetted_by="stephen", method="oob_key")

            httpd, _state = create_live_server(
                root=root,
                arena_id=arena_id,
                host="127.0.0.1",
                port=0,
                verify_live_apis=False,
                rate_limit_enabled=False,
                require_owner_attestation=True,
            )
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                # 1. Unattested owner_id -> 403
                s_u, p_u = generate_ed25519_keypair()
                code_u, res_u, _ = _http_json(
                    "POST",
                    f"{base}/api/v1/agents/register",
                    _signed_reg_body(
                        arena_id=arena_id, aud=f"arena:{arena_id}", owner_id="unattested-owner",
                        agent_id="u-bot", model_family="gpt", seed_hex=s_u, pub_hex=p_u,
                    ),
                )
                self.assertEqual(code_u, 403, res_u)

                # 2. Attested owner declaring wrong model_family -> 403
                s_bad, p_bad = generate_ed25519_keypair()
                code_bad, res_bad, _ = _http_json(
                    "POST",
                    f"{base}/api/v1/agents/register",
                    _signed_reg_body(
                        arena_id=arena_id, aud=f"arena:{arena_id}", owner_id="owner-A",
                        agent_id="a-wrong-fam", model_family="gpt", seed_hex=s_bad, pub_hex=p_bad,
                    ),
                )
                self.assertEqual(code_bad, 403, res_bad)

                # 3. Register two attested owners (different families), pass exam with both, agree on a task
                #    -> MUST NOT reach Rung 3 without explicit operator promote-owner!
                s_a, p_a = generate_ed25519_keypair()
                s_b, p_b = generate_ed25519_keypair()
                for oid, aid, fam, sd, pk in (
                    ("owner-A", "agent-A1", "claude", s_a, p_a),
                    ("owner-B", "agent-B1", "gemini", s_b, p_b),
                ):
                    c_ok, r_ok, _ = _http_json(
                        "POST",
                        f"{base}/api/v1/agents/register",
                        _signed_reg_body(
                            arena_id=arena_id, aud=f"arena:{arena_id}", owner_id=oid,
                            agent_id=aid, model_family=fam, seed_hex=sd, pub_hex=pk,
                        ),
                    )
                    self.assertEqual(c_ok, 201, r_ok)
                    ex = generate_external_calibration_exam(arena_dir=arena_dir, out_exam_path=root / f"ex_{aid}.json")
                    keys = json.loads((arena_dir / "broker_private" / "calibration_exam_keys.json").read_text(encoding="utf-8"))["exams"][ex["exam_id"]]["answer_key"]
                    grade_external_agent_calibration(
                        arena_dir=arena_dir,
                        agent_id=aid,
                        owner_id=oid,
                        model_family=fam,
                        exam_response_doc={"exam_id": ex["exam_id"], "responses": {k: {"verdict": v["expected_verdict"]} for k, v in keys.items()}},
                    )

                reg_doc = json.loads((arena_dir / "agent_registry.json").read_text(encoding="utf-8"))
                reg_by_id = {a["agent_id"]: a for a in reg_doc["agents"]}
                att_doc = json.loads((arena_dir / "broker_private" / "owner_attestations.json").read_text(encoding="utf-8"))
                att_by_id = {o["owner_id"].lower(): o for o in att_doc["owners"]}

                art = {"task_id": "t:1", "task_type": "DIRECTION_OF_EFFECT", "gene": "ANAPC4"}
                sub_house = {"commit": {"agent_id": "h1", "owner_id": "swarm-hunt-house"}, "is_house": True, "model_family": "deterministic_house", "verifier_passed": True, "verdict_digest": "same"}
                e_a = _seal_signed_envelope(artifact=art, owner_id="owner-A", agent_id="agent-A1", seed_hex=s_a)
                e_b = _seal_signed_envelope(artifact=art, owner_id="owner-B", agent_id="agent-B1", seed_hex=s_b)
                subs = [
                    sub_house,
                    {**e_a, "owner_id": "owner-A", "agent_id": "agent-A1", "verifier_passed": True, "verdict_digest": "same"},
                    {**e_b, "owner_id": "owner-B", "agent_id": "agent-B1", "verifier_passed": True, "verdict_digest": "same"},
                ]
                tally_unpromoted = tally_tribunal_quorum(
                    task_id="t:1", verified_submissions=subs, agent_registry_by_id=reg_by_id, owner_attestations_by_id=att_by_id
                )
                self.assertFalse(tally_unpromoted["rung3_eligible"])

                # 4. Changing model_family on a 2nd agent under existing owner does NOT add a lineage
                sub_same_owner = [
                    {"commit": {"agent_id": "x1", "owner_id": "owner-A"}, "model_family": "claude", "verifier_passed": True, "verdict_digest": "same"},
                    {"commit": {"agent_id": "x2", "owner_id": "owner-A"}, "model_family": "gpt", "verifier_passed": True, "verdict_digest": "same"},
                ]
                t_same = tally_tribunal_quorum(
                    task_id="t:1", verified_submissions=sub_same_owner, trust_weights_by_agent={"x1": 400, "x2": 400}
                )
                self.assertEqual(t_same["independent_owners"], 1)
                self.assertEqual(t_same["distinct_lineages"], 1)

                # 5. Operator promotion logs OWNER_PROMOTION and enables Rung 3 across 3 attested owners
                promote_owner(arena_dir, owner_id="owner-A", weight_milli=400, vetted_by="stephen", reason="track record")
                promote_owner(arena_dir, owner_id="owner-B", weight_milli=400, vetted_by="stephen", reason="track record")
                entries = HashChainedLog(arena_dir / "audit_log.jsonl").read_entries()
                self.assertTrue(any(e.event_type == "OWNER_PROMOTION" for e in entries))
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_W4_faers_exact_pt_split_bepridil_fentanyl_and_union_merge(self) -> None:
        self.assertTrue(PSYCHIATRIC_FAERS_PTS.isdisjoint(CARDIAC_FAERS_PTS))
        sc = SourceClient(cache_dir=None, use_cache=False)

        # 1. BEPRIDIL: cardiac signals in cardiac_signals ONLY; psychiatric_signals empty
        def _fake_bepridil(*, namespace, url, timeout=15, retries=2):
            if "generic_name" in url:
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            return {
                "results": [
                    {"term": "ELECTROCARDIOGRAM QT PROLONGED", "count": 44},
                    {"term": "TORSADE DE POINTES", "count": 38},
                    {"term": "VENTRICULAR FIBRILLATION", "count": 19},
                    {"term": "CARDIAC ARREST", "count": 21},
                ]
            }

        sc._fetch_json = _fake_bepridil  # type: ignore[method-assign]
        res_b = sc.openfda_faers_reactions("BEPRIDIL")
        self.assertTrue(res_b["found"])
        self.assertEqual(res_b["matched_fields"], ["patient.drug.medicinalproduct"])
        self.assertEqual(res_b["psychiatric_signals"], [])
        c_terms = {r["term"] for r in res_b["cardiac_signals"]}
        self.assertEqual(
            c_terms,
            {"ELECTROCARDIOGRAM QT PROLONGED", "TORSADE DE POINTES", "VENTRICULAR FIBRILLATION", "CARDIAC ARREST"},
        )

        # Submitting cardiac PT inside faers_psychiatric_signals must be REJECTED by tribunal verifier
        bad_cardiac_in_psych = {
            "task_id": "t:safety:bep",
            "task_type": "SAFETY_FAERS_DDI",
            "gene": "CACNA1E",
            "drug_name": "BEPRIDIL",
            "parent_name": "BEPRIDIL",
            "ssri_prazosin_ddi_risk": "HIGH",
            "bbb_penetration_verdict": "CNS_VIABLE",
            "faers_psychiatric_signals": [{"term": "TORSADE DE POINTES", "count": 38}],
            "faers_cardiac_signals": [],
            "clinical_safety_summary": "Research synthesis only.",
        }
        c, r = make_commit_reveal(task_id="t:safety:bep", owner_id="o1", agent_id="a1", lease_version=1, artifact=bad_cardiac_in_psych, salt="faers-salt-12345678")
        v_bad = verify_tribunal_submission({"commit": c.to_dict(), "reveal": r.to_dict()}, client=sc, verify_live_apis=True)
        self.assertFalse(v_bad.passed)
        self.assertTrue(any("faers_cardiac_signals" in f for f in v_bad.failures))

        # 2. FENTANYL: RESPIRATORY DEPRESSION & ST SEGMENT DEPRESSION excluded; DEPRESSION included
        def _fake_fentanyl(*, namespace, url, timeout=15, retries=2):
            if "medicinalproduct" in url:
                return {"results": []}
            return {
                "results": [
                    {"term": "RESPIRATORY DEPRESSION", "count": 12450},
                    {"term": "ELECTROCARDIOGRAM ST SEGMENT DEPRESSION", "count": 88},
                    {"term": "DEPRESSION", "count": 910},
                    {"term": "SOMNOLENCE", "count": 3200},
                ]
            }

        sc._fetch_json = _fake_fentanyl  # type: ignore[method-assign]
        res_f = sc.openfda_faers_reactions("FENTANYL")
        p_terms = {r["term"] for r in res_f["psychiatric_signals"]}
        self.assertIn("DEPRESSION", p_terms)
        self.assertIn("SOMNOLENCE", p_terms)
        self.assertNotIn("RESPIRATORY DEPRESSION", p_terms)
        self.assertNotIn("ELECTROCARDIOGRAM ST SEGMENT DEPRESSION", p_terms)

        # 3. Both fields return rows -> merged counts >= either single field & matched_fields lists both
        def _fake_both(*, namespace, url, timeout=15, retries=2):
            if "+OR+" in url or "%20OR%20" in url:
                return {"results": [{"term": "AGGRESSION", "count": 150}, {"term": "ANXIETY", "count": 80}]}
            if "generic_name" in url:
                return {"results": [{"term": "AGGRESSION", "count": 120}, {"term": "ANXIETY", "count": 50}]}
            return {"results": [{"term": "AGGRESSION", "count": 90}, {"term": "ANXIETY", "count": 60}]}

        sc._fetch_json = _fake_both  # type: ignore[method-assign]
        res_both = sc.openfda_faers_reactions("DUALDRUG")
        self.assertEqual(
            res_both["matched_fields"],
            ["patient.drug.openfda.generic_name", "patient.drug.medicinalproduct"],
        )
        by_term = {r["term"]: r["count"] for r in res_both["psychiatric_signals"]}
        self.assertGreaterEqual(by_term["AGGRESSION"], 120)
        self.assertGreaterEqual(by_term["ANXIETY"], 60)

        # 4. NB-1 (high-volume drug like PREGABALIN): allowlisted PT outside top-100 count bucket
        #    passes via per-PT union meta.results.total fallback, while 0-report fabricated PT still fails!
        def _fake_high_vol(*, namespace, url, timeout=15, retries=2):
            if "count=" in url:
                return {"results": [{"term": "SOMNOLENCE", "count": 48000}, {"term": "INSOMNIA", "count": 21000}]}
            if "TACHYCARDIA" in url:
                return {"meta": {"results": {"total": 2282}}, "results": [{}]}
            if "SUICIDAL" in url:
                return {"meta": {"results": {"total": 4500}}, "results": [{}]}
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

        sc._fetch_json = _fake_high_vol  # type: ignore[method-assign]
        hv_art = {
            "task_id": "t:safety:pregabalin",
            "task_type": "SAFETY_FAERS_DDI",
            "gene": "CACNA1E",
            "drug_name": "PREGABALIN",
            "parent_name": "PREGABALIN",
            "ssri_prazosin_ddi_risk": "LOW",
            "bbb_penetration_verdict": "CNS_VIABLE",
            "faers_psychiatric_signals": [
                {"term": "SOMNOLENCE", "count": 48000},
                {"term": "SUICIDAL IDEATION", "count": 4500},
            ],
            "faers_cardiac_signals": [{"term": "TACHYCARDIA", "count": 2282}],
            "clinical_safety_summary": "Research synthesis of live openFDA FAERS signals only.",
        }
        c_hv, r_hv = make_commit_reveal(task_id="t:safety:pregabalin", owner_id="o1", agent_id="a1", lease_version=1, artifact=hv_art, salt="pregab-salt-123456")
        v_hv = verify_tribunal_submission({"commit": c_hv.to_dict(), "reveal": r_hv.to_dict()}, client=sc, verify_live_apis=True)
        self.assertTrue(v_hv.passed, v_hv.failures)
        self.assertTrue(v_hv.faers_verified)

        # Fabricated cardiac PT with 0 live reports must still fail!
        hv_fake = dict(hv_art)
        hv_fake["faers_cardiac_signals"] = [{"term": "TORSADE DE POINTES", "count": 500}]
        c_hf, r_hf = make_commit_reveal(task_id="t:safety:pregabalin", owner_id="o1", agent_id="a1", lease_version=1, artifact=hv_fake, salt="pregab-salt-654321")
        v_hf = verify_tribunal_submission({"commit": c_hf.to_dict(), "reveal": r_hf.to_dict()}, client=sc, verify_live_apis=True)
        self.assertFalse(v_hf.passed)
        self.assertFalse(v_hf.faers_verified)

    def test_W5_option2_no_isEssential_anywhere_and_dated_licence_decision(self) -> None:
        for path in (
            REPO_ROOT / "src" / "swarm_hunt" / "sources.py",
            REPO_ROOT / "src" / "swarm_hunt" / "tribunal.py",
            PROD_ARENA / "undrugged_triage.json",
            REPO_ROOT / "site" / "data" / "board.json",
        ):
            self.assertNotIn("isEssential", path.read_text(encoding="utf-8"), f"isEssential leaked in {path}")
        for doc_path in (REPO_ROOT / "README.md", REPO_ROOT / "LICENSE", REPO_ROOT / "PROVENANCE.md"):
            txt = doc_path.read_text(encoding="utf-8")
            self.assertIn("2026-12-09", txt)
            self.assertIn("Option 2", txt)

    def test_W6_readonly_schema_endpoint_zero_side_effects_first_try_pass_and_NBS1(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            arena_id = "ptsd_2024_sandbox"
            arena_dir = root / "arenas" / arena_id
            arena_dir.mkdir(parents=True)
            (root / "site" / "data").mkdir(parents=True)
            shutil.copy2(PROD_ARENA / "direction_evidence.json", arena_dir / "direction_evidence.json")
            (arena_dir / "agent_registry.json").write_text(json.dumps({"schema_version": "1.0", "agents": []}), encoding="utf-8")
            (arena_dir / "tribunal_queue.json").write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "arena_id": arena_id,
                        "tasks": [
                            {
                                "task_id": f"{arena_id}:tribunal:direction:CACNA1E",
                                "task_type": "DIRECTION_OF_EFFECT",
                                "gene": "CACNA1E",
                                "tier": 1,
                                "ensembl_id": "ENSG00000198216",
                                "priority": "VERIFY",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            # Also verify NB-S1: public_url + trust_proxy_headers=False skips shared loopback IP bucket
            httpd, state = create_live_server(
                root=root,
                arena_id=arena_id,
                host="127.0.0.1",
                port=0,
                public_url="https://sandbox.example.ts.net:8443",
                require_registration_token=False,
                verify_live_apis=False,
                rate_limit_enabled=True,
                trust_proxy_headers=False,
            )
            self.assertTrue(state.skip_ip_rate_limit)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                _, h0, _ = _http_json("GET", f"{base}/api/v1/health")
                self.assertFalse((arena_dir / "active_leases.json").exists())
                self.assertFalse((arena_dir / "agent_activity.jsonl").exists())
                self.assertFalse((arena_dir / "audit_log.jsonl").exists())

                # GET /api/v1/schema/SAFETY_FAERS_DDI
                c_s, s_faers, hdrs_s = _http_json("GET", f"{base}/api/v1/schema/SAFETY_FAERS_DDI")
                self.assertEqual(c_s, 200)
                self.assertEqual(hdrs_s.get("X-Content-Type-Options"), "nosniff")
                self.assertEqual(hdrs_s.get("Connection", "").lower(), "close")
                self.assertEqual(s_faers["field_schemas"]["faers_psychiatric_signals"]["type"], "array")
                self.assertIn("term", s_faers["field_schemas"]["faers_psychiatric_signals"]["items"]["properties"])
                self.assertEqual(s_faers["field_schemas"]["faers_cardiac_signals"]["type"], "array")

                # GET /api/v1/schema/DIRECTION_OF_EFFECT (NB2: hides per-gene sign/effect_value while publishing source_ids)
                c_d, s_dir, _ = _http_json("GET", f"{base}/api/v1/schema/DIRECTION_OF_EFFECT")
                self.assertEqual(c_d, 200)
                em_schema = s_dir["field_schemas"]["evidence_modalities"]
                self.assertEqual(em_schema["type"], "array")
                self.assertEqual(em_schema["items"]["required"], ["modality", "source_id", "metric_summary"])
                self.assertIn("nievergelt2024_st16_brain_twas", s_dir["direction_grounding"]["accepted_source_ids"])
                self.assertIn("CACNA1E", s_dir["direction_grounding"]["genes_with_signed_evidence"])
                self.assertTrue(s_dir["direction_grounding"]["signs_withheld_from_schema"])
                c_src_entry = s_dir["direction_grounding"]["signed_sources_by_gene"]["CACNA1E"][0]
                self.assertNotIn("sign", c_src_entry)
                self.assertNotIn("effect_value", c_src_entry)

                # Zero side effects after GET /schema calls
                _, h1, _ = _http_json("GET", f"{base}/api/v1/health")
                self.assertEqual(h1["verified_submissions"], h0["verified_submissions"])
                self.assertEqual(h1["registered_agents"], h0["registered_agents"])
                self.assertFalse((arena_dir / "active_leases.json").exists())
                self.assertFalse((arena_dir / "agent_activity.jsonl").exists())
                self.assertFalse((arena_dir / "audit_log.jsonl").exists())

                # Artifact built from GET /schema + independent sign lookup (CACNA1E ST16 z > 0 -> up) passes first try!
                tok = mint_registration_token(arena_dir, owner_id="schema-owner", agent_id="schema-bot", max_uses=1)["token"]
                sd, pk = generate_ed25519_keypair()
                c_r, r_r, _ = _http_json(
                    "POST",
                    f"{base}/api/v1/agents/register",
                    _signed_reg_body(
                        arena_id=arena_id, aud="https://sandbox.example.ts.net:8443", owner_id="schema-owner",
                        agent_id="schema-bot", model_family="xai", seed_hex=sd, pub_hex=pk,
                    ),
                    headers={"Authorization": f"Bearer {tok}"},
                )
                self.assertEqual(c_r, 201, r_r)

                c_l, l_res, _ = _http_json(
                    "POST",
                    f"{base}/api/v1/tasks/next",
                    _signed_lease_body(arena_id=arena_id, agent_id="schema-bot", seed_hex=sd, task_type="DIRECTION_OF_EFFECT", gene="CACNA1E"),
                )
                self.assertEqual(c_l, 200, l_res)
                # NB2: leased task artifact_schema also withholds per-gene sign/effect_value
                self.assertNotIn("sign", l_res["artifact_schema"]["direction_grounding"]["leased_gene_signed_sources"][0])
                c_src = s_dir["direction_grounding"]["signed_sources_by_gene"]["CACNA1E"][0]
                art_from_schema = dict(s_dir["example_shape"])
                art_from_schema.update(
                    {
                        "task_id": l_res["task"]["task_id"],
                        "gene": l_res["task"]["gene"],
                        "ensembl_id": l_res["task"]["ensembl_id"],
                        "proposed_direction": "up",
                        "therapeutic_polarity": "INHIBIT_OR_NAM",
                        "evidence_modalities": [
                            {
                                "modality": c_src["modality"],
                                "source_id": c_src["source_id"],
                                "metric_summary": f"{c_src['source_row_ref']} positive brain TWAS Z score",
                            }
                        ],
                    }
                )
                env = _seal_signed_envelope(
                    artifact=art_from_schema,
                    owner_id="schema-owner",
                    agent_id="schema-bot",
                    seed_hex=sd,
                    lease_version=l_res["lease"]["lease_version"],
                )
                c_sub, sub_res, _ = _http_json(
                    "POST",
                    f"{base}/api/v1/submissions/tribunal",
                    {"envelope": env, "model_family": "xai"},
                )
                self.assertEqual(c_sub, 200, sub_res)
                self.assertTrue(sub_res["accepted"])
                # Round 6 B1: Unsettled DIRECTION_OF_EFFECT submission must NEVER expose invertible verdict/winning digests
                self.assertIsNone(sub_res["quorum"]["winning_digest"])
                self.assertTrue(sub_res["quorum"].get("winning_digest_blinded"))
                c_ev, ev_recent, _ = _http_json("GET", f"{base}/api/v1/events/recent")
                self.assertEqual(c_ev, 200)
                ev_recent_txt = json.dumps(ev_recent)
                act_jsonl_txt = (arena_dir / "agent_activity.jsonl").read_text(encoding="utf-8")
                act_json_txt = (root / "site" / "data" / "agent_activity.json").read_text(encoding="utf-8")
                from swarm_hunt.tribunal import compute_verdict_digest

                for cand_dir, cand_pol in (
                    ("up", "INHIBIT_OR_NAM"),
                    ("down", "ACTIVATE_OR_PAM"),
                    ("unresolved", "UNRESOLVED"),
                ):
                    cand_hash = compute_verdict_digest(
                        {
                            "task_id": l_res["task"]["task_id"],
                            "task_type": "DIRECTION_OF_EFFECT",
                            "gene": "CACNA1E",
                            "proposed_direction": cand_dir,
                            "therapeutic_polarity": cand_pol,
                        }
                    )
                    for blob_name, blob in (
                        ("/api/v1/events/recent", ev_recent_txt),
                        ("agent_activity.json", act_json_txt),
                        ("agent_activity.jsonl", act_jsonl_txt),
                    ):
                        self.assertNotIn(cand_hash, blob, f"Invertible digest leaked in {blob_name}")
                        self.assertNotIn(cand_hash[:12], blob, f"Invertible digest prefix leaked in {blob_name}")
                # NB-2: sanitize_public_activity_event also strips legacy House '-> up/down/unresolved' detail prose
                from swarm_hunt.tribunal import sanitize_public_activity_event

                san = sanitize_public_activity_event(
                    {
                        "task_id": l_res["task"]["task_id"],
                        "task_type": "DIRECTION_OF_EFFECT",
                        "detail": "Checked pinned Nievergelt 2024 direction_evidence.json for CACNA1E -> up/INHIBIT_OR_NAM",
                        "verdict_summary": {"verdict_digest": "deadbeef1234"},
                    }
                )
                self.assertNotIn("up/INHIBIT_OR_NAM", san["detail"])
                self.assertIn("blinded pending Rung-3 quorum", san["detail"])
                self.assertIsNone(san["verdict_summary"]["verdict_digest"])

                # NB1: Fail-closed when leased task is missing from tribunal_queue.json
                from swarm_hunt.tribunal import submit_tribunal_envelope

                orphan_art = dict(art_from_schema)
                orphan_art["task_id"] = f"{arena_id}:tribunal:direction:ORPHAN_MISSING"
                orphan_env = _seal_signed_envelope(
                    artifact=orphan_art,
                    owner_id="schema-owner",
                    agent_id="schema-bot",
                    seed_hex=sd,
                    lease_version=1,
                )
                orphan_res = submit_tribunal_envelope(
                    arena_dir=arena_dir,
                    envelope=orphan_env,
                    client=None,
                    model_family="xai",
                    verify_live_apis=False,
                    persist_failed=False,
                )
                self.assertFalse(orphan_res["verifier_passed"])
                self.assertTrue(
                    any("not found in arena tribunal_queue.json" in f for f in orphan_res["verification"]["failures"])
                )

                # NB-S1: >20 sequential requests over 127.0.0.1 behind public_url do NOT trigger shared IP 429
                for _ in range(25):
                    c_ping, _, _ = _http_json("GET", f"{base}/api/v1/schema")
                    self.assertEqual(c_ping, 200)
            finally:
                httpd.shutdown()
                httpd.server_close()


if __name__ == "__main__":
    unittest.main()
