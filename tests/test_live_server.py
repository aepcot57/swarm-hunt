"""Unit tests for Swarm Hunt Hardened Live Intake Server, Leases, Auth, Crypto & Bridge."""

from __future__ import annotations

import importlib.util
import json
import secrets
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from crosscheck_core.canonical import (
    CanonicalizationError,
    canonical_json_bytes,
    make_commit_reveal,
    strict_json_loads,
)
from crosscheck_core.signing import (
    ed25519_verify,
    generate_ed25519_keypair,
    is_valid_ed25519_pubkey,
    sign_canonical_payload,
)
from swarm_hunt.server import (
    DEFAULT_PORT,
    LEASE_SIGNATURE_DOMAIN,
    REGISTER_SIGNATURE_DOMAIN,
    SSEBroadcaster,
    build_lease_claim,
    build_registration_claim,
    create_live_server,
    mint_registration_token,
)
from swarm_hunt.tribunal import COMMIT_SIGNATURE_DOMAIN

ROOT = Path(__file__).resolve().parents[1]


def _load_bridge_module():
    spec = importlib.util.spec_from_file_location("grokbot_bridge", ROOT / "scripts" / "grokbot_bridge.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _http_raw(
    method: str,
    url: str,
    raw_body: bytes | None = None,
    *,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict, dict[str, str]]:
    req_headers = dict(headers or {})
    if raw_body is not None and "Content-Type" not in req_headers:
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=raw_body, method=method, headers=req_headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw) if raw.strip() else {}
            return resp.status, parsed, dict(resp.headers.items())
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw.strip() else {"error": str(exc)}
        except Exception:
            parsed = {"error": raw}
        return exc.code, parsed, dict(exc.headers.items())


def _http_json(
    method: str,
    url: str,
    body: dict | None = None,
    *,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict, dict[str, str]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    return _http_raw(method, url, data, headers=headers)


def _signed_reg_body(
    *,
    arena_id: str,
    owner_id: str,
    agent_id: str,
    model_family: str,
    pubkey_hex: str,
    seed_hex: str,
    aud: str | None = None,
    iat: int | None = None,
    nonce: str | None = None,
) -> dict:
    eff_aud = aud or f"arena:{arena_id}"
    eff_iat = int(time.time()) if iat is None else iat
    eff_nonce = nonce or secrets.token_hex(16)
    claim = build_registration_claim(
        arena_id=arena_id,
        owner_id=owner_id,
        agent_id=agent_id,
        model_family=model_family,
        pubkey_hex=pubkey_hex,
        aud=eff_aud,
        iat=eff_iat,
        nonce=eff_nonce,
    )
    sig = sign_canonical_payload(seed_hex, claim, domain=REGISTER_SIGNATURE_DOMAIN)
    return {
        "owner_id": owner_id,
        "agent_id": agent_id,
        "model_family": model_family,
        "pubkey_hex": pubkey_hex,
        "aud": eff_aud,
        "iat": eff_iat,
        "nonce": eff_nonce,
        "registration_signature": sig,
    }


def _signed_lease_body(
    *,
    arena_id: str,
    agent_id: str,
    seed_hex: str,
    task_type: str = "",
    gene: str = "",
    ts: int | None = None,
    nonce: str | None = None,
) -> dict:
    eff_ts = int(time.time()) if ts is None else ts
    eff_nonce = nonce or secrets.token_hex(16)
    claim = build_lease_claim(
        arena_id=arena_id,
        agent_id=agent_id,
        ts=eff_ts,
        nonce=eff_nonce,
        task_type=task_type,
        gene=gene,
    )
    sig = sign_canonical_payload(seed_hex, claim, domain=LEASE_SIGNATURE_DOMAIN)
    return {
        "agent_id": agent_id,
        "task_type": task_type,
        "gene": gene,
        "ts": eff_ts,
        "nonce": eff_nonce,
        "lease_signature": sig,
    }


def _valid_grm8_artifact() -> dict:
    return {
        "task_id": "ptsd_2024:tribunal:DIRECTION_OF_EFFECT:GRM8",
        "task_type": "DIRECTION_OF_EFFECT",
        "gene": "GRM8",
        "ensembl_id": "ENSG00000179603",
        "proposed_direction": "unresolved",
        "therapeutic_polarity": "UNRESOLVED",
        "confidence": "low",
        "evidence_modalities": [
            {
                "modality": "mouse_ko",
                "source_id": "IMPC:MGI:1351345",
                "metric_summary": "Supporting mouse KO anxiety phenotype; no signed human TWAS/SMR pinned.",
                "directional": False,
            }
        ],
        "rationale": "No signed genetic direction pinned for GRM8; mouse KO is supporting context only. Research synthesis, not medical advice.",
    }


class LiveServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.arena_dir = self.root / "arenas" / "ptsd_2024"
        (self.root / "site" / "data").mkdir(parents=True, exist_ok=True)
        self.arena_dir.mkdir(parents=True, exist_ok=True)
        (self.root / "site" / "index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")
        (self.arena_dir / "agent_registry.json").write_text(
            json.dumps({"schema_version": "1.0", "agents": []}),
            encoding="utf-8",
        )
        (self.arena_dir / "tribunal_queue.json").write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "arena_id": "ptsd_2024",
                    "tasks": [
                        {
                            "task_id": "ptsd_2024:tribunal:DIRECTION_OF_EFFECT:GRM8",
                            "task_type": "DIRECTION_OF_EFFECT",
                            "gene": "GRM8",
                            "tier": 1,
                            "priority": "HIGH",
                            "ensembl_id": "ENSG00000179603",
                        },
                        {
                            "task_id": "ptsd_2024:redteam:ARHGAP15",
                            "task_type": "RED_TEAM_CHALLENGE",
                            "gene": "ARHGAP15",
                            "tier": 1,
                            "priority": "HIGH",
                            "ensembl_id": "ENSG00000075884",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        self.httpd, self.state = create_live_server(
            root=self.root,
            arena_id="ptsd_2024",
            host="127.0.0.1",
            port=0,
            verify_live_apis=False,
            rate_limit_enabled=False,
        )
        self.port = self.httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self._tmp.cleanup()

    def test_defaults_lease_auth_replay_and_end_to_end_passing_submission(self) -> None:
        bridge = _load_bridge_module()
        self.assertEqual(DEFAULT_PORT, 8787)
        self.assertEqual(bridge.DEFAULT_BASE_URL, "http://127.0.0.1:8787")

        code, h, _ = _http_json("GET", f"{self.base}/api/v1/health")
        self.assertEqual(code, 200)
        self.assertEqual(h["service"], "swarm-hunt")
        self.assertTrue(h["lease_auth_required"])

        # B1: Unauthenticated GET /api/v1/tasks/next MUST return 405
        c_get_next, _, hdrs_get = _http_json("GET", f"{self.base}/api/v1/tasks/next?agent_id=grokbot-v1")
        self.assertEqual(c_get_next, 405)
        self.assertEqual(hdrs_get.get("Allow"), "POST")

        # SSE stream delivers id + hello
        sse_frame = bridge.check_event_stream(self.base)
        self.assertEqual(sse_frame["event"], "hello")
        self.assertIsNotNone(sse_frame["id"])

        # Register agent cleanly with fresh PoP
        seed1, pub1 = generate_ed25519_keypair()
        seed2, pub2 = generate_ed25519_keypair()
        c_reg, r_reg, _ = _http_json(
            "POST",
            f"{self.base}/api/v1/agents/register",
            _signed_reg_body(
                arena_id="ptsd_2024",
                owner_id="stephen",
                agent_id="grokbot-v1",
                model_family="xai",
                pubkey_hex=pub1,
                seed_hex=seed1,
            ),
        )
        self.assertEqual(c_reg, 201)
        self.assertTrue(r_reg["agent"]["registration_pop_verified"])

        # Submitting BEFORE leasing MUST fail 403 (B1)
        key_doc = {"owner_id": "stephen", "agent_id": "grokbot-v1", "pubkey_hex": pub1, "seed_hex": seed1}
        env_unleased = bridge.build_signed_envelope(
            key_doc=key_doc, artifact=_valid_grm8_artifact(), lease_version=1
        )
        c_unleased, _, _ = _http_json(
            "POST",
            f"{self.base}/api/v1/submissions/tribunal",
            {"model_family": "xai", "envelope": env_unleased},
        )
        self.assertEqual(c_unleased, 403)

        # Signed lease POST /api/v1/tasks/next succeeds and includes artifact_schema (B1, B4)
        lease_req = _signed_lease_body(
            arena_id="ptsd_2024",
            agent_id="grokbot-v1",
            seed_hex=seed1,
            gene="GRM8",
        )
        c_lease, r_lease, _ = _http_json("POST", f"{self.base}/api/v1/tasks/next", lease_req)
        self.assertEqual(c_lease, 200)
        self.assertFalse(r_lease["reused_lease"])
        self.assertEqual(r_lease["lease"]["lease_version"], 1)
        self.assertIn("required_fields", r_lease["artifact_schema"])
        self.assertEqual(r_lease["task"]["task_id"], "ptsd_2024:tribunal:DIRECTION_OF_EFFECT:GRM8")

        # Replaying the exact same lease nonce MUST fail 403
        c_lease_replay, _, _ = _http_json("POST", f"{self.base}/api/v1/tasks/next", lease_req)
        self.assertEqual(c_lease_replay, 403)

        # Fresh lease call while active lease exists reuses it idempotently (no extra activity spam)
        _, ev_before, _ = _http_json("GET", f"{self.base}/api/v1/events/recent")
        c_lease2, r_lease2, _ = _http_json(
            "POST",
            f"{self.base}/api/v1/tasks/next",
            _signed_lease_body(arena_id="ptsd_2024", agent_id="grokbot-v1", seed_hex=seed1, gene="GRM8"),
        )
        self.assertEqual(c_lease2, 200)
        self.assertTrue(r_lease2["reused_lease"])
        self.assertEqual(r_lease2["lease"]["lease_version"], 1)
        _, ev_after, _ = _http_json("GET", f"{self.base}/api/v1/events/recent")
        self.assertEqual(ev_before["total_events"], ev_after["total_events"])

        # Wrong-key commit_signature -> 403
        bad_env = bridge.build_signed_envelope(key_doc=key_doc, artifact=_valid_grm8_artifact(), lease_version=1)
        bad_env["commit_signature"] = sign_canonical_payload(seed2, bad_env["commit"], domain=COMMIT_SIGNATURE_DOMAIN)
        c_bad_sig, _, _ = _http_json(
            "POST",
            f"{self.base}/api/v1/submissions/tribunal",
            {"model_family": "xai", "envelope": bad_env},
        )
        self.assertEqual(c_bad_sig, 403)

        # B3: Tampered reveal.artifact -> 400 and ZERO persistence
        tampered_env = bridge.build_signed_envelope(key_doc=key_doc, artifact=_valid_grm8_artifact(), lease_version=1)
        tampered_env["reveal"]["artifact"]["confidence"] = "high"
        c_tamp, r_tamp, _ = _http_json(
            "POST",
            f"{self.base}/api/v1/submissions/tribunal",
            {"model_family": "xai", "envelope": tampered_env},
        )
        self.assertEqual(c_tamp, 400)
        self.assertFalse(r_tamp["accepted"])

        # B3: Hard verifier failure -> HTTP 422, accepted=False, ZERO persistence, task NOT burned
        bad_art = _valid_grm8_artifact()
        bad_art["proposed_direction"] = "up"  # contradicts ACTIVATE_OR_PAM
        env_fail = bridge.build_signed_envelope(
            key_doc=key_doc, artifact=bad_art, lease_version=1, validate_schema=False
        )
        c_fail, r_fail, _ = _http_json(
            "POST",
            f"{self.base}/api/v1/submissions/tribunal",
            {"model_family": "xai", "envelope": env_fail},
        )
        self.assertEqual(c_fail, 422)
        self.assertFalse(r_fail["accepted"])
        self.assertFalse(r_fail["verifier_passed"])
        self.assertEqual(r_fail["verified_submissions"], 0)
        # Task must NOT be burned: agent can immediately submit the corrected artifact under the same lease!
        good_env = bridge.build_signed_envelope(
            key_doc=key_doc,
            artifact=_valid_grm8_artifact(),
            lease_version=1,
            expected_task=r_lease["task"],
        )
        c_ok, r_ok, _ = _http_json(
            "POST",
            f"{self.base}/api/v1/submissions/tribunal",
            {"model_family": "xai", "envelope": good_env},
        )
        self.assertEqual(c_ok, 200)
        self.assertTrue(r_ok["ok"])
        self.assertTrue(r_ok["accepted"])
        self.assertTrue(r_ok["verifier_passed"])
        self.assertEqual(r_ok["verified_submissions"], 1)

        # B3: Replaying the identical passing envelope is idempotent (200, already_submitted=True, no double count)
        c_rep, r_rep, _ = _http_json(
            "POST",
            f"{self.base}/api/v1/submissions/tribunal",
            {"model_family": "xai", "envelope": good_env},
        )
        self.assertEqual(c_rep, 200)
        self.assertTrue(r_rep["already_submitted"])
        self.assertEqual(r_rep["verified_submissions"], 1)

        # B3: Submitting a DIFFERENT envelope for the already-accepted task returns 409 Conflict
        diff_env = bridge.build_signed_envelope(key_doc=key_doc, artifact=_valid_grm8_artifact(), lease_version=1)
        c_conf, _, _ = _http_json(
            "POST",
            f"{self.base}/api/v1/submissions/tribunal",
            {"model_family": "xai", "envelope": diff_env},
        )
        self.assertEqual(c_conf, 409)

    def test_scoped_token_no_enumeration_concurrency_revocation_and_corrupt_store(self) -> None:
        minted = mint_registration_token(self.arena_dir, owner_id="grokbot-owner", max_uses=1)
        token = minted["token"]

        httpd, _ = create_live_server(
            root=self.root,
            arena_id="ptsd_2024",
            host="127.0.0.1",
            port=0,
            verify_live_apis=False,
            public_url="https://demo-swarm.trycloudflare.com",
            require_registration_token=True,
            rate_limit_enabled=False,
        )
        port = httpd.server_address[1]
        base = f"http://127.0.0.1:{port}"
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            # B2: Auto-enabled Host allowlist from --public-url rejects evil Host even without --allowed-hosts
            c_evil_host, _, hdrs_evil = _http_json(
                "GET", f"{base}/api/v1/health", headers={"Host": "evil.example"}
            )
            self.assertEqual(c_evil_host, 400)
            self.assertEqual(hdrs_evil.get("Connection", "").lower(), "close")

            # N9: Disallowed Origin on OPTIONS gets NO Allow-Methods / Allow-Headers
            c_opt, _, hdrs_opt = _http_raw(
                "OPTIONS", f"{base}/api/v1/agents/register", headers={"Origin": "https://evil.example"}
            )
            self.assertEqual(c_opt, 204)
            self.assertNotIn("Access-Control-Allow-Origin", hdrs_opt)
            self.assertNotIn("Access-Control-Allow-Methods", hdrs_opt)

            # N13: 'warehouse-bot' is NOT blocked by house check, while 'swarm-hunt-house' IS blocked
            seed_wh, pub_wh = generate_ed25519_keypair()
            minted_wh = mint_registration_token(self.arena_dir, owner_id="warehouse-owner", max_uses=1)
            c_wh, _, _ = _http_json(
                "POST",
                f"{base}/api/v1/agents/register",
                _signed_reg_body(
                    arena_id="ptsd_2024",
                    owner_id="warehouse-owner",
                    agent_id="warehouse-bot",
                    model_family="xai",
                    pubkey_hex=pub_wh,
                    seed_hex=seed_wh,
                    aud="https://demo-swarm.trycloudflare.com",
                ),
                headers={"X-Registration-Token": minted_wh["token"]},
            )
            self.assertEqual(c_wh, 201)

            # N1: Unauthenticated request for existing agent_id MUST return 401 (NOT 409 enumeration!)
            seed_probe, pub_probe = generate_ed25519_keypair()
            c_enum, _, _ = _http_json(
                "POST",
                f"{base}/api/v1/agents/register",
                _signed_reg_body(
                    arena_id="ptsd_2024",
                    owner_id="someone-else",
                    agent_id="warehouse-bot",
                    model_family="xai",
                    pubkey_hex=pub_probe,
                    seed_hex=seed_probe,
                    aud="https://demo-swarm.trycloudflare.com",
                ),
            )
            self.assertEqual(c_enum, 401)

            # N6: Wrong aud or stale iat rejected 403
            c_bad_aud, _, _ = _http_json(
                "POST",
                f"{base}/api/v1/agents/register",
                _signed_reg_body(
                    arena_id="ptsd_2024",
                    owner_id="grokbot-owner",
                    agent_id="grokbot-aud",
                    model_family="xai",
                    pubkey_hex=pub_probe,
                    seed_hex=seed_probe,
                    aud="https://wrong-host.example",
                ),
                headers={"X-Registration-Token": token},
            )
            self.assertEqual(c_bad_aud, 403)

            c_stale, _, _ = _http_json(
                "POST",
                f"{base}/api/v1/agents/register",
                _signed_reg_body(
                    arena_id="ptsd_2024",
                    owner_id="grokbot-owner",
                    agent_id="grokbot-stale",
                    model_family="xai",
                    pubkey_hex=pub_probe,
                    seed_hex=seed_probe,
                    aud="https://demo-swarm.trycloudflare.com",
                    iat=int(time.time()) - 900,
                ),
                headers={"X-Registration-Token": token},
            )
            self.assertEqual(c_stale, 403)

            # N15: Concurrent redemption of a max_uses=1 token -> exactly one 201 and one 403
            results: list[int] = []
            barrier = threading.Barrier(2)

            def _race(agent_name: str) -> None:
                s, p = generate_ed25519_keypair()
                body = _signed_reg_body(
                    arena_id="ptsd_2024",
                    owner_id="grokbot-owner",
                    agent_id=agent_name,
                    model_family="xai",
                    pubkey_hex=p,
                    seed_hex=s,
                    aud="https://demo-swarm.trycloudflare.com",
                )
                barrier.wait()
                code_r, _, _ = _http_json(
                    "POST",
                    f"{base}/api/v1/agents/register",
                    body,
                    headers={"X-Registration-Token": token},
                )
                results.append(code_r)

            t1 = threading.Thread(target=_race, args=("race-agent-1",))
            t2 = threading.Thread(target=_race, args=("race-agent-2",))
            t1.start()
            t2.start()
            t1.join()
            t2.join()
            self.assertEqual(sorted(results), [201, 403])

            # Revoked token -> 403
            rev_mint = mint_registration_token(self.arena_dir, owner_id="rev-owner", max_uses=2)
            tok_path = self.arena_dir / "broker_private" / "registration_tokens.json"
            tdoc = json.loads(tok_path.read_text(encoding="utf-8"))
            for rec in tdoc["tokens"]:
                if rec["token_id"] == rev_mint["token_id"]:
                    rec["revoked"] = True
            tok_path.write_text(json.dumps(tdoc), encoding="utf-8")
            s_rev, p_rev = generate_ed25519_keypair()
            c_rev, _, _ = _http_json(
                "POST",
                f"{base}/api/v1/agents/register",
                _signed_reg_body(
                    arena_id="ptsd_2024",
                    owner_id="rev-owner",
                    agent_id="rev-agent",
                    model_family="xai",
                    pubkey_hex=p_rev,
                    seed_hex=s_rev,
                    aud="https://demo-swarm.trycloudflare.com",
                ),
                headers={"X-Registration-Token": rev_mint["token"]},
            )
            self.assertEqual(c_rev, 403)

            # Corrupt token file -> clean JSON 500 (not dropped socket)
            tok_path.write_text("{corrupt json", encoding="utf-8")
            c_corrupt, r_corrupt, _ = _http_json(
                "POST",
                f"{base}/api/v1/agents/register",
                _signed_reg_body(
                    arena_id="ptsd_2024",
                    owner_id="rev-owner",
                    agent_id="rev-agent-2",
                    model_family="xai",
                    pubkey_hex=p_rev,
                    seed_hex=s_rev,
                    aud="https://demo-swarm.trycloudflare.com",
                ),
                headers={"X-Registration-Token": rev_mint["token"]},
            )
            self.assertEqual(c_corrupt, 500)
            self.assertFalse(r_corrupt["ok"])
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_crypto_small_order_jcs_int_range_and_http_framing(self) -> None:
        # N3: Identity / small-order Ed25519 key rejected everywhere
        identity_pub = "01" + ("00" * 31)
        universal_sig = "01" + ("00" * 31) + ("00" * 32)
        self.assertFalse(is_valid_ed25519_pubkey(identity_pub))
        self.assertFalse(ed25519_verify(identity_pub, b"any message", universal_sig))

        c_small, _, _ = _http_json(
            "POST",
            f"{self.base}/api/v1/agents/register",
            {
                "owner_id": "stephen",
                "agent_id": "small-order-bot",
                "model_family": "xai",
                "pubkey_hex": identity_pub,
                "aud": "arena:ptsd_2024",
                "iat": int(time.time()),
                "nonce": secrets.token_hex(16),
                "registration_signature": {"pubkey_hex": identity_pub, "signature_hex": universal_sig},
            },
        )
        self.assertEqual(c_small, 400)

        # N5: Out-of-range integer (> 2^53-1), duplicate keys, and NaN rejected
        with self.assertRaises(CanonicalizationError):
            canonical_json_bytes({"big": 2**70})
        with self.assertRaises(CanonicalizationError):
            strict_json_loads('{"a": 1, "a": 2}')
        with self.assertRaises(CanonicalizationError):
            strict_json_loads('{"a": NaN}')

        c_dup, _, _ = _http_raw(
            "POST",
            f"{self.base}/api/v1/agents/register",
            b'{"owner_id":"a","owner_id":"b"}',
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(c_dup, 400)

        c_nan, _, _ = _http_raw(
            "POST",
            f"{self.base}/api/v1/agents/register",
            b'{"owner_id": NaN}',
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(c_nan, 400)

        # N9: text/plain POST rejected with 415
        c_txt, _, _ = _http_raw(
            "POST",
            f"{self.base}/api/v1/agents/register",
            b'{"owner_id":"stephen"}',
            headers={"Content-Type": "text/plain"},
        )
        self.assertEqual(c_txt, 415)

        # N9: Wildcard CORS refused when registration token required
        with self.assertRaises(ValueError):
            create_live_server(
                root=self.root,
                arena_id="ptsd_2024",
                host="127.0.0.1",
                port=0,
                cors_origin="*",
                require_registration_token=True,
            )

    def test_sse_slow_consumer_eviction_and_caps_and_rate_limit(self) -> None:
        # B2: Slow consumer receives None sentinel on drop (no zombie client)
        bc = SSEBroadcaster(max_clients=2, max_per_peer=1, queue_size=2)
        q1 = bc.subscribe("peer-a")
        self.assertIsNotNone(q1)
        self.assertIsNone(bc.subscribe("peer-a"))  # per-peer cap = 1
        q2 = bc.subscribe("peer-b")
        self.assertIsNotNone(q2)
        self.assertIsNone(bc.subscribe("peer-c"))  # global cap = 2

        assert q1 is not None and q2 is not None
        bc.publish("activity", {"n": 1})
        q2.get_nowait()  # q2 is a fast consumer; q1 is a slow consumer
        bc.publish("activity", {"n": 2})
        q2.get_nowait()
        bc.publish("activity", {"n": 3})  # overflows q1 (maxsize=2), keeps q2
        self.assertEqual(bc.client_count(), 1)
        items = [q1.get_nowait(), q1.get_nowait()]
        self.assertIn(None, items)
        self.assertIn("id:", str(q2.get_nowait()))

        # Rate limiting returns 429 + Retry-After
        httpd_rl, state_rl = create_live_server(
            root=self.root,
            arena_id="ptsd_2024",
            host="127.0.0.1",
            port=0,
            verify_live_apis=False,
            rate_limit_enabled=True,
        )
        state_rl.rl_register = type(state_rl.rl_register)(capacity=2, refill_per_sec=0.01)
        port_rl = httpd_rl.server_address[1]
        t_rl = threading.Thread(target=httpd_rl.serve_forever, daemon=True)
        t_rl.start()
        try:
            codes = []
            for _ in range(4):
                c, _, hdrs = _http_json("POST", f"http://127.0.0.1:{port_rl}/api/v1/agents/register", {})
                codes.append((c, hdrs.get("Retry-After")))
            self.assertIn(429, [c for c, _ in codes])
        finally:
            httpd_rl.shutdown()
            httpd_rl.server_close()

    def test_bridge_guards_https_service_keygen_and_cli_roundtrip(self) -> None:
        bridge = _load_bridge_module()

        # N14: Non-loopback http:// rejected
        with self.assertRaises(ValueError):
            bridge.resolve_base_url("http://example.com:8787")
        self.assertEqual(bridge.resolve_base_url("https://example.com:8443/"), "https://example.com:8443")

        # N14: Health check requires service == "swarm-hunt"
        class WrongAppHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                raw = json.dumps({"ok": True, "mode": "LIVE_INTAKE_ED25519", "ed25519_required": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        fake = HTTPServer(("127.0.0.1", 0), WrongAppHandler)
        t = threading.Thread(target=fake.serve_forever, daemon=True)
        t.start()
        try:
            with self.assertRaises(RuntimeError):
                bridge.verify_swarm_hunt_health(f"http://127.0.0.1:{fake.server_address[1]}")
        finally:
            fake.shutdown()
            fake.server_close()

        # N14 + B4: End-to-end CLI roundtrip via grokbot_bridge.main -> verifier_passed=True
        key_path = self.root / "bridge_test.key.json"
        lease_path = self.root / "bridge_lease.json"
        art_path = self.root / "bridge_art.json"

        self.assertEqual(bridge.main(["keygen", "--owner", "stephen", "--agent", "bridge-e2e", "--out", str(key_path)]), 0)
        # Exclusive create refuses overwrite without --force
        self.assertEqual(bridge.main(["keygen", "--owner", "stephen", "--agent", "bridge-e2e", "--out", str(key_path)]), 1)
        self.assertEqual(bridge.main(["register", "--base-url", self.base, "--key", str(key_path), "--model-family", "xai"]), 0)
        self.assertEqual(
            bridge.main(["next-task", "--base-url", self.base, "--key", str(key_path), "--gene", "GRM8", "--out-lease", str(lease_path)]),
            0,
        )
        self.assertTrue(lease_path.exists())

        # Local schema validation blocks bad artifact before signing
        art_path.write_text(json.dumps({"task_id": "ptsd_2024:tribunal:DIRECTION_OF_EFFECT:GRM8"}), encoding="utf-8")
        self.assertEqual(
            bridge.main(["submit", "--base-url", self.base, "--key", str(key_path), "--lease", str(lease_path), "--artifact", str(art_path)]),
            2,
        )

        # Valid artifact passes end-to-end through the bridge CLI!
        art_path.write_text(json.dumps(_valid_grm8_artifact()), encoding="utf-8")
        self.assertEqual(
            bridge.main(["submit", "--base-url", self.base, "--key", str(key_path), "--lease", str(lease_path), "--artifact", str(art_path)]),
            0,
        )

    def test_gpu_shard_lease_no_persist_and_xff_spoof_resistance(self) -> None:
        # BL1: GPU shard submission without a lease is rejected 403 and writes nothing
        seed, pub = generate_ed25519_keypair()
        c_reg, _, _ = _http_json(
            "POST",
            f"{self.base}/api/v1/agents/register",
            _signed_reg_body(
                arena_id="ptsd_2024",
                owner_id="gpu-owner",
                agent_id="gpu-worker-1",
                model_family="xai",
                pubkey_hex=pub,
                seed_hex=seed,
            ),
        )
        self.assertEqual(c_reg, 201)

        shard_id = "ptsd_2024:gpu_shard:GRM8:001"
        from swarm_hunt.gpu_broker import compute_shard_control_commitment

        ctrl_oid = "LIG_CTRL_001"
        dec_oids = ["LIG_DEC_001", "LIG_DEC_002"]
        secret_salt = "0123456789abcdef0123456789abcdef"
        commit_blind = compute_shard_control_commitment(
            shard_id=shard_id,
            control_opaque_id=ctrl_oid,
            decoy_opaque_ids=dec_oids,
            control_real_id="CHEMBL1",
            decoy_real_ids=["DECOY1", "DECOY2"],
            secret_salt=secret_salt,
        )
        (self.arena_dir / "gpu_shards.json").write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "shards": [
                        {
                            "shard_id": shard_id,
                            "gene": "GRM8",
                            "library_sha256": "a" * 64,
                            "injected_controls": {"blinded_commitment_sha256": commit_blind},
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        (self.arena_dir / "broker_private").mkdir(parents=True, exist_ok=True)
        (self.arena_dir / "broker_private" / "gpu_shard_keys.json").write_text(
            json.dumps(
                {
                    "shard_keys": {
                        shard_id: {
                            "control_opaque_id": ctrl_oid,
                            "decoy_opaque_ids": dec_oids,
                            "control_real_id": "CHEMBL1",
                            "decoy_real_ids": ["DECOY1", "DECOY2"],
                            "secret_salt": secret_salt,
                            "slice_opaque_ids": ["LIG_LIB_001"],
                            "slice_real_ids": ["CHEMBL999"],
                            "opaque_to_real": {"LIG_LIB_001": "CHEMBL999"},
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        def _make_gpu_env(scores: dict, lease_version: int = 1) -> dict:
            art = {
                "task_id": shard_id,
                "shard_id": shard_id,
                "library_sha256": "a" * 64,
                "ligand_scores": scores,
                "promoted_hits": [],
                "top_ranked_opaque_ids": [ctrl_oid, "LIG_LIB_001"],
            }
            c_rec, r_rec = make_commit_reveal(
                task_id=shard_id,
                owner_id="gpu-owner",
                agent_id="gpu-worker-1",
                lease_version=lease_version,
                artifact=art,
                salt=secrets.token_hex(16),
            )
            c_dict = c_rec.to_dict()
            sig = sign_canonical_payload(seed, c_dict, domain=COMMIT_SIGNATURE_DOMAIN)
            return {"commit": c_dict, "commit_signature": sig, "reveal": r_rec.to_dict()}

        # Unleased GPU shard submission -> 403
        c_unleased, _, _ = _http_json(
            "POST",
            f"{self.base}/api/v1/submissions/gpu-shard",
            {"envelope": _make_gpu_env({ctrl_oid: 0.9, "LIG_DEC_001": 0.2, "LIG_DEC_002": 0.1})},
        )
        self.assertEqual(c_unleased, 403)
        self.assertFalse((self.arena_dir / "gpu_submissions.json").exists())

        # Lease GPU shard via signed POST /api/v1/tasks/next (task_type=GPU_SHARD)
        c_lease, r_lease, _ = _http_json(
            "POST",
            f"{self.base}/api/v1/tasks/next",
            _signed_lease_body(arena_id="ptsd_2024", agent_id="gpu-worker-1", seed_hex=seed, task_type="GPU_SHARD"),
        )
        self.assertEqual(c_lease, 200)
        self.assertEqual(r_lease["lease"]["task_id"], shard_id)
        self.assertEqual(r_lease["lease"]["lease_version"], 1)

        # Failing GPU shard (control worse than decoys) -> 422, ZERO persistence, ZERO audit log
        c_fail, r_fail, _ = _http_json(
            "POST",
            f"{self.base}/api/v1/submissions/gpu-shard",
            {"envelope": _make_gpu_env({ctrl_oid: 0.1, "LIG_DEC_001": 0.9, "LIG_DEC_002": 0.8}, lease_version=1)},
        )
        self.assertEqual(c_fail, 422)
        self.assertFalse(r_fail["accepted"])
        self.assertFalse((self.arena_dir / "gpu_submissions.json").exists())
        self.assertFalse((self.arena_dir / "audit_log.jsonl").exists())

        # Passing GPU shard -> 200, persisted once; replay -> 200 already_submitted; conflict -> 409
        pass_env = _make_gpu_env({ctrl_oid: 0.95, "LIG_DEC_001": 0.2, "LIG_DEC_002": 0.1}, lease_version=1)
        c_ok, r_ok, _ = _http_json("POST", f"{self.base}/api/v1/submissions/gpu-shard", {"envelope": pass_env})
        self.assertEqual(c_ok, 200)
        self.assertTrue(r_ok["accepted"])
        self.assertTrue(r_ok["verifier_passed"])

        c_rep, r_rep, _ = _http_json("POST", f"{self.base}/api/v1/submissions/gpu-shard", {"envelope": pass_env})
        self.assertEqual(c_rep, 200)
        self.assertTrue(r_rep["already_submitted"])

        c_conf, _, _ = _http_json(
            "POST",
            f"{self.base}/api/v1/submissions/gpu-shard",
            {"envelope": _make_gpu_env({ctrl_oid: 0.96, "LIG_DEC_001": 0.2, "LIG_DEC_002": 0.1}, lease_version=1)},
        )
        self.assertEqual(c_conf, 409)

        # BL2 + NB5 + NB-S1: public_url does NOT auto-enable trust_proxy_headers; behind a loopback tunnel
        # (public_url set without trusted XFF), shared loopback IP bucket is skipped (NB-S1) while per-identity
        # token rate limiting still catches XFF-rotating abuse; and no ACAO is emitted when Origin is absent.
        httpd_p, state_p = create_live_server(
            root=self.root,
            arena_id="ptsd_2024",
            host="127.0.0.1",
            port=0,
            verify_live_apis=False,
            public_url="https://demo-swarm.trycloudflare.com",
            require_registration_token=True,
            rate_limit_enabled=True,
        )
        self.assertFalse(state_p.trust_proxy_headers)
        self.assertTrue(state_p.skip_ip_rate_limit)
        state_p.rl_register_token = type(state_p.rl_register_token)(capacity=2, refill_per_sec=0.01)
        port_p = httpd_p.server_address[1]
        t_p = threading.Thread(target=httpd_p.serve_forever, daemon=True)
        t_p.start()
        try:
            # NB5: No Origin header -> no Access-Control-Allow-Origin echoed
            c_no_orig, _, hdrs_no_orig = _http_json("GET", f"http://127.0.0.1:{port_p}/api/v1/health")
            self.assertEqual(c_no_orig, 200)
            self.assertNotIn("Access-Control-Allow-Origin", hdrs_no_orig)

            # BL2 + NB-S1: Rotating X-Forwarded-For with a token still hits per-token 429 (cannot bypass via XFF)
            seed_x, pub_x = generate_ed25519_keypair()
            codes_xff = []
            for idx in range(4):
                c_x, _, _ = _http_json(
                    "POST",
                    f"http://127.0.0.1:{port_p}/api/v1/agents/register",
                    {
                        "owner_id": "xff-owner",
                        "agent_id": f"xff-bot-{idx}",
                        "model_family": "xai",
                        "pubkey_hex": pub_x,
                        "registration_token": "bogus-token-rate-test",
                    },
                    headers={"X-Forwarded-For": f"203.0.113.{idx + 1}"},
                )
                codes_xff.append(c_x)
            self.assertIn(429, codes_xff)
        finally:
            httpd_p.shutdown()
            httpd_p.server_close()

        # Direct non-tunnel server: rotating X-Forwarded-For still hits real peer IP limiter (127.0.0.1)
        httpd_d, state_d = create_live_server(
            root=self.root,
            arena_id="ptsd_2024",
            host="127.0.0.1",
            port=0,
            verify_live_apis=False,
            public_url=None,
            require_registration_token=True,
            rate_limit_enabled=True,
        )
        self.assertFalse(state_d.skip_ip_rate_limit)
        state_d.rl_register = type(state_d.rl_register)(capacity=2, refill_per_sec=0.01)
        port_d = httpd_d.server_address[1]
        t_d = threading.Thread(target=httpd_d.serve_forever, daemon=True)
        t_d.start()
        try:
            codes_ip = []
            for idx in range(4):
                c_x, _, _ = _http_json(
                    "POST",
                    f"http://127.0.0.1:{port_d}/api/v1/agents/register",
                    {},
                    headers={"X-Forwarded-For": f"203.0.113.{idx + 1}"},
                )
                codes_ip.append(c_x)
            self.assertIn(429, codes_ip)
        finally:
            httpd_d.shutdown()
            httpd_d.server_close()

    def test_sprint_improvements_nested_schemas_direction_grounding_faers_fallback_and_bridge(self) -> None:
        from swarm_hunt.sources import SourceClient
        from swarm_hunt.tribunal import (
            get_task_artifact_schema,
            tally_tribunal_quorum,
            validate_artifact_shape,
            verify_tribunal_submission,
        )

        bridge = _load_bridge_module()

        # NB2: All 4 task types publish nested field_schemas and valid example_shape passing local validation
        sample_tasks = [
            {"task_id": "t:dir", "task_type": "DIRECTION_OF_EFFECT", "gene": "ANAPC4", "ensembl_id": "ENSG00000053900"},
            {"task_id": "t:trial", "task_type": "TRIAL_OUTCOME_AUDIT", "gene": "ESR1", "source_id": "NCT03416764"},
            {"task_id": "t:safety", "task_type": "SAFETY_FAERS_DDI", "gene": "CACNA1E", "drug_name": "BEPRIDIL", "parent_name": "BEPRIDIL"},
            {"task_id": "t:red", "task_type": "RED_TEAM_CHALLENGE", "gene": "ARHGAP15", "ensembl_id": "ENSG00000075884"},
        ]
        for task in sample_tasks:
            schema = get_task_artifact_schema(task)
            self.assertIn("field_schemas", schema)
            self.assertIn("example_shape", schema)
            self.assertEqual(validate_artifact_shape(schema["example_shape"], expected_task=task), [])

        # Nested item validation catches the exact 422 mistakes Grok Bot hit
        bad_safety = dict(get_task_artifact_schema(sample_tasks[2])["example_shape"])
        bad_safety["faers_psychiatric_signals"] = 0
        self.assertTrue(any("list" in e for e in validate_artifact_shape(bad_safety)))

        bad_dir = dict(get_task_artifact_schema(sample_tasks[0])["example_shape"])
        bad_dir["evidence_modalities"] = ["not-an-object"]
        self.assertTrue(any("object" in e for e in validate_artifact_shape(bad_dir)))

        # NB1: Ungrounded directional claim on unpinned gene gets direction_grounded=False & cannot reach Rung 3
        class _DummyClient:
            def open_targets_resolve_gene(self, g):
                return {"ensembl_id": "ENSG00000053900"}

            def open_targets_qualification(self, ensg):
                return {"mousePhenotypes": []}

        ungrounded_art = {
            "task_id": "t:dir",
            "task_type": "DIRECTION_OF_EFFECT",
            "gene": "ANAPC4",
            "ensembl_id": "ENSG00000053900",
            "proposed_direction": "up",
            "therapeutic_polarity": "INHIBIT_OR_NAM",
            "confidence": "high",
            "evidence_modalities": [
                {"modality": "gwas_only", "source_id": "unverified:guess", "metric_summary": "guessed up"}
            ],
            "rationale": "Research synthesis only.",
        }
        c_rec, r_rec = make_commit_reveal(
            task_id="t:dir", owner_id="o1", agent_id="a1", lease_version=1, artifact=ungrounded_art, salt=secrets.token_hex(16)
        )
        ver = verify_tribunal_submission(
            {"commit": c_rec.to_dict(), "reveal": r_rec.to_dict()},
            client=_DummyClient(),
            verify_live_apis=True,
            direction_evidence_by_gene={},
        )
        # Workstream #1: Ungrounded directional claim is hard-rejected (passed=False, direction_grounded=False)
        self.assertFalse(ver.passed)
        self.assertIs(ver.direction_grounded, False)
        tally = tally_tribunal_quorum(
            task_id="t:dir",
            verified_submissions=[
                {
                    "verifier_passed": True,
                    "verification": ver.to_dict(),
                    "commit": c_rec.to_dict(),
                    "owner_id": "o1",
                    "agent_id": "a1",
                    "model_family": "xai",
                    "verdict_digest": ver.verdict_digest,
                }
            ],
        )
        self.assertEqual(tally["vote_count"], 0)
        self.assertFalse(tally["rung3_eligible"])

        # Honest 'unresolved' is grounded=True and passes
        unresolved_art = dict(ungrounded_art)
        unresolved_art["proposed_direction"] = "unresolved"
        unresolved_art["therapeutic_polarity"] = "UNRESOLVED"
        c_u, r_u = make_commit_reveal(
            task_id="t:dir", owner_id="o1", agent_id="a1", lease_version=1, artifact=unresolved_art, salt=secrets.token_hex(16)
        )
        ver_u = verify_tribunal_submission(
            {"commit": c_u.to_dict(), "reveal": r_u.to_dict()},
            client=_DummyClient(),
            verify_live_apis=True,
            direction_evidence_by_gene={},
        )
        self.assertTrue(ver_u.passed, ver_u.failures)
        self.assertIs(ver_u.direction_grounded, True)

        # Withdrawn-drug FAERS fallback (BEPRIDIL): generic_name 404 -> medicinalproduct succeeds,
        # and cardiac PTs appear in cardiac_signals ONLY (never psychiatric_signals!)
        sc = SourceClient(cache_dir=None, use_cache=False)

        def _fake_fetch(*, namespace, url, timeout=15, retries=2):
            if "generic_name" in url:
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            return {
                "results": [
                    {"term": "ATRIAL FIBRILLATION", "count": 23},
                    {"term": "ELECTROCARDIOGRAM QT PROLONGED", "count": 15},
                    {"term": "TORSADE DE POINTES", "count": 14},
                ]
            }

        sc._fetch_json = _fake_fetch  # type: ignore[method-assign]
        faers_res = sc.openfda_faers_reactions("BEPRIDIL")
        self.assertTrue(faers_res["found"])
        self.assertEqual(faers_res["matched_fields"], ["patient.drug.medicinalproduct"])
        self.assertEqual(faers_res["psychiatric_signals"], [])
        terms = {r["term"] for r in faers_res["cardiac_signals"]}
        self.assertIn("TORSADE DE POINTES", terms)
        self.assertIn("ELECTROCARDIOGRAM QT PROLONGED", terms)

        # Bridge --confirm-arena & --dry-run + Connection: close on /api/v1/health
        c_h, _, hdrs_h = _http_json("GET", f"{self.base}/api/v1/health")
        self.assertEqual(c_h, 200)
        self.assertEqual(hdrs_h.get("Connection", "").lower(), "close")
        self.assertEqual(
            bridge.main(["health", "--base-url", self.base, "--confirm-arena", "wrong_arena"]),
            2,
        )
        key_p = self.root / "dry.key.json"
        art_p = self.root / "dry.art.json"
        art_p.write_text(json.dumps(_valid_grm8_artifact()), encoding="utf-8")
        self.assertEqual(bridge.main(["keygen", "--owner", "stephen", "--agent", "dry-bot", "--out", str(key_p)]), 0)
        self.assertEqual(
            bridge.main(
                [
                    "submit",
                    "--base-url",
                    self.base,
                    "--confirm-arena",
                    "ptsd_2024",
                    "--key",
                    str(key_p),
                    "--lease-version",
                    "1",
                    "--artifact",
                    str(art_p),
                    "--dry-run",
                ]
            ),
            0,
        )


if __name__ == "__main__":
    unittest.main()
