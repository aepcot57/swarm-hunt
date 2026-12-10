"""Unit tests for arena-agnostic crosscheck_core."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import tempfile
import unittest
from pathlib import Path

from crosscheck_core.canonical import (
    CanonicalizationError,
    CommitRecord,
    canonical_json_str,
    compute_commit_hash,
    verify_reveal,
)
from crosscheck_core.ledger import (
    HashChainedLog,
    sign_ledger_head,
    verify_chain,
    verify_ledger_head_signature,
)
from crosscheck_core.quorum import AgentVote, FloatForbiddenError, evaluate_quorum
from crosscheck_core.signing import (
    _L,
    ed25519_sign,
    ed25519_verify,
    generate_ed25519_keypair,
    key_id_from_pubkey,
    public_key_from_seed,
    sign_canonical_payload,
    verify_canonical_payload,
)


class TestCanonicalAndCommitReveal(unittest.TestCase):
    def test_canonical_key_ordering(self) -> None:
        a = canonical_json_str({"b": 1, "a": [2, {"z": True, "m": None}]})
        b = canonical_json_str({"a": [2, {"m": None, "z": True}], "b": 1})
        self.assertEqual(a, b)

    def test_rfc8785_float_and_utf16_key_order(self) -> None:
        self.assertEqual(canonical_json_str({"x": -0.0}), '{"x":0}')
        self.assertEqual(canonical_json_str({"x": 1.0}), '{"x":1}')
        self.assertEqual(canonical_json_str({"x": 4.0}), '{"x":4}')
        self.assertEqual(canonical_json_str({"x": 1e20}), '{"x":100000000000000000000}')
        self.assertEqual(canonical_json_str({"x": 1e21}), '{"x":1e+21}')
        self.assertEqual(canonical_json_str({"x": 1e-6}), '{"x":0.000001}')
        self.assertEqual(canonical_json_str({"x": 1e-7}), '{"x":1e-7}')
        # RFC 8785 Section 3.2.3: UTF-16 code unit order puts U+10000 (0xD800 0xDC00) before U+FF00 (0xFF00)
        s = canonical_json_str({"\uFF00": 2, "\U00010000": 1})
        self.assertEqual(s, '{"\U00010000":1,"\uFF00":2}')

    def test_rfc8785_official_section_3_2_2_3_and_table_3_2_3_vectors(self) -> None:
        # Official RFC 8785 Section 3.2.2.3 / Appendix B IEEE-754 serialization vectors
        float_vectors = [
            (0.0, "0"),
            (-0.0, "0"),
            (1e-6, "0.000001"),
            (1e-7, "1e-7"),
            (1e20, "100000000000000000000"),
            (1e21, "1e+21"),
            (333333333.33333329, "333333333.3333333"),
            (1e30, "1e+30"),
            (4.50, "4.5"),
            (2e-3, "0.002"),
            (0.000000000000000000000000001, "1e-27"),
            (-1e-6, "-0.000001"),
            (-1e-7, "-1e-7"),
            (5e-324, "5e-324"),
        ]
        for val, expected in float_vectors:
            self.assertEqual(canonical_json_str(val), expected, f"RFC 8785 mismatch on {val!r}")

        # Official RFC 8785 Section 3.2.3 sorting example
        obj = {
            "\u20ac": "Euro Sign",
            "\r": "Carriage Return",
            "1": "One",
            "\u0080": "Control",
            "\ufb33": "Hebrew Letter Dalet With Dagesh",
            "\U0001f600": "Emoji: Grinning Face",
            "\u00f6": "Latin Small Letter O With Diaeresis",
        }
        expected_order = (
            '{"\\r":"Carriage Return",'
            '"1":"One",'
            '"\u0080":"Control",'
            '"\u00f6":"Latin Small Letter O With Diaeresis",'
            '"\u20ac":"Euro Sign",'
            '"\U0001f600":"Emoji: Grinning Face",'
            '"\ufb33":"Hebrew Letter Dalet With Dagesh"}'
        )
        self.assertEqual(canonical_json_str(obj), expected_order)

    def test_nan_rejected(self) -> None:
        with self.assertRaises(CanonicalizationError):
            canonical_json_str({"x": float("nan")})

    def test_commit_reveal_roundtrip_and_tamper_detection(self) -> None:
        art = {"gene": "GRIA1", "drugs": ["CHEMBL1214124"]}
        salt = "0123456789abcdef0123456789abcdef"
        digest = compute_commit_hash(
            task_id="ptsd_2024:s1s3:GRIA1",
            owner_id="owner:alice",
            agent_id="agent-1",
            lease_version=1,
            artifact=art,
            salt=salt,
        )
        rec = CommitRecord(
            task_id="ptsd_2024:s1s3:GRIA1",
            owner_id="owner:alice",
            agent_id="agent-1",
            lease_version=1,
            commit_sha256=digest,
            committed_at_utc="2026-12-08T00:00:00Z",
        )
        self.assertTrue(verify_reveal(rec, artifact=art, salt=salt))
        self.assertFalse(verify_reveal(rec, artifact={"gene": "GRIA2", "drugs": []}, salt=salt))


class TestQuorumEngine(unittest.TestCase):
    def test_float_weight_rejected(self) -> None:
        vote = AgentVote(
            owner_id="owner:a",
            agent_id="a1",
            model_lineage="gemini",
            answer_digest="abc",
            raw_weight_milli=0.4,  # type: ignore[arg-type]
        )
        with self.assertRaises(FloatForbiddenError):
            evaluate_quorum([vote])

    def test_house_only_cannot_grant_rung3(self) -> None:
        # Ten bots from Stephen count as one owner and cannot self-confirm Rung 3
        votes = [
            AgentVote("house:stephen", "bot1", "llama", "dig1", 400, is_house=True, is_solver=True),
            AgentVote("house:stephen", "bot2", "qwen", "dig1", 400, is_house=True),
            AgentVote("house:stephen", "bot3", "gemini", "dig1", 400, is_house=True),
        ]
        dec = evaluate_quorum(votes)
        self.assertEqual(dec.status, "HOUSE_ONLY_ESTIMATE")
        self.assertEqual(dec.distinct_owners, 1)
        self.assertEqual(dec.effective_weight_milli, 200)  # capped at 200 house milli
        self.assertFalse(dec.rung3_eligible)

    def test_three_independent_owners_two_lineages_passes_rung3(self) -> None:
        votes = [
            AgentVote("house:stephen", "bot1", "llama", "dig1", 400, is_house=True, is_solver=True),
            AgentVote("owner:bob", "b1", "claude", "dig1", 400),
            AgentVote("owner:carol", "c1", "gemini", "dig1", 400),
        ]
        dec = evaluate_quorum(votes)
        self.assertEqual(dec.status, "QUORUM_ACCEPTED")
        self.assertTrue(dec.rung3_eligible)
        self.assertEqual(dec.outside_checkers, 2)
        self.assertGreaterEqual(dec.distinct_lineages, 2)
        self.assertGreaterEqual(dec.effective_weight_milli, 750)

    def test_single_lineage_blocked_from_rung3(self) -> None:
        votes = [
            AgentVote("owner:a", "a1", "llama", "dig1", 400, is_solver=True),
            AgentVote("owner:b", "b1", "llama", "dig1", 400),
            AgentVote("owner:c", "c1", "llama", "dig1", 400),
        ]
        dec = evaluate_quorum(votes)
        self.assertEqual(dec.status, "INSUFFICIENT_INDEPENDENCE")
        self.assertFalse(dec.rung3_eligible)

    def test_strict_lineage_cap_prevents_dominant_family_takeover(self) -> None:
        # 2 claude (800) + 1 gemini (400): post-clip claude must be <= 55% of w_eff (20 * W_L <= 11 * W_eff)
        votes = [
            AgentVote("owner:a", "a1", "claude", "dig1", 400, is_solver=True),
            AgentVote("owner:b", "b1", "claude", "dig1", 400),
            AgentVote("owner:c", "c1", "gemini", "dig1", 400),
        ]
        dec = evaluate_quorum(votes)
        # claude capped to floor(11 * 400 / 9) = 488 (244 + 244), gemini = 400 -> w_eff = 888
        self.assertEqual(dec.effective_weight_milli, 888)
        self.assertLessEqual(20 * 488, 11 * dec.effective_weight_milli)

        # Attack: 3 claude (1200) + tiny 10-milli gemini agree on bad digest vs 200-milli llama dissent
        attack_votes = [
            AgentVote("owner:a", "a1", "claude", "dig_bad", 400, is_solver=True),
            AgentVote("owner:b", "b1", "claude", "dig_bad", 400),
            AgentVote("owner:c", "c1", "claude", "dig_bad", 400),
            AgentVote("owner:d", "d1", "gemini", "dig_bad", 10, is_probation=True),
            AgentVote("owner:e", "e1", "llama", "dig_good", 200),
        ]
        dec_attack = evaluate_quorum(attack_votes)
        self.assertEqual(dec_attack.status, "NO_QUORUM")
        self.assertFalse(dec_attack.rung3_eligible)

    def test_zero_weight_and_low_weight_edge_cases(self) -> None:
        # Zero-weight non-house votes must be NO_QUORUM, never HOUSE_ONLY_ESTIMATE
        dec_zero = evaluate_quorum(
            [
                AgentVote("owner:a", "a1", "claude", "dig1", 0, is_solver=True),
                AgentVote("owner:b", "b1", "gemini", "dig1", 0),
                AgentVote("owner:c", "c1", "llama", "dig1", 0),
            ]
        )
        self.assertEqual(dec_zero.status, "NO_QUORUM")
        self.assertFalse(dec_zero.rung3_eligible)

        # Single owner below min_effective_weight (400 < 750) must be NO_QUORUM
        dec_one = evaluate_quorum([AgentVote("owner:a", "a1", "claude", "dig1", 400, is_solver=True)])
        self.assertEqual(dec_one.status, "NO_QUORUM")

        # Zero-weight sockpuppet cannot supply a second model lineage for Rung 3
        dec_sock = evaluate_quorum(
            [
                AgentVote("owner:a", "a1", "claude", "dig1", 400, is_solver=True),
                AgentVote("owner:b", "b1", "claude", "dig1", 400),
                AgentVote("owner:c", "c1", "gemini", "dig1", 0),
            ]
        )
        self.assertFalse(dec_sock.rung3_eligible)

        # Out-of-range first vote consumes the owner's slot
        dec_retry = evaluate_quorum(
            [
                AgentVote("owner:a", "a1", "claude", "dig1", 1500),
                AgentVote("owner:a", "a2", "claude", "dig1", 400),
            ]
        )
        self.assertEqual(dec_retry.status, "NO_QUORUM")
        self.assertEqual(dec_retry.effective_weight_milli, 0)


class TestHashChainedLog(unittest.TestCase):
    def test_append_and_detect_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "audit.jsonl"
            log = HashChainedLog(p)
            log.append(
                event_type="TEST_1",
                arena_id="ptsd_2024",
                task_id="t1",
                payload={"x": 1},
                summary={"ok": True},
            )
            log.append(
                event_type="TEST_2",
                arena_id="ptsd_2024",
                task_id="t2",
                payload={"x": 2},
                summary={"ok": True},
            )
            entries = log.read_entries()
            ok, _ = verify_chain(entries)
            self.assertTrue(ok)
            self.assertEqual(len(entries), 2)

            # Tamper with line 1
            text = p.read_text(encoding="utf-8").replace('"TEST_1"', '"EVIL_1"')
            p.write_text(text, encoding="utf-8")
            ok_after, _ = verify_chain(log.read_entries())
            self.assertFalse(ok_after)

    def test_concurrent_appends_and_corrupted_line_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "concurrent.jsonl"
            log = HashChainedLog(p)

            def _worker(i: int) -> None:
                log.append(
                    event_type="CONCURRENT",
                    arena_id="ptsd_2024",
                    task_id=f"t{i}",
                    payload={"idx": i},
                    summary={"idx": i},
                )

            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(_worker, range(8)))

            entries = log.read_entries()
            self.assertEqual(len(entries), 8)
            ok, msg = verify_chain(entries)
            self.assertTrue(ok, msg)

            p.write_text("not-valid-json\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                log.read_entries()


class TestRFC8032Ed25519Signing(unittest.TestCase):
    def test_official_rfc8032_section_7_1_test_vectors(self) -> None:
        # Official RFC 8032 Section 7.1 TEST 1, TEST 2, TEST 3
        vectors = [
            (
                "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
                "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
                b"",
                "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
                "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
            ),
            (
                "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
                "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
                b"\x72",
                "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
                "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
            ),
            (
                "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
                "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
                b"\xaf\x82",
                "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
                "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
            ),
        ]
        for seed_hex, expected_pub, msg, expected_sig in vectors:
            pub = public_key_from_seed(seed_hex)
            self.assertEqual(pub, expected_pub)
            sig = ed25519_sign(seed_hex, msg)
            self.assertEqual(sig, expected_sig)
            self.assertTrue(ed25519_verify(pub, msg, sig))
            # Tampering message or signature must fail
            self.assertFalse(ed25519_verify(pub, msg + b"\x00", sig))
            bad_sig = ("00" if not sig.startswith("00") else "ff") + sig[2:]
            self.assertFalse(ed25519_verify(pub, msg, bad_sig))

    def test_malleability_non_canonical_s_and_ledger_head_signing(self) -> None:
        seed, pub = generate_ed25519_keypair()
        self.assertEqual(len(key_id_from_pubkey(pub)), 16)
        payload = {"task_id": "ptsd_2024:dir:GRM8", "verdict": "ACTIVATE_OR_PAM"}
        signed = sign_canonical_payload(seed, payload, domain="swarm-hunt:commit:v1")
        self.assertTrue(
            verify_canonical_payload(pub, payload, signed["signature_hex"], domain="swarm-hunt:commit:v1")
        )
        # Domain separation prevents cross-domain signature replay
        self.assertFalse(
            verify_canonical_payload(pub, payload, signed["signature_hex"], domain="swarm-hunt:ledger-head:v1")
        )
        # Non-canonical S >= L must be rejected (malleability defense)
        sig_bytes = bytearray.fromhex(signed["signature_hex"])
        s_val = int.from_bytes(sig_bytes[32:], "little") + _L
        if s_val < (1 << 256):
            sig_bytes[32:] = s_val.to_bytes(32, "little")
            self.assertFalse(
                verify_canonical_payload(pub, payload, bytes(sig_bytes).hex(), domain="swarm-hunt:commit:v1")
            )

        # Ledger head signature roundtrip + tamper detection
        with tempfile.TemporaryDirectory() as tmp:
            log = HashChainedLog(Path(tmp) / "audit.jsonl")
            log.append(event_type="E1", arena_id="ptsd_2024", task_id="t1", payload={"a": 1}, summary={"ok": True})
            entries = log.read_entries()
            head_doc = sign_ledger_head(entries, arena_id="ptsd_2024", seed_hex=seed)
            ok, msg = verify_ledger_head_signature(entries, head_doc, expected_pubkey_hex=pub)
            self.assertTrue(ok, msg)
            # Appending a new entry invalidates old signed head checkpoint
            log.append(event_type="E2", arena_id="ptsd_2024", task_id="t2", payload={"a": 2}, summary={"ok": True})
            ok2, _ = verify_ledger_head_signature(log.read_entries(), head_doc, expected_pubkey_hex=pub)
            self.assertFalse(ok2)


if __name__ == "__main__":
    unittest.main()
