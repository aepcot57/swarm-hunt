"""Arena-agnostic verification core for volunteer AI-agent swarms.

Stdlib-only, pure-integer quorum math (thousandths, zero floats in quorum
decisions), RFC 8785 canonical JSON hashing, commit-reveal sealing, RFC 8032
Ed25519 cryptographic signing, and append-only hash-chained audit logs.
"""

from .canonical import (
    CommitRecord,
    RevealRecord,
    canonical_json_bytes,
    canonical_json_str,
    compute_commit_hash,
    make_commit_reveal,
    sha256_hex,
    verify_reveal,
)
from .ledger import (
    LEDGER_HEAD_SIGNATURE_DOMAIN,
    HashChainedLog,
    LedgerEntry,
    atomic_write_json,
    atomic_write_text,
    exclusive_file_lock,
    sign_ledger_head,
    verify_chain,
    verify_ledger_head_signature,
)
from .prediction_ledger import (
    ALLOWED_MATURITY_STATUSES,
    ALLOWED_PREDICTION_CLASSES,
    PREDICTION_CLAIM_DOMAIN,
    PREDICTION_RESOLUTION_DOMAIN,
    PREDICTION_UNIVERSE_DOMAIN,
    evaluate_redteam_gate,
    load_prediction_ledger,
    register_prediction,
    register_prediction_universe,
    resolve_prediction,
    verify_and_score_prediction_ledger,
)
from .quorum import (
    DEFAULT_QUORUM_POLICY,
    AgentVote,
    QuorumDecision,
    QuorumPolicy,
    Rung,
    evaluate_quorum,
)
from .signing import (
    ed25519_sign,
    ed25519_verify,
    generate_ed25519_keypair,
    key_id_from_pubkey,
    public_key_from_seed,
    sign_canonical_payload,
    verify_canonical_payload,
)

__all__ = [
    "AgentVote",
    "CommitRecord",
    "DEFAULT_QUORUM_POLICY",
    "HashChainedLog",
    "LEDGER_HEAD_SIGNATURE_DOMAIN",
    "LedgerEntry",
    "QuorumDecision",
    "QuorumPolicy",
    "RevealRecord",
    "Rung",
    "atomic_write_json",
    "atomic_write_text",
    "canonical_json_bytes",
    "canonical_json_str",
    "compute_commit_hash",
    "ed25519_sign",
    "ed25519_verify",
    "evaluate_quorum",
    "exclusive_file_lock",
    "generate_ed25519_keypair",
    "key_id_from_pubkey",
    "make_commit_reveal",
    "public_key_from_seed",
    "sha256_hex",
    "sign_canonical_payload",
    "sign_ledger_head",
    "verify_canonical_payload",
    "verify_chain",
    "verify_ledger_head_signature",
    "verify_reveal",
]
