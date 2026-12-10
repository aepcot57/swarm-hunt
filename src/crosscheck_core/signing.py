"""Pure-Python zero-dependency RFC 8032 Ed25519 cryptographic signing & verification.

Implements exact RFC 8032 Section 5.1 (Ed25519 over Edwards25519 / SHA-512) using only the
Python standard library (`hashlib`, `secrets`, big-integer modular arithmetic), verified against
official RFC 8032 Section 7.1 test vectors.

Used to bind commit-reveal envelopes, registered agent identities, GPU shard submissions,
and audit-ledger head checkpoints to cryptographic Ed25519 public keys with domain separation.
"""

from __future__ import annotations

import hashlib
import secrets
from typing import Any

try:
    from .canonical import canonical_json_bytes, sha256_hex
except ImportError:  # Standalone flat-directory mode (e.g., RunPod/Colab worker)
    from canonical import canonical_json_bytes, sha256_hex  # type: ignore[no-redef]

# RFC 8032 Section 5.1 Edwards25519 domain parameters
_P = (1 << 255) - 19
_L = (1 << 252) + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)  # sqrt(-1) mod p

_BY = (4 * pow(5, _P - 2, _P)) % _P


def _recover_x(y: int, sign: int) -> int | None:
    if y >= _P:
        return None
    x2 = ((y * y - 1) * pow((_D * y * y + 1) % _P, _P - 2, _P)) % _P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = (x * _I) % _P
    if (x * x - x2) % _P != 0:
        return None
    if (x & 1) != sign:
        x = _P - x
    return x


_BX = _recover_x(_BY, 0)
assert _BX is not None
_BASE = (_BX, _BY, 1, (_BX * _BY) % _P)
_NEUTRAL = (0, 1, 1, 0)


def _point_add(p: tuple[int, int, int, int], q: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Extended homogeneous coordinate addition on Edwards25519 (RFC 8032 Section 5.1.4)."""
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (t1 * 2 * _D * t2) % _P
    d = (z1 * 2 * z2) % _P
    e = (b - a) % _P
    f = (d - c) % _P
    g = (d + c) % _P
    h = (b + a) % _P
    return ((e * f) % _P, (g * h) % _P, (f * g) % _P, (e * h) % _P)


def _point_mul(s: int, p: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    q = _NEUTRAL
    addend = p
    k = s
    while k > 0:
        if k & 1:
            q = _point_add(q, addend)
        addend = _point_add(addend, addend)
        k >>= 1
    return q


def _point_equal(p: tuple[int, int, int, int], q: tuple[int, int, int, int]) -> bool:
    if (p[0] * q[2] - q[0] * p[2]) % _P != 0:
        return False
    if (p[1] * q[2] - q[1] * p[2]) % _P != 0:
        return False
    return True


def _point_compress(p: tuple[int, int, int, int]) -> bytes:
    zinv = pow(p[2], _P - 2, _P)
    x = (p[0] * zinv) % _P
    y = (p[1] * zinv) % _P
    return int.to_bytes(y | ((x & 1) << 255), 32, "little")


def _point_decompress(data: bytes) -> tuple[int, int, int, int] | None:
    if len(data) != 32:
        return None
    y = int.from_bytes(data, "little")
    sign = y >> 255
    y &= (1 << 255) - 1
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, (x * y) % _P)


def _is_small_order_point(pt: tuple[int, int, int, int]) -> bool:
    """Return True if pt is the identity or any small-order torsion point ([8]pt == NEUTRAL)."""
    return _point_equal(_point_mul(8, pt), _NEUTRAL)


def is_valid_ed25519_pubkey(pubkey_hex: str) -> bool:
    """Return True iff pubkey_hex is a canonical 32-byte non-small-order Edwards25519 point."""
    try:
        pub_bytes = bytes.fromhex(pubkey_hex)
    except ValueError:
        return False
    if len(pub_bytes) != 32:
        return False
    pt = _point_decompress(pub_bytes)
    if pt is None:
        return False
    return not _is_small_order_point(pt)


def _secret_expand(seed: bytes) -> tuple[int, bytes]:
    if len(seed) != 32:
        raise ValueError("Ed25519 private seed must be exactly 32 bytes")
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return a, h[32:]


def generate_ed25519_keypair() -> tuple[str, str]:
    """Generate a CSPRNG RFC 8032 Ed25519 keypair -> (private_seed_hex, public_key_hex)."""
    seed = secrets.token_bytes(32)
    return seed.hex(), public_key_from_seed(seed.hex())


def public_key_from_seed(seed_hex: str) -> str:
    """Derive 32-byte Ed25519 public key (64 hex chars) from a 32-byte private seed."""
    seed = bytes.fromhex(seed_hex)
    a, _ = _secret_expand(seed)
    return _point_compress(_point_mul(a, _BASE)).hex()


def key_id_from_pubkey(pubkey_hex: str) -> str:
    """Return short 16-hex-char fingerprint of an Ed25519 public key."""
    pub = bytes.fromhex(pubkey_hex)
    if len(pub) != 32:
        raise ValueError("Ed25519 public key must be exactly 32 bytes")
    return sha256_hex(pub)[:16]


def ed25519_sign(seed_hex: str, message: bytes) -> str:
    """Produce a deterministic 64-byte RFC 8032 Ed25519 signature (128 hex chars).

    Uses constant-time OpenSSL via `cryptography` when installed, falling back cleanly
    to the zero-dependency pure-Python RFC 8032 implementation.
    """
    seed = bytes.fromhex(seed_hex)
    if len(seed) != 32:
        raise ValueError("Ed25519 private seed must be exactly 32 bytes")
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        return Ed25519PrivateKey.from_private_bytes(seed).sign(message).hex()
    except ImportError:
        pass
    a, prefix = _secret_expand(seed)
    pub_bytes = _point_compress(_point_mul(a, _BASE))
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _L
    r_bytes = _point_compress(_point_mul(r, _BASE))
    h_int = int.from_bytes(hashlib.sha512(r_bytes + pub_bytes + message).digest(), "little") % _L
    s = (r + h_int * a) % _L
    return (r_bytes + int.to_bytes(s, 32, "little")).hex()


def ed25519_verify(pubkey_hex: str, message: bytes, signature_hex: str) -> bool:
    """Verify an RFC 8032 Ed25519 signature strictly (rejecting S >= L and small-order A/R)."""
    try:
        pub_bytes = bytes.fromhex(pubkey_hex)
        sig_bytes = bytes.fromhex(signature_hex)
    except ValueError:
        return False
    if len(pub_bytes) != 32 or len(sig_bytes) != 64:
        return False
    a_pt = _point_decompress(pub_bytes)
    r_pt = _point_decompress(sig_bytes[:32])
    if a_pt is None or r_pt is None:
        return False
    if _is_small_order_point(a_pt) or _is_small_order_point(r_pt):
        return False
    s = int.from_bytes(sig_bytes[32:], "little")
    if s >= _L:
        return False
    h_int = int.from_bytes(hashlib.sha512(sig_bytes[:32] + pub_bytes + message).digest(), "little") % _L
    # Cofactored check [8][S]B == [8]R + [8][k]A with small-order A and R rejected above
    lhs = _point_mul(8, _point_mul(s, _BASE))
    rhs = _point_mul(8, _point_add(r_pt, _point_mul(h_int, a_pt)))
    return _point_equal(lhs, rhs)


def _domain_message(payload: Any, domain: str) -> bytes:
    if not domain or "\x00" in domain:
        raise ValueError("Signature domain must be a non-empty string without NUL bytes")
    return domain.encode("utf-8") + b"\x00" + canonical_json_bytes(payload)


def sign_canonical_payload(seed_hex: str, payload: Any, *, domain: str) -> dict[str, str]:
    """Sign any JSON-compatible payload using RFC 8785 JCS + domain-separated Ed25519."""
    pub = public_key_from_seed(seed_hex)
    sig = ed25519_sign(seed_hex, _domain_message(payload, domain))
    return {
        "algorithm": "Ed25519-RFC8032-JCS",
        "domain": domain,
        "key_id": key_id_from_pubkey(pub),
        "pubkey_hex": pub,
        "signature_hex": sig,
    }


def verify_canonical_payload(pubkey_hex: str, payload: Any, signature_hex: str, *, domain: str) -> bool:
    """Verify a domain-separated Ed25519 signature over the RFC 8785 JCS bytes of `payload`."""
    try:
        msg = _domain_message(payload, domain)
    except Exception:
        return False
    return ed25519_verify(pubkey_hex, msg, signature_hex)
