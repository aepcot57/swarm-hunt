"""RFC 8785 (JCS) deterministic JSON canonicalization and commit-reveal hashing."""

from __future__ import annotations

from decimal import Decimal
import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any


class CanonicalizationError(ValueError):
    """Raised when an object cannot be safely canonicalized."""


# IEEE-754 double exact integer range (RFC 8785 / ECMAScript Number.MAX_SAFE_INTEGER)
MAX_SAFE_JCS_INT = (1 << 53) - 1


def _reject_json_constant(token: str) -> Any:
    raise CanonicalizationError(f"Non-standard JSON constant forbidden: {token}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise CanonicalizationError(f"Duplicate JSON object key forbidden: {k!r}")
        out[k] = v
    return out


def strict_json_loads(raw: str) -> Any:
    """Parse JSON strictly, rejecting NaN/Infinity, out-of-range ints, and duplicate object keys."""
    parsed = json.loads(
        raw,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )
    _validate_json_value(parsed)
    return parsed


def _validate_json_value(obj: Any) -> None:
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, int):
        if obj < -MAX_SAFE_JCS_INT or obj > MAX_SAFE_JCS_INT:
            raise CanonicalizationError(
                f"Integer {obj} exceeds RFC 8785 safe IEEE-754 range (±{MAX_SAFE_JCS_INT})."
            )
        return
    if isinstance(obj, str):
        try:
            obj.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise CanonicalizationError("Invalid UTF-8 string (lone surrogate) in canonical JSON.") from exc
        return
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise CanonicalizationError("NaN and Infinity are forbidden in canonical JSON.")
        return
    if isinstance(obj, list):
        for item in obj:
            _validate_json_value(item)
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            if not isinstance(key, str):
                raise CanonicalizationError(f"JSON object keys must be str, got {type(key).__name__}")
            _validate_json_value(key)
            _validate_json_value(value)
        return
    raise CanonicalizationError(f"Unsupported type for canonical JSON: {type(obj).__name__}")


def _format_jcs_float(val: float) -> str:
    """Format an IEEE-754 float per RFC 8785 Section 3.2.2.3 (ECMAScript Number::toString)."""
    if math.isnan(val) or math.isinf(val):
        raise CanonicalizationError("NaN and Infinity are forbidden in canonical JSON.")
    if val == 0.0:
        # Both +0.0 and -0.0 serialize as "0" in RFC 8785.
        return "0"
    sign = "-" if val < 0 else ""
    dec = Decimal(repr(abs(val))).normalize()
    dt = dec.as_tuple()
    assert isinstance(dt.exponent, int)
    digits = "".join(str(d) for d in dt.digits)
    k = len(digits)
    n = dt.exponent + k  # abs(val) == 0.<digits> * 10^n

    if k <= n <= 21:
        return sign + digits + ("0" * (n - k))
    if 0 < n <= 21:
        return sign + digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return sign + "0." + ("0" * (-n)) + digits
    exp = n - 1
    exp_sign = "+" if exp > 0 else "-"
    mant = digits if k == 1 else f"{digits[0]}.{digits[1:]}"
    return f"{sign}{mant}e{exp_sign}{abs(exp)}"


def _serialize_jcs(obj: Any) -> str:
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, int):
        return str(obj)
    if isinstance(obj, float):
        return _format_jcs_float(obj)
    if isinstance(obj, str):
        return json.dumps(obj, ensure_ascii=False)
    if isinstance(obj, list):
        return "[" + ",".join(_serialize_jcs(item) for item in obj) + "]"
    if isinstance(obj, dict):
        # RFC 8785 Section 3.2.3: sort object keys by UTF-16 code units.
        items = sorted(obj.items(), key=lambda kv: kv[0].encode("utf-16-be"))
        return "{" + ",".join(f"{json.dumps(k, ensure_ascii=False)}:{_serialize_jcs(v)}" for k, v in items) + "}"
    raise CanonicalizationError(f"Unsupported type for canonical JSON: {type(obj).__name__}")


def canonical_json_str(obj: Any) -> str:
    """Serialize obj into deterministic RFC 8785 JCS UTF-8 JSON with no whitespace."""
    _validate_json_value(obj)
    return _serialize_jcs(obj)


def canonical_json_bytes(obj: Any) -> bytes:
    """Return UTF-8 bytes of the canonical JSON representation."""
    return canonical_json_str(obj).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    """Return lowercase 64-char SHA-256 hex digest."""
    return hashlib.sha256(data).hexdigest()


def compute_commit_hash(
    *,
    task_id: str,
    owner_id: str,
    agent_id: str,
    lease_version: int,
    artifact: Any,
    salt: str,
) -> str:
    """Compute SHA-256 commit digest over canonical envelope before reveal."""
    if not salt or len(salt) < 16:
        raise CanonicalizationError("Commit salt must be at least 16 characters.")
    envelope = {
        "agent_id": agent_id,
        "artifact": artifact,
        "lease_version": lease_version,
        "owner_id": owner_id,
        "salt": salt,
        "task_id": task_id,
    }
    return sha256_hex(canonical_json_bytes(envelope))


@dataclass(frozen=True)
class CommitRecord:
    task_id: str
    owner_id: str
    agent_id: str
    lease_version: int
    commit_sha256: str
    committed_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "owner_id": self.owner_id,
            "agent_id": self.agent_id,
            "lease_version": self.lease_version,
            "commit_sha256": self.commit_sha256,
            "committed_at_utc": self.committed_at_utc,
        }


@dataclass(frozen=True)
class RevealRecord:
    salt: str
    artifact_sha256: str
    artifact: Any

    def to_dict(self) -> dict[str, Any]:
        return {
            "salt": self.salt,
            "artifact_sha256": self.artifact_sha256,
            "artifact": self.artifact,
        }


def make_commit_reveal(
    *,
    task_id: str,
    owner_id: str,
    agent_id: str,
    lease_version: int,
    artifact: Any,
    salt: str,
    committed_at_utc: str | None = None,
) -> tuple[CommitRecord, RevealRecord]:
    """Create a sealed RFC 8785 JCS SHA-256 commit-reveal pair."""
    from datetime import datetime, timezone

    commit_sha = compute_commit_hash(
        task_id=task_id,
        owner_id=owner_id,
        agent_id=agent_id,
        lease_version=lease_version,
        artifact=artifact,
        salt=salt,
    )
    art_sha = sha256_hex(canonical_json_bytes(artifact))
    ts = committed_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return (
        CommitRecord(
            task_id=task_id,
            owner_id=owner_id,
            agent_id=agent_id,
            lease_version=lease_version,
            commit_sha256=commit_sha,
            committed_at_utc=ts,
        ),
        RevealRecord(salt=salt, artifact_sha256=art_sha, artifact=artifact),
    )


def verify_reveal(
    commit: CommitRecord,
    *,
    artifact: Any,
    salt: str,
) -> bool:
    """Verify that a revealed artifact + salt matches the sealed commit digest."""
    expected = compute_commit_hash(
        task_id=commit.task_id,
        owner_id=commit.owner_id,
        agent_id=commit.agent_id,
        lease_version=commit.lease_version,
        artifact=artifact,
        salt=salt,
    )
    return expected == commit.commit_sha256
