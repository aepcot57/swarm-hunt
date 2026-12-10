"""Append-only SHA-256 hash-chained audit ledger."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
import secrets
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

from .canonical import canonical_json_bytes, sha256_hex
from .signing import sign_canonical_payload, verify_canonical_payload

GENESIS_HASH = "0" * 64
LEDGER_HEAD_SIGNATURE_DOMAIN = "swarm-hunt:ledger-head:v1"
_PROCESS_LOCKS: dict[Path, threading.Lock] = {}
_PROCESS_LOCKS_GUARD = threading.Lock()


def _get_thread_lock(path: Path) -> threading.Lock:
    resolved = path.resolve()
    with _PROCESS_LOCKS_GUARD:
        lock = _PROCESS_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _PROCESS_LOCKS[resolved] = lock
        return lock


@contextmanager
def _exclusive_file_lock(lock_path: Path) -> Iterator[None]:
    """Acquire an in-process + OS file lock (msvcrt on Windows, fcntl on POSIX)."""
    tlock = _get_thread_lock(lock_path)
    with tlock:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+b") as lfh:
            if os.name == "nt":
                import msvcrt

                lfh.seek(0)
                if lfh.tell() == 0 and lock_path.stat().st_size == 0:
                    lfh.write(b"\0")
                    lfh.flush()
                lfh.seek(0)
                msvcrt.locking(lfh.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    lfh.seek(0)
                    msvcrt.locking(lfh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


# Public alias so sibling engines share the same in-process + OS file locking
exclusive_file_lock = _exclusive_file_lock


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> Path:
    """Write text to a sibling temp file, fsync, and atomically replace target path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        with tmp_path.open("w", encoding=encoding) as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        # Retry briefly on Windows in case a concurrent static-server reader momentarily holds the target open
        for attempt in range(5):
            try:
                os.replace(tmp_path, path)
                return path
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.03 * (attempt + 1))
        return path
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def atomic_write_json(
    path: Path,
    payload: Any,
    *,
    indent: int | None = 2,
    compact: bool = False,
) -> Path:
    """Atomically write JSON to disk with fsync + os.replace."""
    if compact:
        serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    else:
        serialized = json.dumps(payload, indent=indent, ensure_ascii=False) + "\n"
    return atomic_write_text(path, serialized, encoding="utf-8")


@dataclass(frozen=True)
class LedgerEntry:
    seq: int
    timestamp_utc: str
    event_type: str
    arena_id: str
    task_id: str
    payload_sha256: str
    prev_entry_sha256: str
    entry_sha256: str
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_entry_hash(
    *,
    seq: int,
    timestamp_utc: str,
    event_type: str,
    arena_id: str,
    task_id: str,
    payload_sha256: str,
    prev_entry_sha256: str,
    summary: dict[str, Any],
) -> str:
    body = {
        "arena_id": arena_id,
        "event_type": event_type,
        "payload_sha256": payload_sha256,
        "prev_entry_sha256": prev_entry_sha256,
        "seq": seq,
        "summary": summary,
        "task_id": task_id,
        "timestamp_utc": timestamp_utc,
    }
    return sha256_hex(canonical_json_bytes(body))


def verify_chain(entries: Iterable[LedgerEntry]) -> tuple[bool, str]:
    """Verify hash-chain continuity and integrity across all entries."""
    prev_hash = GENESIS_HASH
    expected_seq = 0
    for entry in entries:
        if entry.seq != expected_seq:
            return False, f"Sequence mismatch at seq={entry.seq}, expected {expected_seq}"
        if entry.prev_entry_sha256 != prev_hash:
            return False, f"Broken prev_entry_sha256 link at seq={entry.seq}"
        recomputed = _compute_entry_hash(
            seq=entry.seq,
            timestamp_utc=entry.timestamp_utc,
            event_type=entry.event_type,
            arena_id=entry.arena_id,
            task_id=entry.task_id,
            payload_sha256=entry.payload_sha256,
            prev_entry_sha256=entry.prev_entry_sha256,
            summary=entry.summary,
        )
        if recomputed != entry.entry_sha256:
            return False, f"Tampered entry_sha256 at seq={entry.seq}"
        prev_hash = entry.entry_sha256
        expected_seq += 1
    return True, f"Verified {expected_seq} ledger entries."


class HashChainedLog:
    """JSONL-backed append-only audit log."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def read_entries(self) -> list[LedgerEntry]:
        if not self.path.exists():
            return []
        entries: list[LedgerEntry] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                    if not isinstance(raw, dict):
                        raise ValueError("ledger entry must be a JSON object")
                    entries.append(LedgerEntry(**raw))
                except Exception as exc:
                    raise ValueError(f"Corrupted ledger entry at line {lineno}: {exc}") from exc
        return entries

    def append(
        self,
        *,
        event_type: str,
        arena_id: str,
        task_id: str,
        payload: Any,
        summary: dict[str, Any],
        timestamp_utc: str | None = None,
    ) -> LedgerEntry:
        lock_path = self.path.with_name(self.path.name + ".lock")
        with _exclusive_file_lock(lock_path):
            existing = self.read_entries()
            ok, msg = verify_chain(existing)
            if not ok:
                raise ValueError(f"Cannot append to corrupted ledger: {msg}")
            seq = len(existing)
            prev_hash = existing[-1].entry_sha256 if existing else GENESIS_HASH
            ts = timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            payload_sha = sha256_hex(canonical_json_bytes(payload))
            entry_sha = _compute_entry_hash(
                seq=seq,
                timestamp_utc=ts,
                event_type=event_type,
                arena_id=arena_id,
                task_id=task_id,
                payload_sha256=payload_sha,
                prev_entry_sha256=prev_hash,
                summary=summary,
            )
            entry = LedgerEntry(
                seq=seq,
                timestamp_utc=ts,
                event_type=event_type,
                arena_id=arena_id,
                task_id=task_id,
                payload_sha256=payload_sha,
                prev_entry_sha256=prev_hash,
                entry_sha256=entry_sha,
                summary=summary,
            )
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry.to_dict(), sort_keys=True, separators=(",", ":")) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            return entry


def sign_ledger_head(
    entries: list[LedgerEntry],
    *,
    arena_id: str,
    seed_hex: str,
    signed_at_utc: str | None = None,
) -> dict[str, Any]:
    """Create a domain-separated Ed25519 signature over the current hash-chained audit ledger head."""
    ok, msg = verify_chain(entries)
    if not ok:
        raise ValueError(f"Refusing to sign invalid audit ledger: {msg}")
    head = entries[-1] if entries else None
    checkpoint = {
        "arena_id": arena_id,
        "entries": len(entries),
        "head_seq": head.seq if head is not None else -1,
        "head_entry_sha256": head.entry_sha256 if head is not None else GENESIS_HASH,
        "signed_at_utc": signed_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    sig_block = sign_canonical_payload(seed_hex, checkpoint, domain=LEDGER_HEAD_SIGNATURE_DOMAIN)
    return {
        "schema_version": "1.0",
        "checkpoint": checkpoint,
        "signature": sig_block,
        "anchor_note": (
            "Ed25519 signature binds this ledger head to the signer's public key. "
            "External public timestamping / transparency-log anchoring remains an orthogonal deployment step."
        ),
    }


def verify_ledger_head_signature(
    entries: list[LedgerEntry],
    signed_head_doc: dict[str, Any],
    *,
    expected_pubkey_hex: str | None = None,
) -> tuple[bool, str]:
    """Verify both hash-chain integrity and the Ed25519 signature over the ledger head checkpoint."""
    ok, msg = verify_chain(entries)
    if not ok:
        return False, f"Audit chain invalid: {msg}"
    cp = signed_head_doc.get("checkpoint") or {}
    sig = signed_head_doc.get("signature") or {}
    pub = str(sig.get("pubkey_hex") or "")
    sig_hex = str(sig.get("signature_hex") or "")
    if expected_pubkey_hex and pub.lower() != expected_pubkey_hex.lower():
        return False, "Ledger head signer pubkey does not match expected public key"
    head = entries[-1] if entries else None
    actual_head_sha = head.entry_sha256 if head is not None else GENESIS_HASH
    actual_seq = head.seq if head is not None else -1
    if int(cp.get("entries", -1)) != len(entries) or int(cp.get("head_seq", -2)) != actual_seq:
        return False, "Signed checkpoint entry count / sequence does not match current ledger"
    if str(cp.get("head_entry_sha256") or "") != actual_head_sha:
        return False, "Signed checkpoint head_entry_sha256 does not match current ledger head"
    if not verify_canonical_payload(pub, cp, sig_hex, domain=LEDGER_HEAD_SIGNATURE_DOMAIN):
        return False, "Ed25519 signature verification failed on ledger head checkpoint"
    return True, f"Valid Ed25519 ledger-head signature (key_id={sig.get('key_id')}, entries={len(entries)})"


def refresh_ledger_head_signature_if_present(arena_dir: Path, *, arena_id: str | None = None) -> bool:
    """Re-sign audit_log_head_signature.json if broker_private/house_ed25519.key.json is present."""
    priv_path = arena_dir / "broker_private" / "house_ed25519.key.json"
    log_path = arena_dir / "audit_log.jsonl"
    if not priv_path.exists() or not log_path.exists():
        return False
    try:
        seed_hex = str(json.loads(priv_path.read_text(encoding="utf-8")).get("seed_hex") or "").strip()
        if not seed_hex:
            return False
        log = HashChainedLog(log_path)
        entries = log.read_entries()
        signed = sign_ledger_head(entries, arena_id=arena_id or arena_dir.name, seed_hex=seed_hex)
        atomic_write_json(arena_dir / "audit_log_head_signature.json", signed, indent=2)
        return True
    except Exception:
        return False
