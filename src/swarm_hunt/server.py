"""Swarm Hunt Live Intake Server (Mandatory Ed25519 + Authenticated Leases + Real SSE).

Zero-dependency stdlib BoundedThreadingHTTPServer mounted by `python -m swarm_hunt serve`:
- Serves static site/ assets with no-cache headers and directory listings disabled.
- Exposes real `/api/v1/*` JSON + SSE endpoints for external agents (e.g., Grok Bot):
    GET  /api/v1/health                 — server capabilities, signing domains & live counts
    POST /api/v1/agents/register        — register external agent + token + fresh Ed25519 PoP
    POST /api/v1/tasks/next             — Ed25519-signed lease of next open task + artifact_schema
    POST /api/v1/submissions/tribunal   — Ed25519-signed commit-reveal tribunal submission (lease-checked)
    POST /api/v1/submissions/gpu-shard  — Ed25519-signed commit-reveal GPU shard submission
    GET  /api/v1/events/recent          — recent verified activity feed JSON
    GET  /api/v1/events/stream          — bounded Server-Sent Events (text/event-stream) stream

Security invariants (fail-closed):
- Registration verifies out-of-band scoped invite token BEFORE agent lookup or crypto (no
  unauthenticated enumeration), rejects small-order Ed25519 keys, and enforces fresh
  proof-of-key-ownership (`registration_signature` bound to `aud`, `iat`, `nonce`,
  `domain="swarm-hunt:register:v1"`).
- Task leasing (`POST /api/v1/tasks/next`; `GET` returns 405) requires an Ed25519-signed
  request (`domain="swarm-hunt:lease:v1"`, timestamp + nonce), persists a real expiring
  lease with `lease_version`, and returns the exact `artifact_schema`.
- Every submission verifies registered Ed25519 `commit_signature`, commit-reveal SHA-256
  digest, and active lease version before persisting. Failed/tampered submissions return
  4xx (400/403/422) without polluting arena state or burning the task for the owner.
- Bounded threads, socket timeouts (15s), per-peer rate limiting, bounded SSE clients with
  clean slow-consumer eviction, auto-enabled Host allowlist from `--public-url`, strict
  `application/json` Content-Type, strict RFC 8785 JSON parsing, and `Connection: close`
  on error responses.
"""

from __future__ import annotations

import gzip
import hashlib
import hmac
import json
import os
import queue
import re
import secrets
import threading
import time
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from crosscheck_core.canonical import (
    CanonicalizationError,
    CommitRecord,
    strict_json_loads,
    verify_reveal,
)
from crosscheck_core.ledger import (
    HashChainedLog,
    _exclusive_file_lock,
    atomic_write_json,
    refresh_ledger_head_signature_if_present,
)
from crosscheck_core.signing import (
    is_valid_ed25519_pubkey,
    key_id_from_pubkey,
    verify_canonical_payload,
)

from .canary import (
    get_pde4b_canary_schema,
    get_pde4b_canary_spec,
    is_pde4b_canary_shard_id,
    submit_pde4b_canary_envelope,
)
from .gpu_broker import GpuSubmissionConflictError, get_gpu_shard_schema, submit_gpu_shard_envelope
from .sources import SourceClient, utc_now_iso
from .tribunal import (
    COMMIT_SIGNATURE_DOMAIN,
    TASK_TYPES,
    SubmissionConflictError,
    append_agent_activity,
    get_all_task_type_schemas,
    get_task_artifact_schema,
    is_house_owner,
    sanitize_public_direction_tally,
    submit_tribunal_envelope,
    sync_site_agent_activity,
)

DEFAULT_PORT = 8787
REGISTER_SIGNATURE_DOMAIN = "swarm-hunt:register:v1"
LEASE_SIGNATURE_DOMAIN = "swarm-hunt:lease:v1"
MAX_BODY_BYTES = 1_048_576  # 1 MiB strict cap
DEFAULT_SOCKET_TIMEOUT_S = 15
DEFAULT_MAX_CONNECTIONS = 128
DEFAULT_MAX_SSE_CLIENTS = 50
DEFAULT_MAX_SSE_PER_PEER = 5
DEFAULT_LEASE_TTL_S = 1800
MAX_CLOCK_SKEW_S = 300

HEX64_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")
SAFE_ID_RE = re.compile(r"\A[A-Za-z0-9._:@-]{2,80}\Z")
SAFE_NONCE_RE = re.compile(r"\A[A-Za-z0-9._-]{16,80}\Z")
HOUSE_SEGMENT_RE = re.compile(r"(?:\A|[-_:.])house(?:\Z|[-_:.])", re.IGNORECASE)
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def is_loopback_host(host: str) -> bool:
    return host.strip().lower() in LOOPBACK_HOSTS


def _is_reserved_house_id(ident: str) -> bool:
    return is_house_owner(ident) or bool(HOUSE_SEGMENT_RE.search(ident.strip()))


def _origin_from_url(url: str) -> str | None:
    parsed = urlparse(url.strip())
    if parsed.scheme in ("http", "https") and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return None


def _token_sha256(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _chmod_private(path: Path) -> None:
    if os.name != "nt":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def build_registration_claim(
    *,
    arena_id: str,
    owner_id: str,
    agent_id: str,
    model_family: str,
    pubkey_hex: str,
    aud: str,
    iat: int,
    nonce: str,
) -> dict[str, Any]:
    """Canonical payload signed by an external agent to prove Ed25519 key possession."""
    return {
        "agent_id": agent_id,
        "arena_id": arena_id,
        "aud": aud,
        "iat": int(iat),
        "model_family": model_family,
        "nonce": nonce,
        "owner_id": owner_id,
        "pubkey_hex": pubkey_hex,
    }


def build_lease_claim(
    *,
    arena_id: str,
    agent_id: str,
    ts: int,
    nonce: str,
    task_type: str = "",
    gene: str = "",
    method: str = "POST",
    path: str = "/api/v1/tasks/next",
) -> dict[str, Any]:
    """Canonical payload signed by a registered agent to lease the next open task."""
    return {
        "agent_id": agent_id,
        "arena_id": arena_id,
        "gene": gene,
        "method": method,
        "nonce": nonce,
        "path": path,
        "task_type": task_type,
        "ts": int(ts),
    }


def mint_registration_token(
    arena_dir: Path,
    *,
    owner_id: str,
    agent_id: str | None = None,
    max_uses: int = 1,
    note: str = "",
) -> dict[str, Any]:
    """Mint an out-of-band registration token (stored SHA-256 hashed in gitignored broker_private/)."""
    owner_clean = owner_id.strip()
    if not SAFE_ID_RE.fullmatch(owner_clean):
        raise ValueError("Invalid owner_id (use 2-80 safe identifier chars)")
    if _is_reserved_house_id(owner_clean):
        raise ValueError("Cannot mint an external registration token for a reserved house owner_id")
    agent_clean: str | None = None
    if agent_id is not None and agent_id.strip():
        agent_clean = agent_id.strip()
        if not SAFE_ID_RE.fullmatch(agent_clean):
            raise ValueError("Invalid agent_id (use 2-80 safe identifier chars)")
        if _is_reserved_house_id(agent_clean):
            raise ValueError("Cannot mint an external registration token for a reserved house agent_id")
    if max_uses < 1:
        raise ValueError("max_uses must be >= 1")

    token = f"shreg_{secrets.token_urlsafe(24)}"
    tok_hash = _token_sha256(token)
    token_id = f"tok_{secrets.token_hex(6)}"
    tok_path = arena_dir / "broker_private" / "registration_tokens.json"
    tok_path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "token_id": token_id,
        "token_sha256": tok_hash,
        "owner_id": owner_clean,
        "agent_id": agent_clean,
        "max_uses": int(max_uses),
        "uses": 0,
        "revoked": False,
        "created_at_utc": utc_now_iso(),
        "note": note.strip(),
    }
    with _exclusive_file_lock(tok_path.with_suffix(tok_path.suffix + ".lock")):
        if tok_path.exists():
            doc = json.loads(tok_path.read_text(encoding="utf-8"))
        else:
            doc = {"schema_version": "1.0", "tokens": []}
        tokens = [t for t in (doc.get("tokens") or []) if isinstance(t, dict)]
        tokens.append(record)
        doc["updated_at_utc"] = utc_now_iso()
        doc["tokens"] = tokens
        atomic_write_json(tok_path, doc, indent=2)
        _chmod_private(tok_path)

    return {
        "token": token,
        "token_id": token_id,
        "owner_id": owner_clean,
        "agent_id": agent_clean,
        "max_uses": int(max_uses),
        "tokens_file": str(tok_path),
    }


def attest_owner(
    arena_dir: Path,
    *,
    owner_id: str,
    attested_model_family: str,
    vetted_by: str,
    method: str,
    allowed_pubkey_hex: str | None = None,
    note: str = "",
) -> dict[str, Any]:
    """Create or update an operator-issued owner attestation in broker_private/owner_attestations.json."""
    owner_clean = owner_id.strip()
    fam_clean = attested_model_family.strip().lower()
    vetter_clean = vetted_by.strip()
    method_clean = method.strip()
    if not SAFE_ID_RE.fullmatch(owner_clean):
        raise ValueError("Invalid owner_id (use 2-80 safe identifier chars)")
    if _is_reserved_house_id(owner_clean):
        raise ValueError("Cannot attest an external owner using a reserved house owner_id")
    if not SAFE_ID_RE.fullmatch(fam_clean):
        raise ValueError("Invalid attested_model_family (use 2-80 safe identifier chars)")
    if not vetter_clean or not method_clean:
        raise ValueError("vetted_by and method must be non-empty strings documenting out-of-band vetting")

    pub_clean: str | None = None
    if allowed_pubkey_hex is not None and allowed_pubkey_hex.strip():
        pub_clean = allowed_pubkey_hex.strip().lower()
        if not HEX64_RE.fullmatch(pub_clean) or not is_valid_ed25519_pubkey(pub_clean):
            raise ValueError("Invalid allowed_pubkey_hex (must be a valid 64-hex RFC 8032 Ed25519 pubkey)")

    att_path = arena_dir / "broker_private" / "owner_attestations.json"
    att_path.parent.mkdir(parents=True, exist_ok=True)
    att_id = f"att_{secrets.token_hex(6)}"
    now_iso = utc_now_iso()

    with _exclusive_file_lock(att_path.with_suffix(att_path.suffix + ".lock")):
        doc = json.loads(att_path.read_text(encoding="utf-8")) if att_path.exists() else {"schema_version": "1.0", "owners": []}
        owners = [o for o in (doc.get("owners") or []) if isinstance(o, dict)]
        existing = next((o for o in owners if str(o.get("owner_id") or "").strip().lower() == owner_clean.lower()), None)
        if existing is not None:
            existing.update(
                {
                    "owner_id": owner_clean,
                    "attested_model_family": fam_clean,
                    "vetted_by": vetter_clean,
                    "vetting_method": method_clean,
                    "allowed_pubkey_hex": pub_clean if pub_clean is not None else existing.get("allowed_pubkey_hex"),
                    "revoked": False,
                    "updated_at_utc": now_iso,
                    "note": note.strip(),
                }
            )
            record = dict(existing)
        else:
            record = {
                "attestation_id": att_id,
                "owner_id": owner_clean,
                "attested_model_family": fam_clean,
                "vetted_by": vetter_clean,
                "vetting_method": method_clean,
                "allowed_pubkey_hex": pub_clean,
                "promoted_weight_milli": None,
                "revoked": False,
                "attested_at_utc": now_iso,
                "note": note.strip(),
            }
            owners.append(record)
        doc["updated_at_utc"] = now_iso
        doc["owners"] = owners
        atomic_write_json(att_path, doc, indent=2)
        _chmod_private(att_path)

    audit_log = HashChainedLog(arena_dir / "audit_log.jsonl")
    audit_log.append(
        event_type="OWNER_ATTESTED",
        arena_id=arena_dir.name,
        task_id=f"{arena_dir.name}:owner:attest:{owner_clean}",
        payload={
            "attestation_id": record["attestation_id"],
            "owner_id": owner_clean,
            "attested_model_family": fam_clean,
            "vetted_by": vetter_clean,
            "vetting_method": method_clean,
            "pubkey_pinned": bool(record.get("allowed_pubkey_hex")),
        },
        summary={
            "owner_id": owner_clean,
            "attested_model_family": fam_clean,
            "vetted_by": vetter_clean,
            "method": method_clean,
        },
    )
    return {**record, "attestations_file": str(att_path)}


def promote_owner(
    arena_dir: Path,
    *,
    owner_id: str,
    weight_milli: int,
    vetted_by: str,
    reason: str = "",
) -> dict[str, Any]:
    """Explicitly promote an attested owner's voting weight (100..1000 milli) and log OWNER_PROMOTION."""
    owner_clean = owner_id.strip()
    vetter_clean = vetted_by.strip()
    if not SAFE_ID_RE.fullmatch(owner_clean):
        raise ValueError("Invalid owner_id")
    if _is_reserved_house_id(owner_clean):
        raise ValueError("Cannot promote a reserved house owner above the 200-milli House cap")
    if isinstance(weight_milli, bool) or not isinstance(weight_milli, int) or weight_milli < 100 or weight_milli > 1000:
        raise ValueError("weight_milli must be an integer between 100 and 1000")
    if not vetter_clean:
        raise ValueError("vetted_by must be non-empty")

    att_path = arena_dir / "broker_private" / "owner_attestations.json"
    if not att_path.exists():
        raise FileNotFoundError(f"No owner attestation file at {att_path}; run attest-owner first")

    now_iso = utc_now_iso()
    with _exclusive_file_lock(att_path.with_suffix(att_path.suffix + ".lock")):
        doc = json.loads(att_path.read_text(encoding="utf-8"))
        owners = [o for o in (doc.get("owners") or []) if isinstance(o, dict)]
        target = next((o for o in owners if str(o.get("owner_id") or "").strip().lower() == owner_clean.lower()), None)
        if target is None or target.get("revoked"):
            raise ValueError(f"Owner {owner_clean!r} has no active operator attestation record; run attest-owner first")
        target["promoted_weight_milli"] = int(weight_milli)
        target["promoted_by"] = vetter_clean
        target["promoted_at_utc"] = now_iso
        target["promotion_reason"] = reason.strip()
        doc["updated_at_utc"] = now_iso
        doc["owners"] = owners
        atomic_write_json(att_path, doc, indent=2)
        _chmod_private(att_path)
        attested_fam = str(target.get("attested_model_family") or "unknown")
        att_id = str(target.get("attestation_id") or "")

    # Sync promoted weight & attested model family onto matching agents in agent_registry.json
    updated_agents: list[str] = []
    reg_path = arena_dir / "agent_registry.json"
    if reg_path.exists():
        with _exclusive_file_lock(reg_path.with_suffix(reg_path.suffix + ".lock")):
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            for a in reg.get("agents") or []:
                if isinstance(a, dict) and str(a.get("owner_id") or "").strip().lower() == owner_clean.lower() and not a.get("is_house"):
                    a["quorum_weight_milli"] = int(weight_milli)
                    a["operator_promoted"] = int(weight_milli) > 100
                    a["promoted_by"] = vetter_clean
                    a["promoted_at_utc"] = now_iso
                    a["attested_model_family"] = attested_fam
                    a["owner_attestation_id"] = att_id
                    a["tier"] = "OPERATOR_PROMOTED" if int(weight_milli) > 100 else "PROBATION"
                    updated_agents.append(str(a.get("agent_id") or ""))
            reg["updated_at_utc"] = now_iso
            atomic_write_json(reg_path, reg, indent=2)

    audit_log = HashChainedLog(arena_dir / "audit_log.jsonl")
    audit_log.append(
        event_type="OWNER_PROMOTION",
        arena_id=arena_dir.name,
        task_id=f"{arena_dir.name}:owner:promote:{owner_clean}",
        payload={
            "attestation_id": att_id,
            "owner_id": owner_clean,
            "attested_model_family": attested_fam,
            "promoted_weight_milli": int(weight_milli),
            "vetted_by": vetter_clean,
            "reason": reason.strip(),
            "updated_agents": updated_agents,
        },
        summary={
            "owner_id": owner_clean,
            "promoted_weight_milli": int(weight_milli),
            "vetted_by": vetter_clean,
            "updated_agents": len(updated_agents),
        },
    )
    return {
        "owner_id": owner_clean,
        "attestation_id": att_id,
        "attested_model_family": attested_fam,
        "promoted_weight_milli": int(weight_milli),
        "vetted_by": vetter_clean,
        "reason": reason.strip(),
        "updated_agents": updated_agents,
    }


class NonceReplayCache:
    """Thread-safe bounded TTL cache preventing replay of signed nonces."""

    def __init__(self, *, ttl_s: int = MAX_CLOCK_SKEW_S * 2, max_entries: int = 10_000) -> None:
        self._ttl_s = ttl_s
        self._max_entries = max_entries
        self._lock = threading.Lock()
        self._seen: dict[str, float] = {}

    def check_and_record(self, key: str) -> bool:
        """Return True if key is fresh (and record it); False if already seen within TTL."""
        now = time.monotonic()
        with self._lock:
            if len(self._seen) >= self._max_entries:
                expired = [k for k, exp in self._seen.items() if exp <= now]
                for k in expired:
                    self._seen.pop(k, None)
                if len(self._seen) >= self._max_entries:
                    # Evict oldest 10% to keep memory bounded
                    oldest = sorted(self._seen.items(), key=lambda kv: kv[1])[: max(1, self._max_entries // 10)]
                    for k, _ in oldest:
                        self._seen.pop(k, None)
            exp = self._seen.get(key)
            if exp is not None and exp > now:
                return False
            self._seen[key] = now + self._ttl_s
            return True


class RateLimiter:
    """Thread-safe per-key token bucket rate limiter."""

    def __init__(self, *, capacity: float, refill_per_sec: float, max_buckets: int = 4096) -> None:
        self._capacity = float(capacity)
        self._refill = float(refill_per_sec)
        self._max_buckets = max_buckets
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, last_ts)

    def allow(self, key: str, cost: float = 1.0) -> tuple[bool, float]:
        now = time.monotonic()
        with self._lock:
            if len(self._buckets) >= self._max_buckets and key not in self._buckets:
                # Prune stale full buckets
                stale = [k for k, (_, ts) in self._buckets.items() if now - ts > 600.0]
                for k in stale:
                    self._buckets.pop(k, None)
                if len(self._buckets) >= self._max_buckets:
                    self._buckets.pop(next(iter(self._buckets)))
            tokens, last = self._buckets.get(key, (self._capacity, now))
            tokens = min(self._capacity, tokens + max(0.0, now - last) * self._refill)
            if tokens >= cost:
                self._buckets[key] = (tokens - cost, now)
                return True, 0.0
            wait_s = (cost - tokens) / max(self._refill, 1e-6)
            self._buckets[key] = (tokens, now)
            return False, wait_s


class SSEBroadcaster:
    """Thread-safe bounded fan-out broadcaster for live Server-Sent Events."""

    def __init__(
        self,
        *,
        max_clients: int = DEFAULT_MAX_SSE_CLIENTS,
        max_per_peer: int = DEFAULT_MAX_SSE_PER_PEER,
        queue_size: int = 64,
    ) -> None:
        self._max_clients = max_clients
        self._max_per_peer = max_per_peer
        self._queue_size = queue_size
        self._lock = threading.Lock()
        self._clients: dict[queue.Queue[str | None], str] = {}
        self._seq = 0

    def subscribe(self, peer_key: str = "local") -> queue.Queue[str | None] | None:
        with self._lock:
            if len(self._clients) >= self._max_clients:
                return None
            peer_count = sum(1 for p in self._clients.values() if p == peer_key)
            if peer_count >= self._max_per_peer:
                return None
            q: queue.Queue[str | None] = queue.Queue(maxsize=self._queue_size)
            self._clients[q] = peer_key
            return q

    def unsubscribe(self, q: queue.Queue[str | None]) -> None:
        with self._lock:
            self._clients.pop(q, None)

    def client_count(self) -> int:
        with self._lock:
            return len(self._clients)

    def next_seq(self) -> int:
        with self._lock:
            self._seq += 1
            return self._seq

    def publish(self, event_name: str, payload: dict[str, Any]) -> int:
        with self._lock:
            self._seq += 1
            seq = self._seq
            frame = f"id: {seq}\nevent: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
            dead: list[queue.Queue[str | None]] = []
            for q in list(self._clients.keys()):
                try:
                    q.put_nowait(frame)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self._clients.pop(q, None)
                # Evict slow consumer cleanly: push None sentinel so handler thread exits immediately
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass
            return seq


class BoundedThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer with a strict cap on concurrent request threads."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: Any,
        *,
        max_connections: int = DEFAULT_MAX_CONNECTIONS,
    ) -> None:
        self._conn_sem = threading.BoundedSemaphore(max_connections)
        super().__init__(server_address, RequestHandlerClass)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._conn_sem.acquire(blocking=False):
            try:
                request.sendall(
                    b"HTTP/1.1 503 Service Unavailable\r\n"
                    b"Content-Type: application/json; charset=utf-8\r\n"
                    b"Connection: close\r\n"
                    b"Content-Length: 45\r\n\r\n"
                    b'{"ok":false,"error":"Server connection cap"}\n'
                )
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._conn_sem.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._conn_sem.release()


class LiveIntakeState:
    """Shared arena state, locking, leases, rate limiting, and SSE publishing."""

    def __init__(
        self,
        *,
        root: Path,
        arena_id: str = "ptsd_2024",
        verify_live_apis: bool = True,
        cors_origin: str | None = None,
        public_url: str | None = None,
        allowed_hosts: list[str] | None = None,
        registration_token: str | None = None,
        require_registration_token: bool = False,
        require_registration_pop: bool = True,
        lease_ttl_s: int = DEFAULT_LEASE_TTL_S,
        max_sse_clients: int = DEFAULT_MAX_SSE_CLIENTS,
        max_sse_per_peer: int = DEFAULT_MAX_SSE_PER_PEER,
        sse_queue_size: int = 64,
        rate_limit_enabled: bool = True,
        trust_proxy_headers: bool = False,
        require_owner_attestation: bool = False,
    ) -> None:
        self.root = root.resolve()
        self.arena_id = arena_id
        self.arena_dir = self.root / "arenas" / arena_id
        self.site_dir = self.root / "site"
        self.verify_live_apis = verify_live_apis
        self.public_url = public_url.rstrip("/") if public_url else None
        self.registration_token = registration_token.strip() if registration_token else None
        self.require_registration_token = bool(require_registration_token or self.registration_token)
        self.require_registration_pop = bool(require_registration_pop)
        self.require_owner_attestation = bool(require_owner_attestation)
        self.lease_ttl_s = max(30, int(lease_ttl_s))
        self.rate_limit_enabled = bool(rate_limit_enabled)
        # BL2: Never auto-enable X-Forwarded-For trust from --public-url (Tailscale Funnel does not strip XFF)
        self.trust_proxy_headers = bool(trust_proxy_headers)
        # NB-S1: When behind a loopback tunnel without trusted XFF, every Funnel client appears as 127.0.0.1.
        # Skip the shared loopback IP-layer bucket and rely on per-identity buckets + 128-connection cap.
        self.skip_ip_rate_limit = bool(self.public_url) and not self.trust_proxy_headers

        origins: list[str] = []
        if cors_origin:
            for item in cors_origin.split(","):
                item = item.strip().rstrip("/")
                if item and item not in origins:
                    origins.append(item)
        elif self.public_url:
            pub_origin = _origin_from_url(self.public_url)
            if pub_origin:
                origins.append(pub_origin)
        if "*" in origins and self.is_registration_token_required():
            raise ValueError("Refusing wildcard CORS '*' when registration tokens are required")
        self.cors_origins = origins
        self.cors_origin = (
            self.cors_origins[0]
            if len(self.cors_origins) == 1
            else (",".join(self.cors_origins) if self.cors_origins else None)
        )

        # Auto-enable Host allowlist whenever public_url OR explicit allowed_hosts is provided (B2)
        hosts: set[str] = set()
        if allowed_hosts or self.public_url:
            hosts.update({"127.0.0.1", "localhost", "[::1]"})
            if allowed_hosts:
                for h in allowed_hosts:
                    h_clean = h.strip().lower()
                    if h_clean:
                        hosts.add(h_clean)
            if self.public_url:
                p = urlparse(self.public_url)
                if p.netloc:
                    hosts.add(p.netloc.lower())
                if p.hostname:
                    hosts.add(p.hostname.lower())
        self.allowed_hosts = hosts

        self.broadcaster = SSEBroadcaster(
            max_clients=max_sse_clients,
            max_per_peer=max_sse_per_peer,
            queue_size=sse_queue_size,
        )
        self.nonces = NonceReplayCache()
        self.rl_register = RateLimiter(capacity=15.0, refill_per_sec=0.5)
        self.rl_lease = RateLimiter(capacity=30.0, refill_per_sec=1.0)
        self.rl_submit = RateLimiter(capacity=30.0, refill_per_sec=1.0)
        self.rl_read = RateLimiter(capacity=120.0, refill_per_sec=10.0)
        # BL2: Per-authenticated-identity limiters (cannot be bypassed by spoofing X-Forwarded-For)
        self.rl_register_token = RateLimiter(capacity=10, refill_per_sec=0.5)
        self.rl_lease_agent = RateLimiter(capacity=20, refill_per_sec=1.0)
        self.rl_submit_agent = RateLimiter(capacity=20, refill_per_sec=1.0)
        self._write_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._file_cache: dict[Path, tuple[tuple[int, int], Any]] = {}
        self._client = SourceClient(
            cache_dir=self.root / "data" / "cache" / "api",
            use_cache=True,
        )

    @property
    def registration_audience(self) -> str:
        return self.public_url or f"arena:{self.arena_id}"

    def _read_json_cached(self, path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        st = path.stat()
        sig = (st.st_mtime_ns, st.st_size)
        with self._cache_lock:
            hit = self._file_cache.get(path)
            if hit is not None and hit[0] == sig:
                return hit[1]
        data = json.loads(path.read_text(encoding="utf-8"))
        with self._cache_lock:
            self._file_cache[path] = (sig, data)
        return data

    def _invalidate_cache(self, path: Path) -> None:
        with self._cache_lock:
            self._file_cache.pop(path, None)

    def _tokens_path(self) -> Path:
        return self.arena_dir / "broker_private" / "registration_tokens.json"

    def _owner_attestations_path(self) -> Path:
        return self.arena_dir / "broker_private" / "owner_attestations.json"

    def _leases_path(self) -> Path:
        return self.arena_dir / "active_leases.json"

    def _load_owner_attestations(self) -> dict[str, dict[str, Any]]:
        att_path = self._owner_attestations_path()
        if not att_path.exists():
            return {}
        doc = self._read_json_cached(att_path, {"owners": []})
        out: dict[str, dict[str, Any]] = {}
        for o in doc.get("owners") or []:
            if isinstance(o, dict) and o.get("owner_id"):
                out[str(o["owner_id"]).strip().lower()] = o
        return out

    def is_owner_attestation_required(self) -> bool:
        return bool(self.require_owner_attestation or self._owner_attestations_path().exists())

    def _load_minted_tokens(self) -> list[dict[str, Any]]:
        tok_path = self._tokens_path()
        if not tok_path.exists():
            return []
        doc = self._read_json_cached(tok_path, {"tokens": []})
        return [t for t in (doc.get("tokens") or []) if isinstance(t, dict)]

    def has_active_minted_tokens(self) -> bool:
        try:
            return any(
                not t.get("revoked") and int(t.get("uses", 0)) < int(t.get("max_uses", 1))
                for t in self._load_minted_tokens()
            )
        except Exception:
            return False

    def is_registration_token_required(self) -> bool:
        return bool(self.require_registration_token or self.registration_token or self._tokens_path().exists())

    def _load_registry(self) -> dict[str, Any]:
        reg_path = self.arena_dir / "agent_registry.json"
        if not reg_path.exists():
            return {"schema_version": "1.0", "agents": []}
        return self._read_json_cached(reg_path, {"schema_version": "1.0", "agents": []})

    def _find_agent(self, agent_id: str) -> dict[str, Any] | None:
        reg = self._load_registry()
        target = agent_id.strip().lower()
        for a in reg.get("agents") or []:
            if isinstance(a, dict) and str(a.get("agent_id") or "").strip().lower() == target:
                return a
        return None

    def _load_leases_doc(self) -> dict[str, Any]:
        lp = self._leases_path()
        if not lp.exists():
            return {"schema_version": "1.0", "next_version_by_task": {}, "leases": []}
        return json.loads(lp.read_text(encoding="utf-8"))

    def _save_leases_doc(self, doc: dict[str, Any]) -> None:
        lp = self._leases_path()
        doc["updated_at_utc"] = utc_now_iso()
        atomic_write_json(lp, doc, indent=2)
        self._invalidate_cache(lp)

    def health(self) -> dict[str, Any]:
        reg = self._load_registry()
        agents = [a for a in (reg.get("agents") or []) if isinstance(a, dict)]
        sub_path = self.arena_dir / "tribunal_submissions.json"
        sub_doc = self._read_json_cached(sub_path, {}) if sub_path.exists() else {}
        tallies = sub_doc.get("tallies") or {}
        gpu_sub_path = self.arena_dir / "gpu_submissions.json"
        gpu_sub_doc = self._read_json_cached(gpu_sub_path, {}) if gpu_sub_path.exists() else {}
        payload: dict[str, Any] = {
            "ok": True,
            "service": "swarm-hunt",
            "mode": "LIVE_INTAKE_ED25519",
            "arena_id": self.arena_id,
            "ed25519_required": True,
            "registration_pop_required": self.require_registration_pop,
            "registration_token_required": self.is_registration_token_required(),
            "owner_attestation_required": self.is_owner_attestation_required(),
            "registration_audience": self.registration_audience,
            "schema_endpoint": "/api/v1/schema",
            "lease_auth_required": True,
            "lease_ttl_seconds": self.lease_ttl_s,
            "register_signing_domain": REGISTER_SIGNATURE_DOMAIN,
            "lease_signing_domain": LEASE_SIGNATURE_DOMAIN,
            "commit_signing_domain": COMMIT_SIGNATURE_DOMAIN,
            "registered_agents": len(agents),
            "ed25519_registered_agents": sum(1 for a in agents if a.get("pubkey_hex")),
            "verified_submissions": int(sub_doc.get("verified_submissions", 0)),
            "tasks_at_rung3": sum(1 for t in tallies.values() if isinstance(t, dict) and t.get("rung3_eligible")),
            "gpu_verified_submissions": int(gpu_sub_doc.get("verified_submissions", 0)),
            "gpu_shards_with_submissions": int(gpu_sub_doc.get("shards_with_submissions", 0)),
            "gpu_shards_at_rung3": int(gpu_sub_doc.get("shards_at_rung3", 0)),
            "sse_clients": self.broadcaster.client_count(),
            "server_time_utc": utc_now_iso(),
        }
        if self.public_url:
            payload["public_url"] = self.public_url
        return payload

    def get_schema(self, task_type: str | None = None) -> tuple[int, dict[str, Any]]:
        """Read-only JSON-Schema-like specification for task types & direction grounding rules.

        Zero auth, zero lease, zero writes, zero activity or audit-log side effects.
        """
        if task_type is None or not task_type.strip():
            payload = get_all_task_type_schemas(arena_dir=self.arena_dir)
            schemas = dict(payload.get("schemas") or {})
            schemas["GPU_SHARD"] = get_gpu_shard_schema()
            return 200, {
                **payload,
                "task_types": list(TASK_TYPES) + ["GPU_SHARD"],
                "schemas": schemas,
            }
        tt = task_type.strip().upper()
        if tt == "GPU_SHARD":
            return 200, {"ok": True, "arena_id": self.arena_id, **get_gpu_shard_schema()}
        if tt not in TASK_TYPES:
            return 404, {
                "ok": False,
                "error": f"Unknown task_type: {task_type!r}",
                "valid_task_types": list(TASK_TYPES) + ["GPU_SHARD"],
            }
        schema = get_task_artifact_schema({"task_type": tt}, arena_dir=self.arena_dir)
        return 200, {"ok": True, "arena_id": self.arena_id, **schema}

    def _check_fresh_timestamp_and_nonce(
        self,
        *,
        scope: str,
        ts_raw: Any,
        nonce_raw: Any,
    ) -> tuple[int | None, str | None, str | None]:
        if isinstance(ts_raw, bool) or not isinstance(ts_raw, int):
            return None, None, f"Missing or non-integer timestamp ({scope})"
        now_s = int(time.time())
        if abs(now_s - ts_raw) > MAX_CLOCK_SKEW_S:
            return None, None, f"Timestamp outside allowed ±{MAX_CLOCK_SKEW_S}s skew window"
        if not isinstance(nonce_raw, str) or not SAFE_NONCE_RE.fullmatch(nonce_raw.strip()):
            return None, None, "Invalid or missing nonce (use 16-80 safe chars)"
        nonce = nonce_raw.strip()
        if not self.nonces.check_and_record(f"{scope}:{nonce}"):
            return None, None, "Replayed nonce rejected"
        return ts_raw, nonce, None

    def _verify_registration_pop(
        self,
        *,
        owner_id: str,
        agent_id: str,
        model_family: str,
        pubkey_hex: str,
        body: dict[str, Any],
    ) -> str | None:
        reg_sig = body.get("registration_signature")
        if not self.require_registration_pop and reg_sig is None:
            return None
        if isinstance(reg_sig, dict):
            sig_pub = str(reg_sig.get("pubkey_hex") or pubkey_hex).strip().lower()
            sig_hex = str(reg_sig.get("signature_hex") or "").strip()
            if sig_pub != pubkey_hex:
                return "registration_signature.pubkey_hex does not match pubkey_hex"
        elif isinstance(reg_sig, str):
            sig_hex = reg_sig.strip()
        else:
            return (
                "Missing mandatory Ed25519 proof-of-key-ownership 'registration_signature' "
                f"(sign canonical {{agent_id, arena_id, aud, iat, model_family, nonce, owner_id, pubkey_hex}} "
                f"with domain={REGISTER_SIGNATURE_DOMAIN!r})"
            )

        aud = str(body.get("aud") or "").strip().rstrip("/")
        if aud != self.registration_audience:
            return f"Invalid registration audience 'aud' (expected {self.registration_audience!r})"
        iat, nonce, fresh_err = self._check_fresh_timestamp_and_nonce(
            scope=f"reg:{pubkey_hex}",
            ts_raw=body.get("iat"),
            nonce_raw=body.get("nonce"),
        )
        if fresh_err or iat is None or nonce is None:
            return fresh_err or "Invalid registration freshness fields"

        claim = build_registration_claim(
            arena_id=self.arena_id,
            owner_id=owner_id,
            agent_id=agent_id,
            model_family=model_family,
            pubkey_hex=pubkey_hex,
            aud=aud,
            iat=iat,
            nonce=nonce,
        )
        if not verify_canonical_payload(pubkey_hex, claim, sig_hex, domain=REGISTER_SIGNATURE_DOMAIN):
            return (
                "Invalid Ed25519 proof-of-key-ownership 'registration_signature' over canonical "
                f"registration claim (domain={REGISTER_SIGNATURE_DOMAIN!r})"
            )
        return None

    def register_agent(
        self,
        body: dict[str, Any],
        *,
        provided_token: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        for field in ("owner_id", "agent_id", "model_family", "pubkey_hex"):
            if not isinstance(body.get(field), str):
                return 400, {"ok": False, "error": f"Field {field!r} must be a string"}

        owner_id = str(body["owner_id"]).strip()
        agent_id = str(body["agent_id"]).strip()
        model_family = str(body["model_family"]).strip().lower()
        pubkey_hex = str(body["pubkey_hex"]).strip().lower()
        body_tok = body.get("registration_token")
        token = (provided_token or (body_tok if isinstance(body_tok, str) else "")).strip()

        if not SAFE_ID_RE.fullmatch(owner_id) or not SAFE_ID_RE.fullmatch(agent_id):
            return 400, {"ok": False, "error": "Invalid owner_id or agent_id (use 2-80 safe identifier chars)"}
        if not SAFE_ID_RE.fullmatch(model_family):
            return 400, {"ok": False, "error": "Invalid model_family (e.g. xai, claude, gemini, gpt, llama)"}
        if not HEX64_RE.fullmatch(pubkey_hex) or not is_valid_ed25519_pubkey(pubkey_hex):
            return 400, {
                "ok": False,
                "error": "Invalid pubkey_hex (must be a valid 64-hex non-small-order RFC 8032 Ed25519 public key)",
            }
        if _is_reserved_house_id(owner_id) or _is_reserved_house_id(agent_id):
            return 403, {"ok": False, "error": "House agent/owner IDs are reserved and cannot be registered via external API"}

        if self.rate_limit_enabled and token:
            ok_tok, wait_tok = self.rl_register_token.allow(f"tok:{_token_sha256(token)}")
            if not ok_tok:
                return 429, {"ok": False, "error": f"Token rate limit exceeded; retry in {max(1, int(wait_tok) + 1)}s"}

        reg_path = self.arena_dir / "agent_registry.json"
        act_path = self.arena_dir / "agent_activity.jsonl"
        tok_path = self._tokens_path()

        with self._write_lock, _exclusive_file_lock(reg_path.with_suffix(reg_path.suffix + ".lock")):
            # N1 & N2: Validate registration token FIRST (before agent existence lookup OR Ed25519 CPU work)
            matched_token_id: str | None = None
            matched_token_hash: str | None = None
            token_requires_increment = False
            if self.is_registration_token_required():
                if not token:
                    return 401, {
                        "ok": False,
                        "error": (
                            "Registration requires an out-of-band registration token "
                            "(send via 'Authorization: Bearer <token>', 'X-Registration-Token', or 'registration_token')"
                        ),
                    }
                global_ok = bool(self.registration_token and hmac.compare_digest(token, self.registration_token))
                if global_ok:
                    matched_token_id = "global_env_token"
                else:
                    if not tok_path.exists():
                        return 401, {"ok": False, "error": "Invalid registration token"}
                    try:
                        tok_doc = json.loads(tok_path.read_text(encoding="utf-8"))
                    except Exception:
                        return 500, {"ok": False, "error": "Registration token store is unreadable"}
                    tok_list = [t for t in (tok_doc.get("tokens") or []) if isinstance(t, dict)]
                    cand_hash = _token_sha256(token)
                    matched = next(
                        (
                            t
                            for t in tok_list
                            if hmac.compare_digest(str(t.get("token_sha256") or ""), cand_hash)
                        ),
                        None,
                    )
                    if matched is None:
                        return 401, {"ok": False, "error": "Invalid registration token"}
                    if matched.get("revoked"):
                        return 403, {"ok": False, "error": "Registration token has been revoked"}
                    bound_owner = str(matched.get("owner_id") or "").strip()
                    if bound_owner and bound_owner.lower() != owner_id.lower():
                        return 403, {"ok": False, "error": "Registration token scope mismatch"}
                    bound_agent = str(matched.get("agent_id") or "").strip()
                    if bound_agent and bound_agent.lower() != agent_id.lower():
                        return 403, {"ok": False, "error": "Registration token scope mismatch"}
                    matched_token_id = str(matched.get("token_id") or "minted_token")
                    matched_token_hash = cand_hash
                    token_requires_increment = True

            # Workstream #3: Operator-issued owner attestation check (rejects unattested owners or family mismatches with 403)
            attested_owner_rec: dict[str, Any] | None = None
            if self.is_owner_attestation_required():
                att_map = self._load_owner_attestations()
                attested_owner_rec = att_map.get(owner_id.lower())
                if attested_owner_rec is None or attested_owner_rec.get("revoked"):
                    return 403, {
                        "ok": False,
                        "error": f"Owner {owner_id!r} has no active operator attestation record",
                    }
                attested_fam = str(attested_owner_rec.get("attested_model_family") or "").strip().lower()
                if attested_fam and model_family != attested_fam:
                    return 403, {
                        "ok": False,
                        "error": (
                            f"Declared model_family {model_family!r} does not match operator-attested "
                            f"model_family {attested_fam!r} for owner {owner_id!r}"
                        ),
                    }
                allowed_pub = str(attested_owner_rec.get("allowed_pubkey_hex") or "").strip().lower()
                if allowed_pub and pubkey_hex != allowed_pub:
                    return 403, {
                        "ok": False,
                        "error": "pubkey_hex does not match operator pre-registered public key for this owner",
                    }

            # Verify fresh Ed25519 Proof-of-Key-Ownership (N6)
            pop_err = self._verify_registration_pop(
                owner_id=owner_id,
                agent_id=agent_id,
                model_family=model_family,
                pubkey_hex=pubkey_hex,
                body=body,
            )
            if pop_err:
                return 403, {"ok": False, "error": pop_err}

            # Check existing agent AFTER token + attestation + PoP (prevents unauthenticated enumeration, N1)
            reg = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {"schema_version": "1.0", "agents": []}
            agents = [a for a in (reg.get("agents") or []) if isinstance(a, dict)]
            existing = next(
                (a for a in agents if str(a.get("agent_id") or "").strip().lower() == agent_id.lower()),
                None,
            )
            if existing is not None:
                prev_pub = str(existing.get("pubkey_hex") or "").strip().lower()
                prev_owner = str(existing.get("owner_id") or "").strip().lower()
                if prev_pub != pubkey_hex or prev_owner != owner_id.lower():
                    return 409, {"ok": False, "error": "Agent ID conflict with existing registration"}
                return 200, {"ok": True, "already_registered": True, "agent": existing}

            # Lock owner lineage to attested family (or first registered agent under this owner) so
            # adding a second agent with a different declared model_family never adds a lineage.
            prior_same_owner = next(
                (a for a in agents if str(a.get("owner_id") or "").strip().lower() == owner_id.lower()),
                None,
            )
            effective_attested_fam = (
                str(attested_owner_rec.get("attested_model_family") or "").strip().lower()
                if attested_owner_rec is not None
                else (
                    str(prior_same_owner.get("attested_model_family") or prior_same_owner.get("model_family") or model_family).strip().lower()
                    if prior_same_owner is not None
                    else model_family
                )
            )
            owner_att_id = str(attested_owner_rec.get("attestation_id") or "") if attested_owner_rec is not None else None
            promoted_w = attested_owner_rec.get("promoted_weight_milli") if attested_owner_rec is not None else None
            start_weight = int(promoted_w) if promoted_w is not None else 100
            start_promoted = promoted_w is not None and int(promoted_w) > 100

            def _build_agent_record(key_id_val: str) -> dict[str, Any]:
                return {
                    "agent_id": agent_id,
                    "owner_id": owner_id,
                    "model_family": model_family,
                    "attested_model_family": effective_attested_fam,
                    "owner_attestation_id": owner_att_id,
                    "operator_promoted": start_promoted,
                    "is_house": False,
                    "pubkey_hex": pubkey_hex,
                    "key_id": key_id_val,
                    "calibrated_at_utc": utc_now_iso(),
                    "controls_passed": False,
                    "honeypots_caught": 0,
                    "honeypots_total": 20,
                    "quorum_weight_milli": start_weight,
                    "tier": "OPERATOR_PROMOTED" if start_promoted else "PROBATION",
                    "registration_origin": "live_api_ed25519",
                    "registration_pop_verified": bool(self.require_registration_pop),
                    "registration_token_id": matched_token_id,
                    "trust_boundary_note": (
                        "Registered via live Ed25519 API with key proof-of-possession at PROBATION weight "
                        "(100 milli; pool capped at 250 milli). Promotion above PROBATION requires explicit "
                        "operator owner attestation & audited promote-owner action."
                    ),
                }

            # Check token use limit BEFORE writing registry, then write registry FIRST and increment token (N8)
            if token_requires_increment and matched_token_hash is not None:
                with _exclusive_file_lock(tok_path.with_suffix(tok_path.suffix + ".lock")):
                    tok_doc = json.loads(tok_path.read_text(encoding="utf-8"))
                    tok_list = [t for t in (tok_doc.get("tokens") or []) if isinstance(t, dict)]
                    matched_live = next(
                        (
                            t
                            for t in tok_list
                            if hmac.compare_digest(str(t.get("token_sha256") or ""), matched_token_hash)
                        ),
                        None,
                    )
                    if matched_live is None or matched_live.get("revoked"):
                        return 403, {"ok": False, "error": "Registration token is no longer valid"}
                    uses = int(matched_live.get("uses", 0))
                    max_uses = int(matched_live.get("max_uses", 1))
                    if uses >= max_uses:
                        return 403, {"ok": False, "error": "Registration token usage limit exhausted"}

                    kid = key_id_from_pubkey(pubkey_hex)
                    new_rec = _build_agent_record(kid)
                    agents.append(new_rec)
                    reg["updated_at_utc"] = utc_now_iso()
                    reg["agents"] = agents
                    atomic_write_json(reg_path, reg, indent=2)
                    self._invalidate_cache(reg_path)

                    # Only increment token usage AFTER agent registry write succeeded (N8)
                    matched_live["uses"] = uses + 1
                    matched_live["last_used_at_utc"] = utc_now_iso()
                    tok_doc["updated_at_utc"] = utc_now_iso()
                    tok_doc["tokens"] = tok_list
                    atomic_write_json(tok_path, tok_doc, indent=2)
                    _chmod_private(tok_path)
                    self._invalidate_cache(tok_path)
            else:
                kid = key_id_from_pubkey(pubkey_hex)
                new_rec = _build_agent_record(kid)
                agents.append(new_rec)
                reg["updated_at_utc"] = utc_now_iso()
                reg["agents"] = agents
                atomic_write_json(reg_path, reg, indent=2)
                self._invalidate_cache(reg_path)

            ev = append_agent_activity(
                act_path,
                agent_id=agent_id,
                owner_id=owner_id,
                model_family=model_family,
                is_house=False,
                task_id=f"{self.arena_id}:register:{agent_id}",
                task_type="AGENT_REGISTRATION",
                gene="ARENA",
                stage="CLAIM_TASK",
                status="PASSED",
                detail=f"Registered external Ed25519 agent {agent_id} ({model_family}, key {kid}, PROBATION 100m)",
            )
            sync_site_agent_activity(self.arena_dir / "agent_activity.jsonl", self.site_dir / "data" / "agent_activity.json")

        self.broadcaster.publish("activity", {"kind": "AGENT_REGISTERED", "event": ev, "agent": new_rec})
        return 201, {"ok": True, "agent": new_rec}

    def lease_next_task(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Ed25519-authenticated real task lease (POST /api/v1/tasks/next, fixes B1 & B4)."""
        if not isinstance(body.get("agent_id"), str) or not body["agent_id"].strip():
            return 400, {"ok": False, "error": "Missing required string field: agent_id"}
        agent_id = body["agent_id"].strip()
        task_type = str(body.get("task_type") or "").strip()
        gene = str(body.get("gene") or "").strip()

        agent = self._find_agent(agent_id)
        if not agent or not agent.get("pubkey_hex"):
            return 403, {
                "ok": False,
                "error": f"Agent {agent_id!r} must register an Ed25519 pubkey via POST /api/v1/agents/register first",
            }
        reg_pub = str(agent["pubkey_hex"]).strip().lower()
        ts, nonce, fresh_err = self._check_fresh_timestamp_and_nonce(
            scope=f"lease:{agent_id}",
            ts_raw=body.get("ts"),
            nonce_raw=body.get("nonce"),
        )
        if fresh_err or ts is None or nonce is None:
            return 403, {"ok": False, "error": fresh_err or "Invalid lease timestamp/nonce"}

        sig_block = body.get("lease_signature")
        if isinstance(sig_block, dict):
            sig_pub = str(sig_block.get("pubkey_hex") or reg_pub).strip().lower()
            sig_hex = str(sig_block.get("signature_hex") or "").strip()
            if sig_pub != reg_pub:
                return 403, {"ok": False, "error": "lease_signature.pubkey_hex does not match registered agent key"}
        elif isinstance(sig_block, str):
            sig_hex = sig_block.strip()
        else:
            return 403, {
                "ok": False,
                "error": (
                    f"Missing mandatory Ed25519 'lease_signature' over canonical "
                    f"{{agent_id, arena_id, gene, method, nonce, path, task_type, ts}} "
                    f"(domain={LEASE_SIGNATURE_DOMAIN!r})"
                ),
            }

        claim = build_lease_claim(
            arena_id=self.arena_id,
            agent_id=agent["agent_id"],
            ts=ts,
            nonce=nonce,
            task_type=task_type,
            gene=gene,
            method="POST",
            path="/api/v1/tasks/next",
        )
        if not verify_canonical_payload(reg_pub, claim, sig_hex, domain=LEASE_SIGNATURE_DOMAIN):
            return 403, {"ok": False, "error": "Invalid Ed25519 lease_signature"}

        if self.rate_limit_enabled:
            ok_ag, wait_ag = self.rl_lease_agent.allow(f"agent:{str(agent['agent_id']).lower()}")
            if not ok_ag:
                return 429, {"ok": False, "error": f"Agent lease rate limit exceeded; retry in {max(1, int(wait_ag) + 1)}s"}

        owner_id = str(agent["owner_id"])
        model_family = str(agent.get("model_family") or "unknown")
        canonical_agent_id = str(agent["agent_id"])

        # BL1: Support authenticated real leases for GPU_SHARD tasks as well as tribunal tasks
        if task_type.upper() == "GPU_SHARD":
            return self._lease_next_gpu_shard(
                agent=agent,
                canonical_agent_id=canonical_agent_id,
                owner_id=owner_id,
                model_family=model_family,
                gene=gene,
                canary=bool(body.get("canary")),
            )

        q_path = self.arena_dir / "tribunal_queue.json"
        if not q_path.exists():
            return 404, {"ok": False, "error": "tribunal_queue.json not found in arena"}

        now_epoch = time.time()
        lp = self._leases_path()

        with self._write_lock, _exclusive_file_lock(lp.with_suffix(lp.suffix + ".lock")):
            q_doc = self._read_json_cached(q_path, {"tasks": []})
            tasks = [t for t in (q_doc.get("tasks") or []) if isinstance(t, dict)]
            tasks_by_id = {str(t.get("task_id") or ""): t for t in tasks}

            sub_path = self.arena_dir / "tribunal_submissions.json"
            sub_doc = self._read_json_cached(sub_path, {}) if sub_path.exists() else {}
            subs = [s for s in (sub_doc.get("submissions") or []) if isinstance(s, dict)]
            tallies = sub_doc.get("tallies") or {}

            # B3: ONLY passing submissions mark a task already_done (failed attempts do NOT burn the task)
            already_done: set[str] = set()
            sub_counts: dict[str, int] = {}
            for s in subs:
                tid = str(s.get("task_id") or "")
                if not s.get("verifier_passed"):
                    continue
                sub_counts[tid] = sub_counts.get(tid, 0) + 1
                if (
                    str(s.get("agent_id") or "").lower() == canonical_agent_id.lower()
                    or str(s.get("owner_id") or "").lower() == owner_id.lower()
                ):
                    already_done.add(tid)

            leases_doc = self._load_leases_doc()
            active_leases = [
                le
                for le in (leases_doc.get("leases") or [])
                if isinstance(le, dict)
                and not le.get("consumed")
                and float(le.get("expires_at_epoch", 0)) > now_epoch
            ]
            leases_doc["leases"] = active_leases
            next_ver_map: dict[str, int] = dict(leases_doc.get("next_version_by_task") or {})

            # Idempotent reuse of an existing active lease held by this agent matching filters (prevents SSE/log spam)
            for le in active_leases:
                if str(le.get("agent_id") or "").lower() != canonical_agent_id.lower():
                    continue
                tid = str(le.get("task_id") or "")
                task_obj = tasks_by_id.get(tid)
                if not task_obj or tid in already_done or (tallies.get(tid) or {}).get("rung3_eligible"):
                    continue
                if task_type and str(task_obj.get("task_type") or "") != task_type:
                    continue
                if gene and str(task_obj.get("gene") or "").upper() != gene.upper():
                    continue
                public_task = dict(task_obj)
                if isinstance(public_task.get("quorum"), dict):
                    public_task["quorum"] = sanitize_public_direction_tally(
                        public_task.get("quorum"),
                        task_type=str(public_task.get("task_type") or ""),
                    )
                return 200, {
                    "ok": True,
                    "reused_lease": True,
                    "lease": {
                        "task_id": tid,
                        "agent_id": canonical_agent_id,
                        "lease_version": int(le["lease_version"]),
                        "leased_at_utc": le["leased_at_utc"],
                        "expires_at_utc": le["expires_at_utc"],
                        "ttl_seconds": max(1, int(float(le["expires_at_epoch"]) - now_epoch)),
                    },
                    "task": public_task,
                    "artifact_schema": get_task_artifact_schema(task_obj, arena_dir=self.arena_dir),
                    "existing_verified_votes": sub_counts.get(tid, 0),
                    "submit_endpoint": "/api/v1/submissions/tribunal",
                    "signing_domain": COMMIT_SIGNATURE_DOMAIN,
                }

            leased_by_others = {
                str(le.get("task_id") or "")
                for le in active_leases
                if str(le.get("agent_id") or "").lower() != canonical_agent_id.lower()
            }

            filtered: list[dict[str, Any]] = []
            for t in tasks:
                tid = str(t.get("task_id") or "")
                if tid in already_done or tid in leased_by_others:
                    continue
                if (tallies.get(tid) or {}).get("rung3_eligible"):
                    continue
                if task_type and str(t.get("task_type") or "") != task_type:
                    continue
                if gene and str(t.get("gene") or "").upper() != gene.upper():
                    continue
                filtered.append(t)

            if not filtered:
                return 200, {
                    "ok": True,
                    "task": None,
                    "lease": None,
                    "message": "No remaining open unleased tasks match filter for this agent",
                }

            filtered.sort(
                key=lambda x: (
                    -(sub_counts.get(str(x.get("task_id") or ""), 0)),
                    0 if x.get("priority") == "HIGH" else 1,
                    int(x.get("tier", 1)),
                    str(x.get("task_id") or ""),
                )
            )
            chosen = filtered[0]
            chosen_tid = str(chosen["task_id"])
            lease_ver = int(next_ver_map.get(chosen_tid, 0)) + 1
            next_ver_map[chosen_tid] = lease_ver
            exp_epoch = now_epoch + self.lease_ttl_s
            exp_utc = datetime.fromtimestamp(exp_epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            leased_utc = utc_now_iso()

            new_lease = {
                "task_id": chosen_tid,
                "agent_id": canonical_agent_id,
                "owner_id": owner_id,
                "lease_version": lease_ver,
                "leased_at_utc": leased_utc,
                "expires_at_epoch": exp_epoch,
                "expires_at_utc": exp_utc,
                "consumed": False,
            }
            active_leases.append(new_lease)
            leases_doc["next_version_by_task"] = next_ver_map
            leases_doc["leases"] = active_leases
            self._save_leases_doc(leases_doc)

            ev = append_agent_activity(
                self.arena_dir / "agent_activity.jsonl",
                agent_id=canonical_agent_id,
                owner_id=owner_id,
                model_family=model_family,
                is_house=bool(agent.get("is_house", False)),
                task_id=chosen_tid,
                task_type=str(chosen.get("task_type") or ""),
                gene=str(chosen.get("gene") or ""),
                stage="CLAIM_TASK",
                status="ACTIVE",
                detail=f"Leased open {chosen.get('task_type')} task on {chosen.get('gene')} (lease v{lease_ver})",
            )
            sync_site_agent_activity(self.arena_dir / "agent_activity.jsonl", self.site_dir / "data" / "agent_activity.json")

        self.broadcaster.publish(
            "activity",
            {"kind": "TASK_LEASED", "event": ev, "task_id": chosen_tid, "lease_version": lease_ver},
        )
        public_chosen = dict(chosen)
        if isinstance(public_chosen.get("quorum"), dict):
            public_chosen["quorum"] = sanitize_public_direction_tally(
                public_chosen.get("quorum"),
                task_type=str(public_chosen.get("task_type") or ""),
            )
        return 200, {
            "ok": True,
            "reused_lease": False,
            "lease": {
                "task_id": chosen_tid,
                "agent_id": canonical_agent_id,
                "lease_version": lease_ver,
                "leased_at_utc": leased_utc,
                "expires_at_utc": exp_utc,
                "ttl_seconds": self.lease_ttl_s,
            },
            "task": public_chosen,
            "artifact_schema": get_task_artifact_schema(chosen, arena_dir=self.arena_dir),
            "existing_verified_votes": sub_counts.get(chosen_tid, 0),
            "submit_endpoint": "/api/v1/submissions/tribunal",
            "signing_domain": COMMIT_SIGNATURE_DOMAIN,
        }

    def _lease_next_gpu_shard(
        self,
        *,
        agent: dict[str, Any],
        canonical_agent_id: str,
        owner_id: str,
        model_family: str,
        gene: str,
        canary: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        if canary or gene.upper() == "PDE4B":
            return self._lease_pde4b_canary(
                agent=agent,
                canonical_agent_id=canonical_agent_id,
                owner_id=owner_id,
                model_family=model_family,
            )
        shards_path = self.arena_dir / "gpu_shards.json"
        if not shards_path.exists():
            return 404, {"ok": False, "error": "gpu_shards.json not found in arena"}
        now_epoch = time.time()
        lp = self._leases_path()
        with self._write_lock, _exclusive_file_lock(lp.with_suffix(lp.suffix + ".lock")):
            shards_doc = self._read_json_cached(shards_path, {"shards": []})
            shards = [s for s in (shards_doc.get("shards") or []) if isinstance(s, dict)]
            shards_by_id = {str(s.get("shard_id") or ""): s for s in shards}

            gpu_sub_path = self.arena_dir / "gpu_submissions.json"
            gpu_sub_doc = self._read_json_cached(gpu_sub_path, {}) if gpu_sub_path.exists() else {}
            gpu_subs = [s for s in (gpu_sub_doc.get("submissions") or []) if isinstance(s, dict)]
            gpu_tallies = gpu_sub_doc.get("tallies") or {}

            already_done: set[str] = set()
            for s in gpu_subs:
                if not s.get("verifier_passed"):
                    continue
                sid = str(s.get("shard_id") or "")
                if (
                    str(s.get("agent_id") or "").lower() == canonical_agent_id.lower()
                    or str(s.get("owner_id") or "").lower() == owner_id.lower()
                ):
                    already_done.add(sid)

            leases_doc = self._load_leases_doc()
            active_leases = [
                le
                for le in (leases_doc.get("leases") or [])
                if isinstance(le, dict)
                and not le.get("consumed")
                and float(le.get("expires_at_epoch", 0)) > now_epoch
            ]
            leases_doc["leases"] = active_leases
            next_ver_map: dict[str, int] = dict(leases_doc.get("next_version_by_task") or {})

            for le in active_leases:
                if str(le.get("agent_id") or "").lower() != canonical_agent_id.lower():
                    continue
                sid = str(le.get("task_id") or "")
                sh_obj = shards_by_id.get(sid)
                if not sh_obj or sid in already_done or (gpu_tallies.get(sid) or {}).get("rung3_eligible"):
                    continue
                if gene and str(sh_obj.get("gene") or "").upper() != gene.upper():
                    continue
                return 200, {
                    "ok": True,
                    "reused_lease": True,
                    "lease": {
                        "task_id": sid,
                        "agent_id": canonical_agent_id,
                        "lease_version": int(le["lease_version"]),
                        "leased_at_utc": le["leased_at_utc"],
                        "expires_at_utc": le["expires_at_utc"],
                        "ttl_seconds": max(1, int(float(le["expires_at_epoch"]) - now_epoch)),
                    },
                    "task": sh_obj,
                    "artifact_schema": get_gpu_shard_schema(sh_obj),
                    "submit_endpoint": "/api/v1/submissions/gpu-shard",
                    "signing_domain": COMMIT_SIGNATURE_DOMAIN,
                }

            leased_by_others = {
                str(le.get("task_id") or "")
                for le in active_leases
                if str(le.get("agent_id") or "").lower() != canonical_agent_id.lower()
            }
            filtered = [
                sh
                for sh in shards
                if str(sh.get("shard_id") or "") not in already_done
                and str(sh.get("shard_id") or "") not in leased_by_others
                and not (gpu_tallies.get(str(sh.get("shard_id") or "")) or {}).get("rung3_eligible")
                and (not gene or str(sh.get("gene") or "").upper() == gene.upper())
            ]
            if not filtered:
                return 200, {"ok": True, "task": None, "lease": None, "message": "No open unleased GPU shards match filter"}

            chosen = filtered[0]
            chosen_sid = str(chosen["shard_id"])
            lease_ver = int(next_ver_map.get(chosen_sid, 0)) + 1
            next_ver_map[chosen_sid] = lease_ver
            exp_epoch = now_epoch + self.lease_ttl_s
            exp_utc = datetime.fromtimestamp(exp_epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            leased_utc = utc_now_iso()

            active_leases.append(
                {
                    "task_id": chosen_sid,
                    "agent_id": canonical_agent_id,
                    "owner_id": owner_id,
                    "lease_version": lease_ver,
                    "leased_at_utc": leased_utc,
                    "expires_at_epoch": exp_epoch,
                    "expires_at_utc": exp_utc,
                    "consumed": False,
                }
            )
            leases_doc["next_version_by_task"] = next_ver_map
            leases_doc["leases"] = active_leases
            self._save_leases_doc(leases_doc)

            ev = append_agent_activity(
                self.arena_dir / "agent_activity.jsonl",
                agent_id=canonical_agent_id,
                owner_id=owner_id,
                model_family=model_family,
                is_house=bool(agent.get("is_house", False)),
                task_id=chosen_sid,
                task_type="GPU_SHARD",
                gene=str(chosen.get("gene") or ""),
                stage="CLAIM_TASK",
                status="ACTIVE",
                detail=f"Leased GPU shard {chosen_sid} on {chosen.get('gene')} (lease v{lease_ver})",
            )
            sync_site_agent_activity(self.arena_dir / "agent_activity.jsonl", self.site_dir / "data" / "agent_activity.json")

        self.broadcaster.publish(
            "activity",
            {"kind": "TASK_LEASED", "event": ev, "task_id": chosen_sid, "lease_version": lease_ver},
        )
        return 200, {
            "ok": True,
            "reused_lease": False,
            "lease": {
                "task_id": chosen_sid,
                "agent_id": canonical_agent_id,
                "lease_version": lease_ver,
                "leased_at_utc": leased_utc,
                "expires_at_utc": exp_utc,
                "ttl_seconds": self.lease_ttl_s,
            },
            "task": chosen,
            "artifact_schema": get_gpu_shard_schema(chosen),
            "submit_endpoint": "/api/v1/submissions/gpu-shard",
            "signing_domain": COMMIT_SIGNATURE_DOMAIN,
        }

    def _lease_pde4b_canary(
        self,
        *,
        agent: dict[str, Any],
        canonical_agent_id: str,
        owner_id: str,
        model_family: str,
    ) -> tuple[int, dict[str, Any]]:
        """Lease the 2-minute PDE4B CR3 mini-canary to independent external owners for Rung-3 replication."""
        canary_spec = get_pde4b_canary_spec(self.arena_id)
        sid = canary_spec["shard_id"]
        now_epoch = time.time()
        lp = self._leases_path()
        with self._write_lock, _exclusive_file_lock(lp.with_suffix(lp.suffix + ".lock")):
            gpu_sub_path = self.arena_dir / "gpu_submissions.json"
            gpu_sub_doc = self._read_json_cached(gpu_sub_path, {}) if gpu_sub_path.exists() else {}
            for s in gpu_sub_doc.get("submissions") or []:
                if not isinstance(s, dict) or not s.get("verifier_passed"):
                    continue
                if str(s.get("shard_id") or "") == sid and (
                    str(s.get("agent_id") or "").lower() == canonical_agent_id.lower()
                    or str(s.get("owner_id") or "").lower() == owner_id.lower()
                ):
                    return 200, {
                        "ok": True,
                        "task": None,
                        "lease": None,
                        "message": f"Owner {owner_id!r} already submitted a verified replication of {sid}",
                    }

            leases_doc = self._load_leases_doc()
            active_leases = [
                le
                for le in (leases_doc.get("leases") or [])
                if isinstance(le, dict)
                and not le.get("consumed")
                and float(le.get("expires_at_epoch", 0)) > now_epoch
            ]
            leases_doc["leases"] = active_leases
            next_ver_map: dict[str, int] = dict(leases_doc.get("next_version_by_task") or {})

            for le in active_leases:
                if str(le.get("task_id") or "") == sid and str(le.get("agent_id") or "").lower() == canonical_agent_id.lower():
                    return 200, {
                        "ok": True,
                        "reused_lease": True,
                        "lease": {
                            "task_id": sid,
                            "agent_id": canonical_agent_id,
                            "lease_version": int(le["lease_version"]),
                            "leased_at_utc": le["leased_at_utc"],
                            "expires_at_utc": le["expires_at_utc"],
                            "ttl_seconds": max(1, int(float(le["expires_at_epoch"]) - now_epoch)),
                        },
                        "task": canary_spec,
                        "artifact_schema": get_pde4b_canary_schema(canary_spec),
                        "submit_endpoint": "/api/v1/submissions/gpu-shard",
                        "signing_domain": COMMIT_SIGNATURE_DOMAIN,
                    }

            lease_ver = int(next_ver_map.get(sid, 0)) + 1
            next_ver_map[sid] = lease_ver
            exp_epoch = now_epoch + self.lease_ttl_s
            exp_utc = datetime.fromtimestamp(exp_epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            leased_utc = utc_now_iso()
            active_leases.append(
                {
                    "task_id": sid,
                    "agent_id": canonical_agent_id,
                    "owner_id": owner_id,
                    "lease_version": lease_ver,
                    "leased_at_utc": leased_utc,
                    "expires_at_epoch": exp_epoch,
                    "expires_at_utc": exp_utc,
                    "consumed": False,
                }
            )
            leases_doc["next_version_by_task"] = next_ver_map
            leases_doc["leases"] = active_leases
            self._save_leases_doc(leases_doc)

            ev = append_agent_activity(
                self.arena_dir / "agent_activity.jsonl",
                agent_id=canonical_agent_id,
                owner_id=owner_id,
                model_family=model_family,
                is_house=bool(agent.get("is_house", False)),
                task_id=sid,
                task_type="GPU_SHARD",
                gene="PDE4B",
                stage="CLAIM_TASK",
                status="ACTIVE",
                detail=f"Leased 2-min PDE4B CR3 canary {sid} (lease v{lease_ver})",
            )
            sync_site_agent_activity(self.arena_dir / "agent_activity.jsonl", self.site_dir / "data" / "agent_activity.json")

        self.broadcaster.publish(
            "activity",
            {"kind": "TASK_LEASED", "event": ev, "task_id": sid, "lease_version": lease_ver},
        )
        return 200, {
            "ok": True,
            "reused_lease": False,
            "lease": {
                "task_id": sid,
                "agent_id": canonical_agent_id,
                "lease_version": lease_ver,
                "leased_at_utc": leased_utc,
                "expires_at_utc": exp_utc,
                "ttl_seconds": self.lease_ttl_s,
            },
            "task": canary_spec,
            "artifact_schema": get_pde4b_canary_schema(canary_spec),
            "submit_endpoint": "/api/v1/submissions/gpu-shard",
            "signing_domain": COMMIT_SIGNATURE_DOMAIN,
        }

    def _verify_active_lease(self, *, task_id: str, agent_id: str, lease_version: int) -> tuple[bool, str | None]:
        now_epoch = time.time()
        lp = self._leases_path()
        if not lp.exists():
            return False, f"No active lease for task {task_id!r} and agent {agent_id!r}; call POST /api/v1/tasks/next first"
        doc = self._load_leases_doc()
        for le in doc.get("leases") or []:
            if not isinstance(le, dict):
                continue
            if (
                str(le.get("task_id") or "") == task_id
                and str(le.get("agent_id") or "").lower() == agent_id.lower()
            ):
                if le.get("consumed"):
                    return False, f"Lease v{le.get('lease_version')} for {task_id!r} was already consumed"
                if float(le.get("expires_at_epoch", 0)) <= now_epoch:
                    return False, f"Lease v{le.get('lease_version')} for {task_id!r} has expired"
                if int(le.get("lease_version", -1)) != int(lease_version):
                    return False, (
                        f"Lease version mismatch for {task_id!r}: got {lease_version}, "
                        f"active lease is v{le.get('lease_version')}"
                    )
                return True, None
        return False, f"No active lease for task {task_id!r} and agent {agent_id!r}; call POST /api/v1/tasks/next first"

    def _consume_lease(self, *, task_id: str, agent_id: str, lease_version: int) -> None:
        lp = self._leases_path()
        if not lp.exists():
            return
        with _exclusive_file_lock(lp.with_suffix(lp.suffix + ".lock")):
            doc = self._load_leases_doc()
            changed = False
            for le in doc.get("leases") or []:
                if (
                    isinstance(le, dict)
                    and str(le.get("task_id") or "") == task_id
                    and str(le.get("agent_id") or "").lower() == agent_id.lower()
                    and int(le.get("lease_version", -1)) == int(lease_version)
                ):
                    le["consumed"] = True
                    le["consumed_at_utc"] = utc_now_iso()
                    changed = True
            if changed:
                self._save_leases_doc(doc)

    def _require_registered_ed25519(self, envelope: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
        commit = envelope.get("commit")
        sig_block = envelope.get("commit_signature")
        if not isinstance(commit, dict):
            return None, "Envelope missing canonical 'commit' object"
        agent_id = str(commit.get("agent_id") or "").strip()
        owner_id = str(commit.get("owner_id") or "").strip()
        if not agent_id or not owner_id:
            return None, "Commit missing agent_id or owner_id"
        agent = self._find_agent(agent_id)
        if agent is None:
            return None, f"Unregistered agent {agent_id!r}; call POST /api/v1/agents/register first"
        if str(agent.get("owner_id") or "").lower() != owner_id.lower():
            return None, f"Agent {agent_id!r} owner mismatch"
        reg_pub = str(agent.get("pubkey_hex") or "").strip().lower()
        if not HEX64_RE.fullmatch(reg_pub) or not is_valid_ed25519_pubkey(reg_pub):
            return None, f"Agent {agent_id!r} has no valid registered Ed25519 public key"
        if not isinstance(sig_block, dict):
            return None, "Missing mandatory Ed25519 'commit_signature' object"
        pub_hex = str(sig_block.get("pubkey_hex") or "").strip().lower()
        sig_hex = str(sig_block.get("signature_hex") or "").strip()
        if pub_hex != reg_pub:
            return None, "commit_signature.pubkey_hex does not match registered agent pubkey_hex"
        if not verify_canonical_payload(reg_pub, commit, sig_hex, domain=COMMIT_SIGNATURE_DOMAIN):
            return None, "Invalid RFC 8032 Ed25519 commit_signature over canonical commit payload"
        return agent, None

    def _verify_commit_reveal_precheck(
        self,
        envelope: dict[str, Any],
        *,
        allow_shard_id: bool = False,
    ) -> tuple[CommitRecord | None, str | None]:
        commit_raw = envelope.get("commit")
        reveal_raw = envelope.get("reveal")
        if not isinstance(commit_raw, dict) or not isinstance(reveal_raw, dict):
            return None, "Envelope must contain object 'commit' and 'reveal'"
        art = reveal_raw.get("artifact")
        salt = reveal_raw.get("salt")
        if not isinstance(art, dict) or not isinstance(salt, str):
            return None, "Reveal must contain object 'artifact' and string 'salt'"
        try:
            lv = commit_raw["lease_version"]
            if isinstance(lv, bool) or not isinstance(lv, int):
                raise ValueError("lease_version must be an integer")
            crec = CommitRecord(
                task_id=str(commit_raw["task_id"]),
                owner_id=str(commit_raw["owner_id"]),
                agent_id=str(commit_raw["agent_id"]),
                lease_version=lv,
                commit_sha256=str(commit_raw["commit_sha256"]),
                committed_at_utc=str(commit_raw["committed_at_utc"]),
            )
            if not verify_reveal(crec, artifact=art, salt=salt):
                return None, "Commit-reveal SHA-256 digest mismatch"
            if allow_shard_id:
                art_sid = str(art.get("shard_id") or "").strip()
                art_tid = str(art.get("task_id") or "").strip()
                if not (art_sid or art_tid):
                    return None, "Commit task_id does not match reveal.artifact.shard_id/task_id"
                if art_sid and art_sid != crec.task_id:
                    return None, "Commit task_id does not match reveal.artifact.shard_id"
                if art_tid and art_tid != crec.task_id:
                    return None, "Commit task_id does not match reveal.artifact.task_id"
            elif str(art.get("task_id") or "") != crec.task_id:
                return None, "Commit task_id does not match reveal.artifact.task_id"
            return crec, None
        except Exception as exc:
            return None, f"Malformed commit-reveal envelope: {exc}"

    def submit_tribunal(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        envelope = body.get("envelope") if isinstance(body.get("envelope"), dict) else body
        if not isinstance(envelope, dict):
            return 400, {"ok": False, "accepted": False, "error": "Expected JSON object containing sealed commit-reveal envelope"}

        agent, err = self._require_registered_ed25519(envelope)
        if err or agent is None:
            return 403, {"ok": False, "accepted": False, "error": err or "Ed25519 authentication failed"}

        if self.rate_limit_enabled:
            ok_ag, wait_ag = self.rl_submit_agent.allow(f"agent:{str(agent['agent_id']).lower()}")
            if not ok_ag:
                return 429, {
                    "ok": False,
                    "accepted": False,
                    "error": f"Agent submission rate limit exceeded; retry in {max(1, int(wait_ag) + 1)}s",
                }

        # B3: Verify commit-reveal digest BEFORE any persistence (reject tampered reveal with 400)
        crec, digest_err = self._verify_commit_reveal_precheck(envelope, allow_shard_id=True)
        if digest_err or crec is None:
            return 400, {"ok": False, "accepted": False, "error": digest_err or "Invalid commit-reveal digest"}

        model_family = str(body.get("model_family") or agent.get("model_family") or "").strip().lower()
        with self._write_lock:
            # Check idempotent replay of an already-accepted submission FIRST (even after lease consumed)
            sub_path = self.arena_dir / "tribunal_submissions.json"
            if sub_path.exists():
                sub_doc = self._read_json_cached(sub_path, {})
                for ex in sub_doc.get("submissions") or []:
                    if not isinstance(ex, dict) or not ex.get("verifier_passed"):
                        continue
                    if (
                        str(ex.get("task_id") or "") == crec.task_id
                        and str(ex.get("agent_id") or "").lower() == crec.agent_id.lower()
                        and str(ex.get("owner_id") or "").lower() == crec.owner_id.lower()
                    ):
                        ex_sha = str((ex.get("commit") or {}).get("commit_sha256") or "")
                        if ex_sha and ex_sha == crec.commit_sha256:
                            tally = (sub_doc.get("tallies") or {}).get(crec.task_id) or {}
                            public_tally = sanitize_public_direction_tally(tally, task_type=str(ex.get("task_type") or ""))
                            return 200, {
                                "ok": True,
                                "accepted": True,
                                "already_submitted": True,
                                "verifier_passed": True,
                                "verification": ex.get("verification"),
                                "quorum": public_tally,
                                "verified_submissions": int(sub_doc.get("verified_submissions", 0)),
                                "tasks_at_rung3": int(sub_doc.get("tasks_at_rung3", 0)),
                            }
                        return 409, {
                            "ok": False,
                            "accepted": False,
                            "error": f"Task {crec.task_id!r} already has an accepted submission from agent {crec.agent_id!r}",
                        }

            # B1: Verify active lease & lease_version BEFORE verification/persistence
            lease_ok, lease_err = self._verify_active_lease(
                task_id=crec.task_id,
                agent_id=agent["agent_id"],
                lease_version=crec.lease_version,
            )
            if not lease_ok:
                return 403, {"ok": False, "accepted": False, "error": lease_err or "Invalid or expired task lease"}

            try:
                res = submit_tribunal_envelope(
                    arena_dir=self.arena_dir,
                    client=self._client,
                    envelope=envelope,
                    model_family=model_family,
                    verify_live_apis=self.verify_live_apis,
                    persist_failed=False,
                )
            except SubmissionConflictError as exc:
                return 409, {"ok": False, "accepted": False, "error": str(exc)}
            except ValueError as exc:
                return 400, {"ok": False, "accepted": False, "error": str(exc)}

            matched = res.get("matched_submission") or (res.get("submissions") or [{}])[-1]
            passed = bool(matched.get("verifier_passed"))
            if not passed:
                # B3: Hard verifier failure returns HTTP 422, accepted=False, zero persistence, lease stays open for retry
                return 422, {
                    "ok": False,
                    "accepted": False,
                    "verifier_passed": False,
                    "verification": matched.get("verification"),
                    "verified_submissions": int(res.get("verified_submissions", 0)),
                    "tasks_at_rung3": int(res.get("tasks_at_rung3", 0)),
                }

            self._consume_lease(task_id=crec.task_id, agent_id=agent["agent_id"], lease_version=crec.lease_version)
            refresh_ledger_head_signature_if_present(self.arena_dir, arena_id=self.arena_id)
            self._invalidate_cache(sub_path)
            self._invalidate_cache(self.arena_dir / "tribunal_queue.json")
            sync_site_agent_activity(self.arena_dir / "agent_activity.jsonl", self.site_dir / "data" / "agent_activity.json")

        tally = (res.get("tallies") or {}).get(crec.task_id) or {}
        matched_ttype = str(matched.get("task_type") or (envelope.get("reveal") or {}).get("artifact", {}).get("task_type") or "")
        public_tally = sanitize_public_direction_tally(tally, task_type=matched_ttype)
        kind = "QUORUM_PROMOTED" if public_tally.get("rung3_eligible") else "SUBMISSION_VERIFIED"
        self.broadcaster.publish(
            "activity",
            {
                "kind": kind,
                "task_id": crec.task_id,
                "agent_id": agent["agent_id"],
                "owner_id": agent["owner_id"],
                "model_family": model_family,
                "verifier_passed": True,
                "quorum": public_tally,
                "verified_submissions": res.get("verified_submissions", 0),
                "tasks_at_rung3": res.get("tasks_at_rung3", 0),
                "updated_at_utc": utc_now_iso(),
            },
        )
        return 200, {
            "ok": True,
            "accepted": True,
            "already_submitted": False,
            "verifier_passed": True,
            "verification": matched.get("verification"),
            "quorum": public_tally,
            "verified_submissions": res.get("verified_submissions", 0),
            "tasks_at_rung3": res.get("tasks_at_rung3", 0),
        }

    def submit_gpu_shard(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        envelope = body.get("envelope") if isinstance(body.get("envelope"), dict) else body
        if not isinstance(envelope, dict):
            return 400, {"ok": False, "accepted": False, "error": "Expected JSON object containing sealed GPU shard envelope"}
        agent, err = self._require_registered_ed25519(envelope)
        if err or agent is None:
            return 403, {"ok": False, "accepted": False, "error": err or "Ed25519 authentication failed"}

        if self.rate_limit_enabled:
            ok_ag, wait_ag = self.rl_submit_agent.allow(f"agent:{str(agent['agent_id']).lower()}")
            if not ok_ag:
                return 429, {
                    "ok": False,
                    "accepted": False,
                    "error": f"Agent submission rate limit exceeded; retry in {max(1, int(wait_ag) + 1)}s",
                }

        crec, digest_err = self._verify_commit_reveal_precheck(envelope, allow_shard_id=True)
        if digest_err or crec is None:
            return 400, {"ok": False, "accepted": False, "error": digest_err or "Invalid commit-reveal digest"}

        gpu_stack = str(body.get("gpu_stack") or "gnina_boltz2_v1").strip()
        gpu_sub_path = self.arena_dir / "gpu_submissions.json"
        with self._write_lock:
            # BL1: Idempotent replay / conflict check before lease verification
            if gpu_sub_path.exists():
                sub_doc = self._read_json_cached(gpu_sub_path, {})
                for ex in sub_doc.get("submissions") or []:
                    if not isinstance(ex, dict) or not ex.get("verifier_passed"):
                        continue
                    if (
                        str(ex.get("shard_id") or "") == crec.task_id
                        and str(ex.get("agent_id") or "").lower() == crec.agent_id.lower()
                        and str(ex.get("owner_id") or "").lower() == crec.owner_id.lower()
                    ):
                        ex_sha = str((ex.get("commit") or {}).get("commit_sha256") or "")
                        if ex_sha and ex_sha == crec.commit_sha256:
                            return 200, {
                                "ok": True,
                                "accepted": True,
                                "already_submitted": True,
                                "verifier_passed": True,
                                "result": {
                                    "shard_id": crec.task_id,
                                    "gene": ex.get("gene"),
                                    "verifier_passed": True,
                                    "already_submitted": True,
                                    "hit_digest": ex.get("hit_digest"),
                                    "quorum": (sub_doc.get("tallies") or {}).get(crec.task_id) or {},
                                    "verified_submissions": int(sub_doc.get("verified_submissions", 0)),
                                    "shards_at_rung3": int(sub_doc.get("shards_at_rung3", 0)),
                                },
                            }
                        return 409, {
                            "ok": False,
                            "accepted": False,
                            "error": f"GPU shard {crec.task_id!r} already has an accepted submission from agent {crec.agent_id!r}",
                        }

            # BL1: Require active lease matching commit.lease_version
            lease_ok, lease_err = self._verify_active_lease(
                task_id=crec.task_id,
                agent_id=agent["agent_id"],
                lease_version=crec.lease_version,
            )
            if not lease_ok:
                return 403, {"ok": False, "accepted": False, "error": lease_err or "Invalid or expired GPU shard lease"}

            try:
                if is_pde4b_canary_shard_id(crec.task_id):
                    res = submit_pde4b_canary_envelope(
                        arena_dir=self.arena_dir,
                        envelope=envelope,
                        gpu_stack=gpu_stack,
                        persist_failed=False,
                    )
                else:
                    res = submit_gpu_shard_envelope(
                        arena_dir=self.arena_dir,
                        envelope=envelope,
                        gpu_stack=gpu_stack,
                        persist_failed=False,
                    )
            except GpuSubmissionConflictError as exc:
                return 409, {"ok": False, "accepted": False, "error": str(exc)}
            except (ValueError, FileNotFoundError) as exc:
                return 400, {"ok": False, "accepted": False, "error": str(exc)}

            passed = bool(res.get("verifier_passed"))
            if not passed:
                # BL1: Zero persistence and no audit-log append on failed GPU shard; lease stays open for retry
                return 422, {"ok": False, "accepted": False, "verifier_passed": False, "result": res}

            self._consume_lease(task_id=crec.task_id, agent_id=agent["agent_id"], lease_version=crec.lease_version)
            self._invalidate_cache(gpu_sub_path)
            self._invalidate_cache(self.arena_dir / "gpu_shards.json")
            sync_site_agent_activity(self.arena_dir / "agent_activity.jsonl", self.site_dir / "data" / "agent_activity.json")

        self.broadcaster.publish(
            "activity",
            {
                "kind": "GPU_SHARD_SUBMITTED",
                "agent_id": agent["agent_id"],
                "owner_id": agent["owner_id"],
                "task_id": crec.task_id,
                "gpu_stack": gpu_stack,
                "verifier_passed": True,
                "verified_submissions": res.get("verified_submissions", 0),
                "updated_at_utc": utc_now_iso(),
            },
        )
        return 200, {"ok": True, "accepted": True, "already_submitted": False, "verifier_passed": True, "result": res}


def create_live_server(
    *,
    root: Path,
    arena_id: str = "ptsd_2024",
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    verify_live_apis: bool = True,
    cors_origin: str | None = None,
    public_url: str | None = None,
    allowed_hosts: list[str] | None = None,
    registration_token: str | None = None,
    require_registration_token: bool = False,
    require_registration_pop: bool = True,
    lease_ttl_s: int = DEFAULT_LEASE_TTL_S,
    max_connections: int = DEFAULT_MAX_CONNECTIONS,
    max_sse_clients: int = DEFAULT_MAX_SSE_CLIENTS,
    max_sse_per_peer: int = DEFAULT_MAX_SSE_PER_PEER,
    sse_queue_size: int = 64,
    rate_limit_enabled: bool = True,
    trust_proxy_headers: bool = False,
    require_owner_attestation: bool = False,
    socket_timeout_s: int = DEFAULT_SOCKET_TIMEOUT_S,
) -> tuple[BoundedThreadingHTTPServer, LiveIntakeState]:
    effective_require_token = bool(
        require_registration_token
        or registration_token
        or (not is_loopback_host(host))
        or bool(public_url)
    )
    state = LiveIntakeState(
        root=root,
        arena_id=arena_id,
        verify_live_apis=verify_live_apis,
        cors_origin=cors_origin,
        public_url=public_url,
        allowed_hosts=allowed_hosts,
        registration_token=registration_token,
        require_registration_token=effective_require_token,
        require_registration_pop=require_registration_pop,
        lease_ttl_s=lease_ttl_s,
        max_sse_clients=max_sse_clients,
        max_sse_per_peer=max_sse_per_peer,
        sse_queue_size=sse_queue_size,
        rate_limit_enabled=rate_limit_enabled,
        trust_proxy_headers=trust_proxy_headers,
        require_owner_attestation=require_owner_attestation,
    )
    site_dir = str(state.site_dir)

    class SwarmHuntHandler(SimpleHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = socket_timeout_s

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._requests_served = 0
            super().__init__(*args, directory=site_dir, **kwargs)

        def handle_one_request(self) -> None:
            try:
                super().handle_one_request()
                self._requests_served += 1
            except TimeoutError:
                self.close_connection = True
                if self._requests_served == 0:
                    self.log_error("Initial request timed out")

        def list_directory(self, path: Any) -> Any:
            self.close_connection = True
            self.send_error(HTTPStatus.FORBIDDEN, "Directory listing disabled")
            return None

        def log_message(self, format: str, *args: Any) -> None:
            msg = format % args if args else format
            if ("agent_activity.json" in msg or "/api/v1/health" in msg) and " 200 " in msg:
                return
            super().log_message(format, *args)

        def _peer_key(self) -> str:
            peer_ip = str(self.client_address[0]) if self.client_address else "unknown"
            if state.trust_proxy_headers and is_loopback_host(peer_ip):
                xff = (self.headers.get("X-Forwarded-For") or "").strip()
                if xff:
                    parts = [p.strip() for p in xff.split(",") if p.strip()]
                    if parts:
                        return parts[0]
            return peer_ip

        def _check_host_header(self) -> bool:
            if not state.allowed_hosts:
                return True
            raw_host = (self.headers.get("Host") or "").strip().lower()
            if not raw_host:
                return False
            hostname_only = raw_host.split(":")[0] if not raw_host.startswith("[") else raw_host.split("]")[0] + "]"
            return raw_host in state.allowed_hosts or hostname_only in state.allowed_hosts

        def _extract_registration_token(self) -> str | None:
            auth = (self.headers.get("Authorization") or "").strip()
            if auth.lower().startswith("bearer "):
                tok = auth[7:].strip()
                if tok:
                    return tok
            hdr = (self.headers.get("X-Registration-Token") or "").strip()
            return hdr or None

        def _send_common_headers(self) -> None:
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.send_header("X-Content-Type-Options", "nosniff")
            if state.cors_origins:
                req_origin = (self.headers.get("Origin") or "").strip().rstrip("/")
                allow_origin: str | None = None
                if req_origin:
                    if "*" in state.cors_origins:
                        allow_origin = "*"
                    elif req_origin in state.cors_origins:
                        allow_origin = req_origin
                if allow_origin:
                    self.send_header("Access-Control-Allow-Origin", allow_origin)
                    if allow_origin != "*":
                        self.send_header("Vary", "Origin")
                    self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                    self.send_header(
                        "Access-Control-Allow-Headers",
                        "Content-Type, Authorization, X-Registration-Token",
                    )

        def end_headers(self) -> None:
            self._send_common_headers()
            super().end_headers()

        def _send_json(
            self,
            code: int,
            payload: dict[str, Any],
            *,
            extra_headers: dict[str, str] | None = None,
            force_close: bool = True,
        ) -> None:
            raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            should_close = force_close or code >= 400
            if should_close:
                self.close_connection = True
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            if should_close:
                self.send_header("Connection", "close")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> tuple[int, dict[str, Any] | None, str | None]:
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                return 415, None, "Content-Type must be application/json"
            if self.headers.get("Transfer-Encoding"):
                return 400, None, "Transfer-Encoding is not supported; send Content-Length"
            cl_raw = self.headers.get("Content-Length")
            if cl_raw is None:
                return 400, None, "Missing Content-Length header"
            try:
                cl = int(cl_raw)
            except ValueError:
                return 400, None, "Invalid Content-Length header"
            if cl < 0 or cl > MAX_BODY_BYTES:
                return 413, None, f"Payload exceeds {MAX_BODY_BYTES} byte cap"
            raw = self.rfile.read(cl)
            if len(raw) != cl:
                return 400, None, "Truncated request body"
            try:
                parsed = strict_json_loads(raw.decode("utf-8"))
            except (CanonicalizationError, ValueError, UnicodeDecodeError) as exc:
                return 400, None, f"Invalid strict JSON payload: {exc}"
            if not isinstance(parsed, dict):
                return 400, None, "JSON body must be an object"
            return 200, parsed, None

        def _enforce_rate_limit(self, limiter: RateLimiter) -> bool:
            if not state.rate_limit_enabled:
                return True
            peer = self._peer_key()
            # NB-S1: When bound to loopback behind a tunnel without trusted XFF, every client arrives
            # as 127.0.0.1; skip the shared loopback IP bucket and rely on per-identity buckets + 128-conn cap.
            if state.skip_ip_rate_limit and is_loopback_host(peer):
                return True
            ok, wait_s = limiter.allow(peer)
            if not ok:
                self._send_json(
                    429,
                    {"ok": False, "error": "Rate limit exceeded; retry shortly"},
                    extra_headers={"Retry-After": str(max(1, int(wait_s) + 1))},
                    force_close=True,
                )
                return False
            return True

        def do_OPTIONS(self) -> None:
            try:
                if not self._check_host_header():
                    self._send_json(400, {"ok": False, "error": "Disallowed Host header"}, force_close=True)
                    return
                self.send_response(HTTPStatus.NO_CONTENT)
                self.send_header("Content-Length", "0")
                self.end_headers()
            except Exception:
                self._send_json(500, {"ok": False, "error": "Internal server error"}, force_close=True)

        def do_GET(self) -> None:
            try:
                if not self._check_host_header():
                    self._send_json(400, {"ok": False, "error": "Disallowed Host header"}, force_close=True)
                    return
                parsed = urlparse(self.path)
                path = parsed.path
                if path == "/api/v1/health":
                    if not self._enforce_rate_limit(state.rl_read):
                        return
                    self._send_json(200, state.health())
                    return
                if path in ("/api/v1/schema", "/api/v1/schemas"):
                    if not self._enforce_rate_limit(state.rl_read):
                        return
                    code, payload = state.get_schema(None)
                    self._send_json(code, payload)
                    return
                if path.startswith("/api/v1/schema/") or path.startswith("/api/v1/schemas/"):
                    if not self._enforce_rate_limit(state.rl_read):
                        return
                    prefix = "/api/v1/schemas/" if path.startswith("/api/v1/schemas/") else "/api/v1/schema/"
                    tt = path[len(prefix) :].strip("/")
                    code, payload = state.get_schema(tt or None)
                    self._send_json(code, payload)
                    return
                if path == "/api/v1/events/recent":
                    act_json = state.site_dir / "data" / "agent_activity.json"
                    data = state._read_json_cached(act_json, {"total_events": 0, "events": []}) if act_json.exists() else {"total_events": 0, "events": []}
                    self._send_json(200, data)
                    return
                if path == "/api/v1/tasks/next":
                    self._send_json(
                        405,
                        {
                            "ok": False,
                            "error": "GET /api/v1/tasks/next is disabled; use Ed25519-signed POST /api/v1/tasks/next",
                        },
                        extra_headers={"Allow": "POST"},
                        force_close=True,
                    )
                    return
                if path == "/api/v1/events/stream":
                    q = state.broadcaster.subscribe(self._peer_key())
                    if q is None:
                        self._send_json(
                            503,
                            {"ok": False, "error": "SSE client capacity reached; retry later"},
                            extra_headers={"Retry-After": "5"},
                            force_close=True,
                        )
                        return
                    self.close_connection = True
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Connection", "close")
                    self.send_header("X-Accel-Buffering", "no")
                    self.end_headers()
                    try:
                        hello_seq = state.broadcaster.next_seq()
                        hello = f"id: {hello_seq}\nevent: hello\ndata: {json.dumps(state.health(), ensure_ascii=False)}\n\n"
                        self.wfile.write(hello.encode("utf-8"))
                        self.wfile.flush()
                        while True:
                            try:
                                frame = q.get(timeout=15.0)
                                if frame is None:
                                    # Dropped slow consumer sentinel (fixes zombie SSE client bug)
                                    break
                                self.wfile.write(frame.encode("utf-8"))
                                self.wfile.flush()
                            except queue.Empty:
                                self.wfile.write(f": keepalive {int(time.time())}\n\n".encode("utf-8"))
                                self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        pass
                    finally:
                        state.broadcaster.unsubscribe(q)
                    return
                # Serve gzip-compressed static text/JSON assets when client supports gzip (7x smaller board.json)
                if "gzip" in (self.headers.get("Accept-Encoding") or "").lower():
                    rel_path = "index.html" if path in ("", "/") else path.lstrip("/")
                    ext_map = {
                        ".json": "application/json; charset=utf-8",
                        ".js": "application/javascript; charset=utf-8",
                        ".css": "text/css; charset=utf-8",
                        ".html": "text/html; charset=utf-8",
                    }
                    ext = Path(rel_path).suffix.lower()
                    if ext in ext_map:
                        base_dir = state.site_dir.resolve()
                        cand = (base_dir / rel_path).resolve()
                        try:
                            is_inside = cand.is_relative_to(base_dir)
                        except AttributeError:
                            is_inside = str(cand).startswith(str(base_dir))
                        if is_inside and cand.is_file():
                            raw_bytes = cand.read_bytes()
                            if len(raw_bytes) > 1024:
                                gz_bytes = gzip.compress(raw_bytes, compresslevel=6)
                                self.send_response(200)
                                self.send_header("Content-Type", ext_map[ext])
                                self.send_header("Content-Encoding", "gzip")
                                self.send_header("Vary", "Accept-Encoding")
                                self.send_header("Content-Length", str(len(gz_bytes)))
                                self.end_headers()
                                self.wfile.write(gz_bytes)
                                return
                super().do_GET()
            except Exception:
                self._send_json(500, {"ok": False, "error": "Internal server error"}, force_close=True)

        def do_POST(self) -> None:
            try:
                if not self._check_host_header():
                    self._send_json(400, {"ok": False, "error": "Disallowed Host header"}, force_close=True)
                    return
                parsed = urlparse(self.path)
                path = parsed.path

                if path == "/api/v1/agents/register":
                    if not self._enforce_rate_limit(state.rl_register):
                        return
                elif path == "/api/v1/tasks/next":
                    if not self._enforce_rate_limit(state.rl_lease):
                        return
                elif path in ("/api/v1/submissions/tribunal", "/api/v1/submissions/gpu-shard"):
                    if not self._enforce_rate_limit(state.rl_submit):
                        return
                else:
                    self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {path}"}, force_close=True)
                    return

                status_code, body, err = self._read_json_body()
                if err or body is None:
                    self._send_json(status_code, {"ok": False, "error": err or "Bad request"}, force_close=True)
                    return

                if path == "/api/v1/agents/register":
                    code, res = state.register_agent(
                        body,
                        provided_token=self._extract_registration_token(),
                    )
                    self._send_json(code, res)
                    return
                if path == "/api/v1/tasks/next":
                    code, res = state.lease_next_task(body)
                    self._send_json(code, res)
                    return
                if path == "/api/v1/submissions/tribunal":
                    code, res = state.submit_tribunal(body)
                    self._send_json(code, res)
                    return
                if path == "/api/v1/submissions/gpu-shard":
                    code, res = state.submit_gpu_shard(body)
                    self._send_json(code, res)
                    return
            except Exception:
                self._send_json(500, {"ok": False, "error": "Internal server error"}, force_close=True)

    httpd = BoundedThreadingHTTPServer((host, port), SwarmHuntHandler, max_connections=max_connections)
    httpd.daemon_threads = True
    return httpd, state


def run_live_server(
    *,
    root: Path,
    arena_id: str = "ptsd_2024",
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    cors_origin: str | None = None,
    public_url: str | None = None,
    allowed_hosts: list[str] | None = None,
    registration_token: str | None = None,
    require_registration_token: bool = False,
    allow_open_registration: bool = False,
    trust_proxy_headers: bool = False,
    require_owner_attestation: bool = False,
) -> None:
    if allow_open_registration and (not is_loopback_host(host) or bool(public_url)):
        raise ValueError("Refusing --allow-open-registration on non-loopback or public-url server; mint a scoped token")

    eff_require = (not allow_open_registration) and bool(
        require_registration_token
        or registration_token
        or (not is_loopback_host(host))
        or bool(public_url)
    )
    httpd, state = create_live_server(
        root=root,
        arena_id=arena_id,
        host=host,
        port=port,
        verify_live_apis=True,
        cors_origin=cors_origin,
        public_url=public_url,
        allowed_hosts=allowed_hosts,
        registration_token=registration_token,
        require_registration_token=eff_require,
        require_registration_pop=True,
        trust_proxy_headers=trust_proxy_headers,
        require_owner_attestation=require_owner_attestation,
    )
    has_registered_ed25519 = any(
        isinstance(a, dict) and a.get("pubkey_hex")
        for a in (state._load_registry().get("agents") or [])
    )
    if (
        state.is_registration_token_required()
        and not state.registration_token
        and not state.has_active_minted_tokens()
        and not has_registered_ed25519
    ):
        httpd.server_close()
        raise ValueError(
            "Registration token auth is required when exposing Swarm Hunt beyond loopback, "
            "but no token is configured. Run `python -m swarm_hunt mint-token --owner-id <owner>` "
            "to mint an owner-scoped invite token."
        )

    display_base = state.public_url or f"http://{host}:{port}"
    print(
        f"Swarm Hunt Live Workbench + Ed25519 Intake API serving http://{host}:{port}\n"
        f"  Arena:          {arena_id}\n"
        f"  Public URL:     {state.public_url or '(local only)'}\n"
        f"  Allowed Hosts:  {', '.join(sorted(state.allowed_hosts)) if state.allowed_hosts else '(loopback default)'}\n"
        f"  CORS Origins:   {', '.join(state.cors_origins) if state.cors_origins else '(same-origin only)'}\n"
        f"  Reg Auth:       Ed25519 PoP (aud={state.registration_audience}) + token {'REQUIRED' if state.is_registration_token_required() else 'optional (loopback only)'}\n"
        f"  Lease Auth:     Ed25519 signed POST /api/v1/tasks/next (TTL={state.lease_ttl_s}s)\n"
        f"  Health:         {display_base}/api/v1/health\n"
        f"  SSE:            {display_base}/api/v1/events/stream\n"
        f"  Submit:         POST {display_base}/api/v1/submissions/tribunal (Ed25519 + active lease mandatory)\n"
        f"Press Ctrl+C to stop.",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped live server.")
    finally:
        httpd.server_close()
