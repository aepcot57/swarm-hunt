"""Zero-dependency External Agent Bridge (e.g., Grok Bot -> Swarm Hunt Live Ed25519 API).

Usage examples:
  # 0. Point at a local or HTTPS-tunneled Swarm Hunt server (default: http://127.0.0.1:8787)
  $env:SWARM_HUNT_BASE_URL = "https://desktop-63cv2q0.tailec5389.ts.net:8443"

  # 1. Verify the target is actually Swarm Hunt (fails loudly on wrong app/port)
  python scripts/grokbot_bridge.py health --base-url https://...

  # 2. Generate a private Ed25519 keypair (exclusive create, 0600 on POSIX — NEVER commit!)
  python scripts/grokbot_bridge.py keygen --owner grokbot --agent grokbot-v1 --out grokbot.key.json

  # 3. Register public key with fresh PoP (aud/iat/nonce) + out-of-band scoped token via env/stdin
  $env:SWARM_HUNT_REGISTRATION_TOKEN = "shreg_..."
  python scripts/grokbot_bridge.py register --base-url https://... --key grokbot.key.json --model-family xai

  # 4. Lease the next open Rung-3 tribunal task (Ed25519-signed POST /api/v1/tasks/next)
  python scripts/grokbot_bridge.py next-task --base-url https://... --key grokbot.key.json --out-lease lease.json

  # 5. Validate artifact against schema, seal (RFC 8785) + sign (Ed25519) + submit with lease_version
  python scripts/grokbot_bridge.py submit --base-url https://... --key grokbot.key.json --model-family xai --lease lease.json --artifact verdict.json

  # 6. Verify SSE event stream delivers the initial hello frame with id:
  python scripts/grokbot_bridge.py stream-check --base-url https://...
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import secrets
import socket
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from crosscheck_core.canonical import make_commit_reveal
from crosscheck_core.signing import (
    generate_ed25519_keypair,
    key_id_from_pubkey,
    sign_canonical_payload,
)
from swarm_hunt.tribunal import validate_artifact_shape

DEFAULT_BASE_URL = "http://127.0.0.1:8787"
COMMIT_SIGNATURE_DOMAIN = "swarm-hunt:commit:v1"
REGISTER_SIGNATURE_DOMAIN = "swarm-hunt:register:v1"
LEASE_SIGNATURE_DOMAIN = "swarm-hunt:lease:v1"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def resolve_base_url(cli_value: str | None) -> str:
    raw = (cli_value or os.environ.get("SWARM_HUNT_BASE_URL") or DEFAULT_BASE_URL).strip()
    if not raw:
        raw = DEFAULT_BASE_URL
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid Swarm Hunt base URL {raw!r} (expected http(s)://host[:port])")
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" and host not in LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing cleartext HTTP for non-loopback host {host!r}; use https:// for remote Swarm Hunt servers"
        )
    return raw.rstrip("/")


def _make_pinned_https_handler(resolve_ip: str) -> urllib.request.HTTPSHandler:
    """HTTPSHandler that connects to `resolve_ip` while preserving TLS SNI and cert validation."""
    ctx = ssl.create_default_context()

    class _PinnedHTTPSConnection(http.client.HTTPSConnection):
        def connect(self) -> None:
            raw_sock = socket.create_connection((resolve_ip, self.port), self.timeout, self.source_address)
            self.sock = ctx.wrap_socket(raw_sock, server_hostname=self.host)

    class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req: urllib.request.Request) -> Any:
            return self.do_open(_PinnedHTTPSConnection, req)

    return _PinnedHTTPSHandler(context=ctx)


def _opener_for_url(url: str, *, resolve_ip: str | None = None) -> urllib.request.OpenerDirector:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if resolve_ip and parsed.scheme == "https":
        return urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _make_pinned_https_handler(resolve_ip),
        )
    if host in LOOPBACK_HOSTS:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def _http_json(
    method: str,
    url: str,
    body: dict[str, Any] | None = None,
    *,
    extra_headers: dict[str, str] | None = None,
    timeout: int = 60,
    resolve_ip: str | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    opener = _opener_for_url(url, resolve_ip=resolve_ip)
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
            except Exception as exc:
                raise RuntimeError(
                    f"Non-JSON HTTP {resp.status} response from {url} (wrong service on this URL/port?)"
                ) from exc
            if not isinstance(parsed, dict):
                raise RuntimeError(f"Unexpected non-object JSON payload from {url}: {type(parsed).__name__}")
            return resp.status, parsed
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return exc.code, parsed
        except Exception:
            pass
        return exc.code, {"ok": False, "error": f"HTTP {exc.code} (non-JSON error response)"}


def verify_swarm_hunt_health(
    base_url: str,
    *,
    timeout: int = 15,
    resolve_ip: str | None = None,
    expected_arena: str | None = None,
) -> dict[str, Any]:
    """Fail loudly unless GET /api/v1/health returns Swarm Hunt's own payload shape."""
    url = f"{base_url.rstrip('/')}/api/v1/health"
    try:
        code, payload = _http_json("GET", url, timeout=timeout, resolve_ip=resolve_ip)
    except Exception as exc:
        raise RuntimeError(f"Swarm Hunt health check failed for {url}: {exc}") from exc

    if code != 200:
        raise RuntimeError(
            f"Swarm Hunt health check at {url} returned HTTP {code} (expected 200): {payload}"
        )

    bad_reasons: list[str] = []
    if payload.get("ok") is not True:
        bad_reasons.append(f"ok={payload.get('ok')!r} (expected True)")
    if payload.get("service") != "swarm-hunt":
        bad_reasons.append(f"service={payload.get('service')!r} (expected 'swarm-hunt')")
    if payload.get("mode") != "LIVE_INTAKE_ED25519":
        bad_reasons.append(f"mode={payload.get('mode')!r} (expected 'LIVE_INTAKE_ED25519')")
    if payload.get("ed25519_required") is not True:
        bad_reasons.append(f"ed25519_required={payload.get('ed25519_required')!r} (expected True)")
    if not isinstance(payload.get("arena_id"), str) or not str(payload.get("arena_id")).strip():
        bad_reasons.append("missing non-empty string 'arena_id'")
    if not isinstance(payload.get("registered_agents"), int):
        bad_reasons.append("missing integer 'registered_agents'")
    if not isinstance(payload.get("verified_submissions"), int):
        bad_reasons.append("missing integer 'verified_submissions'")

    if bad_reasons:
        raise RuntimeError(
            f"Refusing to proceed: {url} did not return Swarm Hunt's health payload shape "
            f"(wrong application on this port?): {'; '.join(bad_reasons)}"
        )
    if expected_arena and str(payload.get("arena_id")) != expected_arena.strip():
        raise RuntimeError(
            f"Arena safety guard triggered: server reports arena_id={payload.get('arena_id')!r}, "
            f"but --confirm-arena expected {expected_arena.strip()!r}"
        )
    return payload


def build_registration_payload(
    *,
    key_doc: dict[str, Any],
    arena_id: str,
    model_family: str,
    aud: str | None = None,
    iat: int | None = None,
    nonce: str | None = None,
) -> dict[str, Any]:
    """Build a /api/v1/agents/register body with fresh Ed25519 proof-of-key-ownership."""
    owner_id = str(key_doc["owner_id"]).strip()
    agent_id = str(key_doc["agent_id"]).strip()
    pubkey_hex = str(key_doc["pubkey_hex"]).strip().lower()
    mf = model_family.strip().lower()
    eff_aud = (aud or f"arena:{arena_id}").rstrip("/")
    eff_iat = int(time.time()) if iat is None else int(iat)
    eff_nonce = nonce or secrets.token_hex(16)
    claim = {
        "agent_id": agent_id,
        "arena_id": arena_id,
        "aud": eff_aud,
        "iat": eff_iat,
        "model_family": mf,
        "nonce": eff_nonce,
        "owner_id": owner_id,
        "pubkey_hex": pubkey_hex,
    }
    reg_sig = sign_canonical_payload(
        str(key_doc["seed_hex"]),
        claim,
        domain=REGISTER_SIGNATURE_DOMAIN,
    )
    return {
        "owner_id": owner_id,
        "agent_id": agent_id,
        "model_family": mf,
        "pubkey_hex": pubkey_hex,
        "aud": eff_aud,
        "iat": eff_iat,
        "nonce": eff_nonce,
        "registration_signature": reg_sig,
    }


def build_lease_payload(
    *,
    key_doc: dict[str, Any],
    arena_id: str,
    task_type: str = "",
    gene: str = "",
    ts: int | None = None,
    nonce: str | None = None,
) -> dict[str, Any]:
    """Build an Ed25519-signed POST /api/v1/tasks/next lease request payload."""
    agent_id = str(key_doc["agent_id"]).strip()
    eff_ts = int(time.time()) if ts is None else int(ts)
    eff_nonce = nonce or secrets.token_hex(16)
    claim = {
        "agent_id": agent_id,
        "arena_id": arena_id,
        "gene": gene.strip(),
        "method": "POST",
        "nonce": eff_nonce,
        "path": "/api/v1/tasks/next",
        "task_type": task_type.strip(),
        "ts": eff_ts,
    }
    lease_sig = sign_canonical_payload(
        str(key_doc["seed_hex"]),
        claim,
        domain=LEASE_SIGNATURE_DOMAIN,
    )
    return {
        "agent_id": agent_id,
        "task_type": task_type.strip(),
        "gene": gene.strip(),
        "ts": eff_ts,
        "nonce": eff_nonce,
        "lease_signature": lease_sig,
    }


def build_signed_envelope(
    *,
    key_doc: dict[str, Any],
    artifact: dict[str, Any],
    lease_version: int,
    expected_task: dict[str, Any] | None = None,
    validate_schema: bool = True,
) -> dict[str, Any]:
    """Validate artifact shape, then seal (RFC 8785) + sign (RFC 8032 Ed25519)."""
    if validate_schema:
        errs = validate_artifact_shape(artifact, expected_task=expected_task)
        if errs:
            raise ValueError("Artifact schema validation failed before signing: " + "; ".join(errs))
    task_id = str(artifact.get("task_id") or "").strip()
    if not task_id:
        raise ValueError("Artifact JSON must include non-empty 'task_id'")
    if isinstance(lease_version, bool) or not isinstance(lease_version, int) or lease_version < 1:
        raise ValueError("lease_version must be an integer >= 1 (obtained from POST /api/v1/tasks/next)")
    salt = secrets.token_hex(16)
    commit_rec, reveal_rec = make_commit_reveal(
        task_id=task_id,
        owner_id=str(key_doc["owner_id"]),
        agent_id=str(key_doc["agent_id"]),
        lease_version=lease_version,
        artifact=artifact,
        salt=salt,
    )
    commit_dict = commit_rec.to_dict()
    sig_block = sign_canonical_payload(
        str(key_doc["seed_hex"]),
        commit_dict,
        domain=COMMIT_SIGNATURE_DOMAIN,
    )
    return {
        "commit": commit_dict,
        "commit_signature": sig_block,
        "reveal": reveal_rec.to_dict(),
    }


def check_event_stream(base_url: str, *, timeout: int = 15, resolve_ip: str | None = None) -> dict[str, Any]:
    """Verify GET /api/v1/events/stream yields an SSE hello event with monotonic id."""
    url = f"{base_url.rstrip('/')}/api/v1/events/stream"
    req = urllib.request.Request(url, method="GET", headers={"Accept": "text/event-stream"})
    opener = _opener_for_url(url, resolve_ip=resolve_ip)
    event_id: str | None = None
    event_name: str | None = None
    data_line: str | None = None
    with opener.open(req, timeout=timeout) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if resp.status != 200 or "text/event-stream" not in ctype:
            raise RuntimeError(f"Unexpected SSE response from {url}: HTTP {resp.status}, Content-Type={ctype!r}")
        for _ in range(32):
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith("id:"):
                event_id = line.split(":", 1)[1].strip()
            elif line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_line = line.split(":", 1)[1].strip()
            elif line == "" and event_name and data_line is not None:
                break
    if not event_name or data_line is None:
        raise RuntimeError(f"SSE stream at {url} did not deliver a complete event frame")
    parsed = json.loads(data_line)
    return {"id": event_id, "event": event_name, "data": parsed}


def _add_base_url_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--base-url",
        "--server",
        dest="base_url",
        default=None,
        help=f"Swarm Hunt base URL (https:// required off-host; or SWARM_HUNT_BASE_URL; default {DEFAULT_BASE_URL})",
    )
    p.add_argument(
        "--resolve-ip",
        dest="resolve_ip",
        default=None,
        help="Optional IPv4/IPv6 address to dial for HTTPS while preserving SNI/cert verification (or SWARM_HUNT_RESOLVE_IP)",
    )
    p.add_argument(
        "--confirm-arena",
        dest="confirm_arena",
        default=None,
        help="Safety guard: refuse to proceed unless /api/v1/health reports this exact arena_id",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Grok Bot -> Swarm Hunt Live Ed25519 Client")
    _add_base_url_arg(parser)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_health = sub.add_parser("health", help="Verify GET /api/v1/health returns Swarm Hunt's payload shape")
    _add_base_url_arg(p_health)

    p_sse = sub.add_parser("stream-check", help="Verify GET /api/v1/events/stream delivers SSE frames")
    _add_base_url_arg(p_sse)

    p_kg = sub.add_parser("keygen", help="Generate Ed25519 keypair JSON (exclusive create, 0600 on POSIX)")
    p_kg.add_argument("--owner", required=True)
    p_kg.add_argument("--agent", required=True)
    p_kg.add_argument("--out", type=Path, required=True)
    p_kg.add_argument("--force", action="store_true", help="Overwrite an existing key file")

    p_reg = sub.add_parser("register", help="Register Ed25519 public key with fresh proof-of-possession")
    _add_base_url_arg(p_reg)
    p_reg.add_argument("--key", type=Path, required=True)
    p_reg.add_argument("--model-family", default="xai")
    p_reg.add_argument(
        "--registration-token",
        default=None,
        help="Out-of-band registration token (prefer SWARM_HUNT_REGISTRATION_TOKEN env var or --registration-token-stdin)",
    )
    p_reg.add_argument(
        "--registration-token-stdin",
        action="store_true",
        help="Read registration token from stdin (avoids exposing token in process list)",
    )

    p_next = sub.add_parser("next-task", help="Lease next open tribunal task via signed POST /api/v1/tasks/next")
    _add_base_url_arg(p_next)
    p_next.add_argument("--key", type=Path, required=True, help="Agent Ed25519 keypair JSON")
    p_next.add_argument("--task-type", default="")
    p_next.add_argument("--gene", default="")
    p_next.add_argument("--out-lease", type=Path, default=None, help="Optional path to save leased task + lease_version JSON")

    p_sub = sub.add_parser("submit", help="Validate, sign & submit a verdict artifact JSON to /api/v1/submissions/tribunal")
    _add_base_url_arg(p_sub)
    p_sub.add_argument("--key", type=Path, required=True)
    p_sub.add_argument("--model-family", default="xai")
    p_sub.add_argument("--artifact", type=Path, required=True)
    p_sub.add_argument("--lease", type=Path, default=None, help="Lease JSON saved by next-task --out-lease")
    p_sub.add_argument("--lease-version", type=int, default=None, help="Active lease_version integer (if --lease omitted)")
    p_sub.add_argument("--dry-run", action="store_true", help="Validate schema and sign envelope locally without POSTing")

    args = parser.parse_args(argv)
    if args.cmd == "keygen":
        seed_hex, pub_hex = generate_ed25519_keypair()
        kid = key_id_from_pubkey(pub_hex)
        doc = {
            "algorithm": "Ed25519-RFC8032",
            "owner_id": args.owner,
            "agent_id": args.agent,
            "key_id": kid,
            "pubkey_hex": pub_hex,
            "seed_hex": seed_hex,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        mode = "w" if args.force else "x"
        try:
            with args.out.open(mode, encoding="utf-8") as fh:
                fh.write(json.dumps(doc, indent=2) + "\n")
        except FileExistsError:
            print(f"ERROR: Key file already exists: {args.out} (pass --force to overwrite)", file=sys.stderr)
            return 1
        if os.name != "nt":
            try:
                os.chmod(args.out, 0o600)
            except OSError:
                pass
        print(f"Wrote Ed25519 keypair -> {args.out} (key_id={kid}, pubkey={pub_hex[:16]}...)")
        return 0

    resolve_ip = (args.resolve_ip or os.environ.get("SWARM_HUNT_RESOLVE_IP") or "").strip() or None
    try:
        base_url = resolve_base_url(args.base_url)
        health = verify_swarm_hunt_health(
            base_url,
            resolve_ip=resolve_ip,
            expected_arena=args.confirm_arena,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.cmd == "health":
        print(f"HTTP 200: {json.dumps(health, indent=2)}")
        return 0

    if args.cmd == "stream-check":
        try:
            frame = check_event_stream(base_url, resolve_ip=resolve_ip)
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(f"SSE OK: {json.dumps(frame, indent=2)}")
        return 0

    if args.cmd == "register":
        key_doc = json.loads(args.key.read_text(encoding="utf-8"))
        aud = str(health.get("registration_audience") or health.get("public_url") or f"arena:{health['arena_id']}")
        payload = build_registration_payload(
            key_doc=key_doc,
            arena_id=str(health["arena_id"]),
            model_family=args.model_family,
            aud=aud,
        )
        token = ""
        if args.registration_token_stdin:
            token = sys.stdin.readline().strip()
        elif args.registration_token:
            token = args.registration_token.strip()
        else:
            token = os.environ.get("SWARM_HUNT_REGISTRATION_TOKEN", "").strip()
        extra_headers = {"X-Registration-Token": token} if token else None
        code, res = _http_json(
            "POST",
            f"{base_url}/api/v1/agents/register",
            payload,
            extra_headers=extra_headers,
            resolve_ip=resolve_ip,
        )
        print(f"HTTP {code}: {json.dumps(res, indent=2)}")
        return 0 if code in (200, 201) else 1

    if args.cmd == "next-task":
        key_doc = json.loads(args.key.read_text(encoding="utf-8"))
        payload = build_lease_payload(
            key_doc=key_doc,
            arena_id=str(health["arena_id"]),
            task_type=args.task_type,
            gene=args.gene,
        )
        code, res = _http_json("POST", f"{base_url}/api/v1/tasks/next", payload, resolve_ip=resolve_ip)
        if code == 200 and args.out_lease and res.get("lease"):
            args.out_lease.parent.mkdir(parents=True, exist_ok=True)
            args.out_lease.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"HTTP {code}: {json.dumps(res, indent=2)}")
        return 0 if code == 200 else 1

    if args.cmd == "submit":
        key_doc = json.loads(args.key.read_text(encoding="utf-8"))
        artifact = json.loads(args.artifact.read_text(encoding="utf-8"))
        expected_task: dict[str, Any] | None = None
        lease_ver: int | None = args.lease_version
        if args.lease is not None:
            lease_doc = json.loads(args.lease.read_text(encoding="utf-8"))
            expected_task = lease_doc.get("task")
            if lease_ver is None:
                lease_ver = int((lease_doc.get("lease") or {}).get("lease_version", 0))
        if lease_ver is None or lease_ver < 1:
            print("ERROR: Must provide --lease <lease.json> or --lease-version <int >= 1>", file=sys.stderr)
            return 2
        try:
            env = build_signed_envelope(
                key_doc=key_doc,
                artifact=artifact,
                lease_version=lease_ver,
                expected_task=expected_task,
                validate_schema=True,
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        if args.dry_run:
            print(
                f"DRY RUN OK (arena={health['arena_id']}, lease_version={lease_ver}, "
                f"commit_sha256={env['commit']['commit_sha256'][:16]}...)"
            )
            return 0
        code, res = _http_json(
            "POST",
            f"{base_url}/api/v1/submissions/tribunal",
            {"model_family": args.model_family, "envelope": env},
            resolve_ip=resolve_ip,
        )
        print(f"HTTP {code}: {json.dumps(res, indent=2)}")
        return 0 if code == 200 and res.get("accepted") else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
