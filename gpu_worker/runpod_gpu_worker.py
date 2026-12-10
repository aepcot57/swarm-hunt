"""Standalone Live-API CUDA GPU Shard Worker for RunPod / Vast.ai / Linux CUDA Boxes.

Security & reproducibility guarantees (Round 9 hardened):
  - Works completely standalone in a single flat directory containing only:
      runpod_gpu_worker.py, canonical.py, signing.py
  - Pinned GNINA v1.3.3 binary verified by exact SHA-256 before chmod/execution (no PATH trust, no v1.3.2 fallback).
  - Pinned PyPI wheels installed strictly with `--require-hashes --no-deps --only-binary=:all:` (rdkit + CUDA 12 libs).
  - Strict allowlist environment scrubbing for all subprocesses (never passes SWARM_HUNT_REGISTRATION_TOKEN or RUNPOD_API_KEY).
  - Wall-clock GNINA timeout enforced via reader thread + proc.wait(timeout=...) (fires even on silent hang).
  - Atomic 0600 key creation via os.open(..., O_CREAT | O_EXCL, 0o600).
  - Pure finite CNNaffinity (pK) scoring only (never mixes CNNscore/Vina scales or NaN/Inf into ligand_scores).
  - Strict regex validation on server-supplied pdb_id, chain_id, ligand_resname, and shard_id.

Usage on RunPod (or any Linux CUDA GPU pod):
  export SWARM_HUNT_REGISTRATION_TOKEN="shreg_..."
  python3 runpod_gpu_worker.py \
    --base-url https://desktop-63cv2q0.tailec5389.ts.net:8443 \
    --owner grokbot-runpod \
    --agent grokbot-runpod-gpu1 \
    --model-family cuda_gnina_v1 \
    --gene GRM8 \
    --key /workspace/gpu_worker.key.json
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import re
import secrets
import shlex
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Allow importing canonical.py / signing.py either from repo src/ or flat standalone directory
_HERE = Path(__file__).resolve().parent
for _cand in (_HERE.parent / "src", _HERE):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

try:
    from crosscheck_core.canonical import canonical_json_bytes, compute_commit_hash, sha256_hex
    from crosscheck_core.signing import generate_ed25519_keypair, key_id_from_pubkey, sign_canonical_payload
except ImportError:
    from canonical import canonical_json_bytes, compute_commit_hash, sha256_hex  # type: ignore[no-redef]
    from signing import generate_ed25519_keypair, key_id_from_pubkey, sign_canonical_payload  # type: ignore[no-redef]

COMMIT_SIGNATURE_DOMAIN = "swarm-hunt:commit:v1"
REGISTER_SIGNATURE_DOMAIN = "swarm-hunt:register:v1"
LEASE_SIGNATURE_DOMAIN = "swarm-hunt:lease:v1"

# Strict pinned GNINA v1.3.3 static CUDA 12.8 binary + official SHA-256 (verified 2026-12-09)
GNINA_VERSION = "v1.3.3"
GNINA_URL = "https://github.com/gnina/gnina/releases/download/v1.3.3/gnina.cuda12.8.static"
GNINA_SHA256 = "3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172"

# Exact PyPI manylinux x86_64 wheel hashes (--require-hashes --no-deps --only-binary=:all:)
PINNED_RDKIT_REQ = """\
rdkit==2026.9.2 \\
    --hash=sha256:565a804b0313528663f042d15ff0f23c3b372292221e94c83b89bbb807ac548a \\
    --hash=sha256:88482f282238b0c18afac5070212de6a1f1f7a783ed20cf572fc31d2ae9bc785 \\
    --hash=sha256:88a601d6627ca197e8cba0a1aae492f100e114b5eda739b27322514c39c39b92 \\
    --hash=sha256:d01598fffdcd48088661c57f97ba333d45ac5fd57ef69f649fd46eb5cb2453db
"""

PINNED_CUDA12_REQ = """\
nvidia-cuda-runtime-cu12==12.9.79 \\
    --hash=sha256:25bba2dfb01d48a9b59ca474a1ac43c6ebf7011f1b0b8cc44f54eb6ac48a96c3
nvidia-cuda-nvrtc-cu12==12.9.86 \\
    --hash=sha256:210cf05005a447e29214e9ce50851e83fc5f4358df8b453155d5e1918094dcb4
nvidia-nvtx-cu12==12.9.79 \\
    --hash=sha256:fec150986817f2b4e7eed72ed059f2dcb9ba3856b9a96134e448eac946a6952f
nvidia-cudnn-cu12==9.29.0.40 \\
    --hash=sha256:d9b9184290e7f9997bcd7ccaef4e992f7f736e0717755bbd6002afac611e97aa
nvidia-cublas-cu12==12.9.3.13 \\
    --hash=sha256:d7d51055f161b317c7105ddaae90e71eda059026074ffef93cf7cde2886bfe72
nvidia-cusparse-cu12==12.5.10.65 \\
    --hash=sha256:73060ce019ac064a057267c585bf1fd5a353734151f87472ff02b2c5c9984e78
nvidia-curand-cu12==10.3.10.19 \\
    --hash=sha256:49b274db4780d421bd2ccd362e1415c13887c53c214f0d4b761752b8f9f6aa1e
nvidia-cusolver-cu12==11.7.5.82 \\
    --hash=sha256:15da72d1340d29b5b3cf3fd100e3cd53421dde36002eda6ed93811af63c40d88
nvidia-cufft-cu12==11.4.1.4 \\
    --hash=sha256:c67884f2a7d276b4b80eb56a79322a95df592ae5e765cf1243693365ccab4e28
nvidia-nvjitlink-cu12==12.9.86 \\
    --hash=sha256:e3f1171dbdc83c5932a45f0f4c99180a70de9bd2718c1ab77d14104f6d7147f9
"""

SDF_TAG_RE = re.compile(r"^>\s+<([^>]+)>")
PDB_ID_RE = re.compile(r"^[0-9A-Z]{4}$")
SHARD_ID_RE = re.compile(r"^[A-Za-z0-9_:.-]{3,128}$")
CHAIN_RE = re.compile(r"^[A-Za-z0-9]{1,4}$")
RESNAME_RE = re.compile(r"^[A-Za-z0-9]{1,8}$")

# Strict allowlist of env vars passed to pip/gnina subprocesses (strips RUNPOD_API_KEY & registration tokens!)
SUBPROCESS_ENV_ALLOWLIST = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "TEMP",
    "TMP",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "NVIDIA_DRIVER_CAPABILITIES",
    "PIP_CACHE_DIR",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "SYSTEMROOT",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC] {msg}", flush=True)


def scrubbed_subprocess_env(*, extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return a strictly allowlisted environment for child processes (zero tokens/API keys inherited)."""
    env = {k: os.environ[k] for k in SUBPROCESS_ENV_ALLOWLIST if k in os.environ}
    if extra:
        env.update(extra)
    return env


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def _make_pinned_https_handler(resolve_ip: str) -> urllib.request.HTTPSHandler:
    ctx = ssl.create_default_context()

    class _PinnedHTTPSConnection(http.client.HTTPSConnection):
        def connect(self) -> None:
            raw_sock = socket.create_connection((resolve_ip, self.port), self.timeout, self.source_address)
            self.sock = ctx.wrap_socket(raw_sock, server_hostname=self.host)

    class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req: urllib.request.Request) -> Any:
            return self.do_open(_PinnedHTTPSConnection, req)

    return _PinnedHTTPSHandler(context=ctx)


def _opener(url: str, resolve_ip: str | None = None) -> urllib.request.OpenerDirector:
    parsed = urllib.parse.urlparse(url)
    if resolve_ip and parsed.scheme == "https":
        return urllib.request.build_opener(urllib.request.ProxyHandler({}), _make_pinned_https_handler(resolve_ip))
    if (parsed.hostname or "").lower() in ("127.0.0.1", "localhost", "::1"):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def http_json(
    method: str,
    url: str,
    body: dict[str, Any] | None = None,
    *,
    headers: dict[str, str] | None = None,
    resolve_ip: str | None = None,
    timeout: int = 60,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    hdrs = {"Accept": "application/json", "User-Agent": "swarm-hunt-runpod-worker/0.2"}
    if data is not None:
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    opener = _opener(url, resolve_ip=resolve_ip)
    try:
        with opener.open(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, {"ok": False, "error": raw[:500]}


def download_file(url: str, dest: Path, *, expected_sha256: str | None = None, timeout: int = 300) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if expected_sha256 is None:
            return dest
        actual = file_sha256(dest)
        if actual == expected_sha256.lower():
            return dest
        log(f"Cached {dest.name} SHA-256 mismatch ({actual[:12]} != {expected_sha256[:12]}); re-downloading...")
        dest.unlink()

    req = urllib.request.Request(url, headers={"User-Agent": "swarm-hunt-runpod-worker/0.2"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as fh:
        shutil.copyfileobj(resp, fh, length=2 * 1024 * 1024)
    if expected_sha256 is not None:
        actual = file_sha256(tmp)
        if actual != expected_sha256.lower():
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 verification FAILED for {url}: got {actual}, expected {expected_sha256}")
    tmp.replace(dest)
    return dest


def load_or_create_key(key_path: Path, *, owner: str, agent: str) -> tuple[dict[str, Any], bool]:
    """Load existing key or atomically create a 0600 Ed25519 keypair (returns (doc, is_new))."""
    if key_path.exists():
        doc = json.loads(key_path.read_text(encoding="utf-8"))
        if doc.get("owner_id") != owner or doc.get("agent_id") != agent:
            raise ValueError(f"Key file {key_path} belongs to {doc.get('owner_id')}/{doc.get('agent_id')}, not {owner}/{agent}")
        return doc, False

    seed_hex, pub_hex = generate_ed25519_keypair()
    doc = {
        "algorithm": "Ed25519-RFC8032",
        "owner_id": owner,
        "agent_id": agent,
        "key_id": key_id_from_pubkey(pub_hex),
        "pubkey_hex": pub_hex,
        "seed_hex": seed_hex,
    }
    key_path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(doc, indent=2) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(str(key_path), flags, 0o600)
    try:
        os.write(fd, raw)
    finally:
        os.close(fd)
    log(f"Atomically created 0600 Ed25519 keypair -> {key_path} (key_id={doc['key_id']})")
    return doc, True


def setup_cuda_gnina(work_dir: Path, *, skip_setup: bool = False) -> tuple[dict[str, str], dict[str, Any]]:
    clean_env = scrubbed_subprocess_env()
    gpu_proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    gpu_info = gpu_proc.stdout.strip() if gpu_proc.returncode == 0 else "NO_GPU_DETECTED"
    log(f"Host GPU: {gpu_info}")

    if not skip_setup:
        # NB-R4: rdkit --no-deps relies on base-image numpy + Pillow (fast-fail before 700 MB GNINA download)
        dep_chk = subprocess.run([sys.executable, "-c", "import numpy, PIL"], env=clean_env, capture_output=True, text=True)
        if dep_chk.returncode != 0:
            raise RuntimeError(
                "Missing required base-image runtime deps (numpy and/or Pillow) for hash-pinned `rdkit --no-deps`. "
                "Use a PyTorch CUDA image (Python 3.10-3.13 x86_64) with numpy + Pillow preinstalled "
                "(verified on runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04)."
            )
        if subprocess.run([sys.executable, "-c", "import rdkit"], env=clean_env, capture_output=True).returncode != 0:
            req_rdkit = work_dir / "req_rdkit_pinned.txt"
            req_rdkit.write_text(PINNED_RDKIT_REQ, encoding="utf-8")
            log("Installing hash-pinned rdkit==2026.9.2 wheel (--require-hashes --no-deps)...")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "-q",
                    "--no-deps",
                    "--only-binary=:all:",
                    "--require-hashes",
                    "-r",
                    str(req_rdkit),
                ],
                env=clean_env,
                check=True,
                timeout=300,
            )

    cu12_dir = work_dir / "cu12_libs"
    cu12_dir.mkdir(parents=True, exist_ok=True)
    if not skip_setup and not list(cu12_dir.glob("nvidia/cuda_runtime/lib/libcudart.so.12*")):
        req_cu12 = work_dir / "req_cuda12_pinned.txt"
        req_cu12.write_text(PINNED_CUDA12_REQ, encoding="utf-8")
        log("Installing hash-pinned CUDA 12 runtime + cuDNN wheels (--require-hashes --no-deps)...")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--no-deps",
                "--only-binary=:all:",
                "--require-hashes",
                "--target",
                str(cu12_dir),
                "-r",
                str(req_cu12),
            ],
            env=clean_env,
            check=True,
            timeout=300,
        )

    ld_dirs = [str(d) for d in sorted(cu12_dir.glob("nvidia/*/lib")) if d.is_dir()]
    ld_dirs.extend(str(d) for d in sorted(Path("/usr/local").glob("cuda-12*/lib64")) if d.is_dir())
    gnina_env = scrubbed_subprocess_env(extra={"LD_LIBRARY_PATH": ":".join(ld_dirs)})

    # Always verify exact SHA-256 of GNINA v1.3.3 before chmod/execution (never trust PATH or unverified cache)
    gnina_bin = work_dir / f"gnina.{GNINA_VERSION}.cuda12.8.static"
    download_file(GNINA_URL, gnina_bin, expected_sha256=GNINA_SHA256, timeout=300)
    if file_sha256(gnina_bin) != GNINA_SHA256:
        raise RuntimeError(f"GNINA binary SHA-256 verification failed for {gnina_bin}")
    gnina_bin.chmod(0o755)

    res = subprocess.run([str(gnina_bin), "--version"], env=gnina_env, capture_output=True, text=True, timeout=30)
    if res.returncode != 0:
        raise RuntimeError(f"Verified GNINA {GNINA_VERSION} failed --version (rc={res.returncode}): {res.stderr[:300]}")
    gnina_ver = f"{(res.stdout + ' ' + res.stderr).strip().splitlines()[0]} ({GNINA_VERSION}, sha256={GNINA_SHA256[:12]}...)"
    log(f"GNINA verified & ready: {gnina_ver}")
    return gnina_env, {"gpu": gpu_info, "gnina_bin": str(gnina_bin), "gnina_version": gnina_ver, "gnina_sha256": GNINA_SHA256}


def _format_pdb_atom(
    rec_type: str,
    serial: int,
    atom_name: str,
    res_name: str,
    chain_id: str,
    res_seq: int,
    x: float,
    y: float,
    z: float,
    occ: float = 1.0,
    bfac: float = 0.0,
    elem: str = "",
) -> str:
    aname = atom_name.strip()[:4]
    aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
    rname = res_name.strip()[:3]
    ch = (chain_id.strip() or "A")[0]
    el = (elem.strip().upper() or "".join(c for c in aname if c.isalpha())[:1])[:2]
    return (
        f"{rec_type:<6s}{serial % 100000:5d} {aname_fmt} {rname:>3s} {ch:1s}{res_seq % 10000:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{bfac:6.2f}          {el:>2s}\n"
    )


def extract_from_mmcif(
    cif_path: Path,
    *,
    chain_id: str,
    ligand_resname: str,
    receptor_out: Path,
    ligand_out: Path,
) -> dict[str, int]:
    lines = cif_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    col_names: list[str] = []
    i, n = 0, len(lines)
    while i < n:
        if lines[i].strip() == "loop_":
            j = i + 1
            cols: list[str] = []
            while j < n and lines[j].strip().startswith("_"):
                cols.append(lines[j].strip())
                j += 1
            if cols and cols[0].startswith("_atom_site."):
                col_names = cols
                i = j
                break
        i += 1
    if not col_names:
        raise RuntimeError(f"No _atom_site loop in {cif_path.name}")
    idx = {c: k for k, c in enumerate(col_names)}
    i_grp = idx.get("_atom_site.group_PDB", 0)
    i_elem = idx.get("_atom_site.type_symbol", 2)
    i_atom = idx.get("_atom_site.auth_atom_id", idx.get("_atom_site.label_atom_id", 3))
    i_alt = idx.get("_atom_site.label_alt_id", 4)
    i_lcomp = idx.get("_atom_site.label_comp_id", 5)
    i_acomp = idx.get("_atom_site.auth_comp_id", i_lcomp)
    i_lasym = idx.get("_atom_site.label_asym_id", 6)
    i_aasym = idx.get("_atom_site.auth_asym_id", i_lasym)
    i_aseq = idx.get("_atom_site.auth_seq_id", idx.get("_atom_site.label_seq_id", 8))
    i_x, i_y, i_z = idx.get("_atom_site.Cartn_x", 10), idx.get("_atom_site.Cartn_y", 11), idx.get("_atom_site.Cartn_z", 12)
    i_occ, i_bfac, i_mod = idx.get("_atom_site.occupancy"), idx.get("_atom_site.B_iso_or_equiv"), idx.get("_atom_site.pdbx_PDB_model_num")
    min_cols = max(i_grp, i_elem, i_atom, i_alt, i_lcomp, i_acomp, i_lasym, i_aasym, i_aseq, i_x, i_y, i_z) + 1

    rec_lines: list[str] = []
    lig_lines: list[str] = []
    target_lig = ligand_resname.strip().upper()
    norm_lig = "LIG" if len(target_lig) > 3 else target_lig
    while i < n:
        ln = lines[i].strip()
        i += 1
        if not ln or ln.startswith("#") or ln.startswith("_") or ln == "loop_":
            if rec_lines or lig_lines:
                break
            continue
        if not ln.startswith(("ATOM", "HETATM")):
            if rec_lines or lig_lines:
                break
            continue
        toks = shlex.split(ln) if ("'" in ln or '"' in ln) else ln.split()
        if len(toks) < min_cols:
            continue
        if i_mod is not None and i_mod < len(toks) and toks[i_mod] not in ("1", ".", "?"):
            continue
        if toks[i_alt] not in (".", "?", "A", "1"):
            continue
        auth_ch, label_ch = toks[i_aasym], toks[i_lasym]
        if auth_ch != chain_id and label_ch != chain_id:
            continue
        grp = toks[i_grp].upper()
        comp_a, comp_l = toks[i_acomp].upper(), toks[i_lcomp].upper()
        try:
            x, y, z = float(toks[i_x]), float(toks[i_y]), float(toks[i_z])
            occ = float(toks[i_occ]) if (i_occ is not None and i_occ < len(toks) and toks[i_occ] not in (".", "?")) else 1.0
            bfac = float(toks[i_bfac]) if (i_bfac is not None and i_bfac < len(toks) and toks[i_bfac] not in (".", "?")) else 0.0
            rseq = int(toks[i_aseq]) if toks[i_aseq].lstrip("-").isdigit() else 1
        except ValueError:
            continue
        if grp == "ATOM" and auth_ch == chain_id:
            rec_lines.append(_format_pdb_atom("ATOM", len(rec_lines) + 1, toks[i_atom], comp_a, chain_id, rseq, x, y, z, occ, bfac, toks[i_elem]))
        elif grp == "HETATM" and (comp_a == target_lig or comp_l == target_lig):
            lig_lines.append(_format_pdb_atom("HETATM", len(lig_lines) + 1, toks[i_atom], norm_lig, chain_id, rseq, x, y, z, occ, bfac, toks[i_elem]))
    receptor_out.write_text("".join(rec_lines) + "END\n", encoding="utf-8")
    ligand_out.write_text("".join(lig_lines) + "END\n", encoding="utf-8")
    if not rec_lines or not lig_lines:
        raise RuntimeError(f"Extraction empty: rec_atoms={len(rec_lines)}, lig_atoms={len(lig_lines)}")
    return {"receptor_atoms": len(rec_lines), "autobox_ligand_atoms": len(lig_lines)}


def _prep_one_ligand(item: tuple[str, str]) -> tuple[str, str | None]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    oid, smi = item
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return oid, None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.useSmallRingTorsions = True
    rc = AllChem.EmbedMolecule(mol, params)
    if rc != 0:
        params_rnd = AllChem.ETKDGv3()
        params_rnd.randomSeed = 42
        params_rnd.useRandomCoords = True
        params_rnd.maxIterations = 2000
        rc = AllChem.EmbedMolecule(mol, params_rnd)
    if rc != 0:
        return oid, None
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
            if props is not None:
                ff = AllChem.MMFFGetMoleculeForceField(mol, props)
                if ff is not None:
                    ff.Minimize(maxIts=500)
        else:
            ff = AllChem.UFFGetMoleculeForceField(mol)
            if ff is not None:
                ff.Minimize(maxIts=500)
    except Exception:
        pass
    mol.SetProp("_Name", oid)
    return oid, Chem.MolToMolBlock(mol) + f">  <opaque_id>\n{oid}\n\n$$$$\n"


def parse_gnina_sdf(sdf_path: Path) -> tuple[dict[str, float], dict[str, dict[str, float]], list[str]]:
    """Parse finite GNINA CNNaffinity (pK) scores strictly — never mixes CNNscore/Vina or NaN/Inf."""
    details: dict[str, dict[str, float]] = {}
    skipped_non_finite: list[str] = []
    for rec in sdf_path.read_text(encoding="utf-8", errors="replace").split("$$$$"):
        lines = [ln.strip() for ln in rec.splitlines() if ln.strip()]
        if not lines:
            continue
        title = lines[0]
        props: dict[str, float] = {}
        had_non_finite = False
        for idx, ln in enumerate(lines):
            m = SDF_TAG_RE.match(ln)
            if m and idx + 1 < len(lines):
                tag = m.group(1).strip()
                if tag in ("CNNaffinity", "CNNscore", "minimizedAffinity"):
                    try:
                        val = float(lines[idx + 1])
                    except ValueError:
                        had_non_finite = True
                        continue
                    if not math.isfinite(val):
                        had_non_finite = True
                        continue
                    props[tag] = val
        if "CNNaffinity" not in props:
            if had_non_finite and title not in skipped_non_finite:
                skipped_non_finite.append(title)
            continue
        aff = props["CNNaffinity"]
        prev = details.get(title)
        if prev is None or aff > prev["cnn_affinity"]:
            row: dict[str, float] = {"cnn_affinity": round(aff, 4)}
            if "CNNscore" in props:
                row["cnn_score"] = round(props["CNNscore"], 4)
            if "minimizedAffinity" in props:
                row["vina_affinity_kcal"] = round(props["minimizedAffinity"], 4)
            details[title] = row
    scores = {t: d["cnn_affinity"] for t, d in details.items()}
    return scores, details, skipped_non_finite


def run_gnina_streaming(cmd: list[str], *, env: dict[str, str], total_ligands: int, timeout: int = 900) -> None:
    """Run GNINA with a hard wall-clock timeout enforced even if stdout stalls silently."""
    log(f"$ {' '.join(cmd)}")
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail: list[str] = []
    done_box = [0]

    def _drain() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.rstrip()
            if s:
                tail.append(s)
                if len(tail) > 60:
                    tail.pop(0)
            if "Using random seed:" in s:
                done_box[0] += 1
                d = done_box[0]
                if d == 1 or d % 10 == 0 or d == total_ligands:
                    log(f"  [GNINA] {d}/{total_ligands} ligands started ({time.perf_counter() - t0:.1f}s elapsed)")

    reader = threading.Thread(target=_drain, daemon=True)
    reader.start()
    try:
        rc = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=15)
        except Exception:
            pass
        raise TimeoutError(f"GNINA exceeded hard wall-clock timeout ({timeout}s; ligands started={done_box[0]})")
    reader.join(timeout=10)
    if rc != 0:
        raise RuntimeError(f"GNINA failed rc={rc}:\n" + "\n".join(tail[-25:]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Swarm Hunt Hardened RunPod/Linux CUDA GPU Shard Worker")
    parser.add_argument("--base-url", required=True, help="Live Swarm Hunt HTTPS base URL")
    parser.add_argument("--resolve-ip", default=None, help="Optional IPv4/IPv6 pin while preserving TLS SNI")
    parser.add_argument("--owner", required=True, help="Operator-attested owner_id")
    parser.add_argument("--agent", required=True, help="GPU worker agent_id")
    parser.add_argument("--model-family", default="cuda_gnina_v1", help="Operator-attested model_family (default cuda_gnina_v1)")
    parser.add_argument("--gene", default="GRM8", help="Target gene filter for GPU_SHARD lease (default GRM8)")
    parser.add_argument("--key", type=Path, default=Path("gpu_worker.key.json"), help="Path to Ed25519 keypair JSON")
    parser.add_argument("--work-dir", type=Path, default=Path("./swarm_gpu_run"), help="Working directory")
    parser.add_argument("--exhaustiveness", type=int, default=4, help="GNINA exhaustiveness (default 4)")
    parser.add_argument("--cpu", type=int, default=min(8, os.cpu_count() or 4), help="CPU threads for GNINA")
    parser.add_argument("--gnina-timeout", type=int, default=900, help="Hard wall-clock timeout for GNINA in seconds (default 900)")
    parser.add_argument("--skip-setup", action="store_true", help="Skip hash-pinned wheel installation check")
    parser.add_argument("--dry-run", action="store_true", help="Dock & seal locally without POSTing submission")
    args = parser.parse_args(argv)

    base = args.base_url.rstrip("/")
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # NB-8: Fail fast before burning pod time if registering a brand-new key without a token
    token = os.environ.get("SWARM_HUNT_REGISTRATION_TOKEN", "").strip()
    if not args.key.exists() and not token:
        raise RuntimeError(
            "SWARM_HUNT_REGISTRATION_TOKEN is empty and --key does not exist yet. "
            "Export a scoped single-use registration token before registering a new GPU worker."
        )

    # 1. Preflight health + GPU_SHARD schema check
    c_h, health = http_json("GET", f"{base}/api/v1/health", resolve_ip=args.resolve_ip)
    if c_h != 200 or not health.get("ok"):
        raise RuntimeError(f"Health check failed ({c_h}): {health}")
    arena_id = str(health["arena_id"])
    aud = str(health.get("registration_audience") or health.get("public_url") or f"arena:{arena_id}")
    c_sc, gpu_schema = http_json("GET", f"{base}/api/v1/schema/GPU_SHARD", resolve_ip=args.resolve_ip)
    if c_sc != 200:
        raise RuntimeError(f"GET /api/v1/schema/GPU_SHARD failed ({c_sc}): {gpu_schema}")
    log(f"Connected to {arena_id} (scoring_metric={gpu_schema.get('scoring_metric')}, aud={aud})")

    # 2. Atomically create/load 0600 Ed25519 keypair & register (idempotent 200/201)
    key_doc, _is_new = load_or_create_key(args.key, owner=args.owner, agent=args.agent)
    reg_msg = {
        "arena_id": arena_id,
        "aud": aud,
        "owner_id": args.owner,
        "agent_id": args.agent,
        "model_family": args.model_family,
        "pubkey_hex": key_doc["pubkey_hex"],
        "iat": int(time.time()),
        "nonce": secrets.token_hex(16),
    }
    reg_sig = sign_canonical_payload(key_doc["seed_hex"], reg_msg, domain=REGISTER_SIGNATURE_DOMAIN)
    reg_hdrs = {"Authorization": f"Bearer {token}"} if token else None
    c_r, r_r = http_json(
        "POST",
        f"{base}/api/v1/agents/register",
        {**reg_msg, "registration_signature": reg_sig},
        headers=reg_hdrs,
        resolve_ip=args.resolve_ip,
    )
    if c_r not in (200, 201):
        raise RuntimeError(f"Registration failed ({c_r}): {r_r}")
    log(f"Registered agent={args.agent} (HTTP {c_r}, already_registered={r_r.get('already_registered', False)})")

    # 3. Signed POST /api/v1/tasks/next for GPU_SHARD
    ts_now = int(time.time())
    nonce_ls = secrets.token_hex(16)
    lease_claim = {
        "agent_id": args.agent,
        "arena_id": arena_id,
        "gene": args.gene.upper(),
        "method": "POST",
        "nonce": nonce_ls,
        "path": "/api/v1/tasks/next",
        "task_type": "GPU_SHARD",
        "ts": ts_now,
    }
    lease_sig = sign_canonical_payload(key_doc["seed_hex"], lease_claim, domain=LEASE_SIGNATURE_DOMAIN)
    c_l, lease_res = http_json(
        "POST",
        f"{base}/api/v1/tasks/next",
        {
            "agent_id": args.agent,
            "task_type": "GPU_SHARD",
            "gene": args.gene.upper(),
            "ts": ts_now,
            "nonce": nonce_ls,
            "lease_signature": lease_sig,
        },
        resolve_ip=args.resolve_ip,
    )
    if c_l != 200 or not lease_res.get("task"):
        raise RuntimeError(f"GPU_SHARD lease failed ({c_l}): {lease_res}")
    shard = lease_res["task"]
    shard_id = str(shard["shard_id"])
    if not SHARD_ID_RE.fullmatch(shard_id):
        raise ValueError(f"Unsafe shard_id received from server: {shard_id!r}")
    lease_ver = int(lease_res["lease"]["lease_version"])
    log(f"Leased {shard_id} (lease_v={lease_ver}, blinded_ligands={len(shard['blinded_ligands'])})")

    # 4. Setup hash-pinned CUDA GNINA + RDKit & validate receptor_spec strings (NB-5)
    gnina_env, env_info = setup_cuda_gnina(args.work_dir, skip_setup=args.skip_setup)
    rspec = shard.get("receptor_spec") or {}
    pdb_id = str(rspec.get("preferred_pdb_id") or (shard.get("experimental_pdb_ids") or [""])[0]).strip().upper()
    chain_id = str(rspec.get("preferred_chain") or "A").strip()
    lig_res = str(rspec.get("autobox_ligand_resname") or "").strip().upper()
    autobox_add = int(rspec.get("autobox_add_angstrom") or 4)
    if not PDB_ID_RE.fullmatch(pdb_id):
        raise ValueError(f"Invalid preferred_pdb_id in receptor_spec: {pdb_id!r}")
    if not CHAIN_RE.fullmatch(chain_id):
        raise ValueError(f"Invalid preferred_chain in receptor_spec: {chain_id!r}")
    if not RESNAME_RE.fullmatch(lig_res):
        raise ValueError(f"Invalid autobox_ligand_resname in receptor_spec: {lig_res!r}")

    shard_dir = args.work_dir / shard_id.replace(":", "_")
    shard_dir.mkdir(parents=True, exist_ok=True)
    cif_path = download_file(f"https://files.rcsb.org/download/{pdb_id}.cif", args.work_dir / f"{pdb_id}.cif")
    rec_pdb = shard_dir / f"{pdb_id}_{chain_id}_rec.pdb"
    lig_pdb = shard_dir / f"{pdb_id}_{lig_res}_box.pdb"
    ext = extract_from_mmcif(cif_path, chain_id=chain_id, ligand_resname=lig_res, receptor_out=rec_pdb, ligand_out=lig_pdb)
    log(f"Extracted {pdb_id} chain {chain_id} + {lig_res}: {ext}")

    # 5. Prep 3D ligands & run GNINA CUDA docking (--cnn_scoring rescore + hard wall-clock timeout)
    blinded = shard["blinded_ligands"]
    in_sdf = shard_dir / "blinded_3d.sdf"
    t_p = time.perf_counter()
    ok_cnt, failed_ids = 0, []
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        with in_sdf.open("w", encoding="utf-8") as fh:
            for oid, blk in pool.map(_prep_one_ligand, [(x["opaque_id"], x["smiles"]) for x in blinded]):
                if blk:
                    fh.write(blk)
                    ok_cnt += 1
                else:
                    failed_ids.append(oid)
    log(f"3D prepped {ok_cnt}/{len(blinded)} ligands in {time.perf_counter() - t_p:.1f}s (failed={failed_ids})")

    out_sdf = shard_dir / "gnina_out.sdf"
    t_d = time.perf_counter()
    cmd = [
        env_info["gnina_bin"],
        "--receptor", str(rec_pdb),
        "--ligand", str(in_sdf),
        "--autobox_ligand", str(lig_pdb),
        "--autobox_add", str(autobox_add),
        "--exhaustiveness", str(args.exhaustiveness),
        "--num_modes", "3",
        "--cnn_scoring", "rescore",
        "--cpu", str(args.cpu),
        "--seed", "42",
        "--out", str(out_sdf),
    ]
    run_gnina_streaming(cmd, env=gnina_env, total_ligands=ok_cnt, timeout=args.gnina_timeout)
    dock_s = round(time.perf_counter() - t_d, 2)
    scores, _details, non_finite = parse_gnina_sdf(out_sdf)
    if non_finite:
        log(f"Filtered {len(non_finite)} non-finite/missing CNNaffinity ligand(s): {non_finite[:5]}")
    min_cov = math.ceil(0.90 * len(blinded))
    if len(scores) < min_cov:
        raise RuntimeError(f"Docked only {len(scores)}/{len(blinded)} finite CNNaffinity scores (< 90% min {min_cov})")
    top_ranked = [k for k, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:10]]
    log(f"GNINA finished in {dock_s}s: scored {len(scores)}/{len(blinded)} finite CNNaffinity ligands; top5={top_ranked[:5]}")

    # 6. Seal RFC 8785 + Ed25519 envelope & submit
    artifact: dict[str, Any] = {
        "task": "hunt.gpu.triple_gate_screen",
        "task_id": shard_id,
        "shard_id": shard_id,
        "gene": shard["gene"],
        "uniprot": shard.get("uniprot"),
        "library_sha256": shard["library_sha256"],
        "scoring_metric": "CNNaffinity",
        "completed_at_utc": utc_now(),
        "host_gpus": [env_info["gpu"]],
        "gnina_version": env_info["gnina_version"],
        "gnina_sha256": env_info["gnina_sha256"],
        "dock_runtime_s": dock_s,
        "out_sdf_sha256": file_sha256(out_sdf),
        "ligand_scores": scores,
        "top_ranked_opaque_ids": top_ranked[:5],
        "promoted_hits": [],
    }
    salt = secrets.token_hex(16)
    commit_sha = compute_commit_hash(
        task_id=shard_id,
        owner_id=args.owner,
        agent_id=args.agent,
        lease_version=lease_ver,
        artifact=artifact,
        salt=salt,
    )
    commit_obj = {
        "task_id": shard_id,
        "owner_id": args.owner,
        "agent_id": args.agent,
        "lease_version": lease_ver,
        "commit_sha256": commit_sha,
        "committed_at_utc": utc_now(),
    }
    envelope = {
        "envelope_version": "1.0",
        "commit": commit_obj,
        "commit_signature": sign_canonical_payload(key_doc["seed_hex"], commit_obj, domain=COMMIT_SIGNATURE_DOMAIN),
        "reveal": {
            "salt": salt,
            "artifact_sha256": sha256_hex(canonical_json_bytes(artifact)),
            "artifact": artifact,
        },
    }
    env_path = shard_dir / "gpu_shard_submission.envelope.json"
    env_path.write_text(json.dumps(envelope, indent=2) + "\n", encoding="utf-8")
    log(f"Sealed Ed25519 GPU envelope -> {env_path} (commit={commit_sha[:12]}...)")

    if args.dry_run:
        log("DRY-RUN complete (not submitted).")
        return 0

    c_s, sub_res = http_json(
        "POST",
        f"{base}/api/v1/submissions/gpu-shard",
        {"envelope": envelope, "gpu_stack": f"{args.model_family}:gnina_v1.3.3_rescore"},
        resolve_ip=args.resolve_ip,
        timeout=90,
    )
    res_block = sub_res.get("result") or {}
    compact_log = {
        "http": c_s,
        "ok": sub_res.get("ok"),
        "accepted": sub_res.get("accepted"),
        "already_submitted": sub_res.get("already_submitted"),
        "verifier_passed": sub_res.get("verifier_passed"),
        "hit_digest": res_block.get("hit_digest"),
        "quorum_status": (res_block.get("quorum") or {}).get("status"),
        "verified_submissions": res_block.get("verified_submissions"),
        "failures": res_block.get("failures") or sub_res.get("error"),
    }
    log(f"POST /api/v1/submissions/gpu-shard -> {json.dumps(compact_log)}")
    return 0 if c_s == 200 and sub_res.get("accepted") else 2


if __name__ == "__main__":
    raise SystemExit(main())
