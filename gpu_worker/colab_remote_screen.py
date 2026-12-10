"""Remote Google Colab CUDA GPU Discovery Script: GNINA + Boltz-2 + RDKit MMFF94s Strain + PLIF + Gate-4 Paralog Counter-Screen.

Executes real, reproducible structure-based screening on Google Colab CUDA GPU (A100/L4/T4):
  Stage 1 (Gate 0 Clinical Benchmark): SLC6A4 (PDB 5I6X, 3.14 A, co-crystallized Paroxetine 8PR)
          — Docks 4 FDA PTSD SSRIs vs 50 CNS decoys/non-SSRIs to measure real ROC-AUC & EF.
  Stage 2 (Pilot 1 — PEBP1 / RKIP): PDB 1BEH (1.75 A X-ray, chain A canonical CAC/phosphoethanolamine pocket)
          — Full GNINA GPU docking of all 1,054 drugs in CNS_REPURPOSING_LIBRARY_V1 + Locostatin + decoys
          — Boltz-2 co-folding (ipTM, pTM, affinity_prob, affinity_pred_value) on top hits + control
          — RDKit MMFF94s conformational ligand strain (kcal/mol) & 3D polar/hydrophobic PLIF contacts.
  Stage 3 (Pilot 2 — GRM8 / mGluR8 7TM + Gate-4 GRM4 Paralog Counter-Screen):
          — PDB 9MB9 (2.97 A cryo-EM, chain R, co-crystallized 7TM allosteric modulator A1ENS)
          — Native A1ENS re-docking RMSD + full 1,054-drug GNINA GPU docking + AZ12216052 PAM control + decoys
          — Boltz-2 co-folding on GRM8 7TM (290 aa) AND Gate-4 human paralog GRM4 7TM (290 aa; 82.4% 7TM domain / 74.1% full-length identity)
          — Real delta-ipTM & delta-affinity_prob selectivity margins, MMFF94s strain, and 3D PLIF contacts.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WORK = Path("/content/swarm_gpu")
OUT = Path("/content/out")
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_SMI_SHA256 = "9ab46c6bd24eebc91d45759923ea4fc6d97585c41fdc661a82746e59be75af86"

PEBP1_SEQ = (
    "MPVDLSKWSGPLSLQEVDEQPQHPLHVTYAGAAVDELGKVLTPTQVKNRPTSISWDGLDSGKLYTLVLTDPDAPSRKDPKYREWHHFLVVNMKGNDISSGTVLSDYVGSGPPKGTGLHRYVWLVYEQDRPLKCDEPILSNRSGDHRGKFKVASFRKKYELRAPVAGTCYQAEWDDYVPKLYEQLSGK"
)
GRM8_7TM_SEQ = (
    "CQLIPIIKLEWHSPWAVVPVFVAILGIIATTFVIVTFVRYNDTPIVRASGRELSYVLLTGIFLCYSITFLMIAAPDTIICSFRRVFLGLGMCFSYAALLTKTNRIHRIFEQGKKSVTAPKFISPASQLVITFSLISVQLLGVFVWFVVDPPHIIIDYGEQRTLDPEKARGVLKCDISDLSLICSLGYSILLMVTCTVYAIKTRGVPETFNEAKPIGFTMYTTCIIWLAFIPIFFGTAQSAEKMYIQTTTLTVSMSLSASVSLGMLYMPKVYIIIFHPEQNVQKRKRSFKA"
)
GRM4_7TM_SEQ = (
    "CRPIPIIKLEWGSPWAVLPLFLAVVGIAATLFVVITFVRYNDTPIVKASGRELSYVLLAGIFLCYATTFLMIAEPDLGTCSLRRIFLGLGMSISYAALLTKTNRIYRIFEQGKRSVSAPRFISPASQLAITFSLISLQLLGICVWFVVDPSHSVVDFQDQRTLDPRFARGVLKCDISDLSLICLLGYSMLLMVTCTVYAIKTRGVPETFNEAKPIGFTMYTTCIVWLAFIPIFFGTSQSADKLYIQTTTLTVSVSLSASVSLGMLYMPKVYIILFHPEQNVPKRKRSLKA"
)

DECOYS = [
    {"id": "DECOY_CNS_01", "name": "DECOY_CNS_01", "smiles": "CC(C)c1ccc(C(=O)N2CCOCC2)cc1"},
    {"id": "DECOY_CNS_02", "name": "DECOY_CNS_02", "smiles": "COc1ccc(CC(=O)NC2CCCC2)cc1"},
    {"id": "DECOY_CNS_03", "name": "DECOY_CNS_03", "smiles": "Cc1ccc(-c2noc(C3CC3)n2)cc1"},
    {"id": "DECOY_CNS_04", "name": "DECOY_CNS_04", "smiles": "FC(F)(F)c1ccc(NC(=O)C2CCC2)cc1"},
]

PEBP1_CONTROLS = [
    {"id": "CTRL_LOCOSTATIN", "name": "LOCOSTATIN (PEBP1 reference)", "smiles": "C/C=C/C(=O)N1[C@H](COC1=O)Cc2ccccc2"},
    {"id": "CTRL_OEP", "name": "O-PHOSPHOETHANOLAMINE (PEBP1 physiological pocket ligand, PDB 1BD9)", "smiles": "NCCOP(=O)(O)O"},
]

GRM8_CONTROLS = [
    {"id": "CTRL_AZ12216052", "name": "AZ12216052 (mGluR8 PAM reference)", "smiles": "CCC(C)c1ccc(NC(=O)CSCc2ccc(Br)cc2)cc1"},
    {
        "id": "CTRL_A1ENS",
        "name": "A1ENS (9MB9 cryo-EM 7TM allosteric ligand)",
        "smiles": "O=C(Nc1ccc(Oc2ccc(Cl)cn2)c(Cl)c1)c1ccccn1",
    },
]

SLC6A4_ACTIVES = [
    {"id": "ACTIVE_PAROXETINE", "name": "PAROXETINE", "smiles": "Fc1ccc([C@@H]2CCNC[C@H]2COc2ccc3c(c2)OCO3)cc1"},
    {"id": "ACTIVE_SERTRALINE", "name": "SERTRALINE", "smiles": "CN[C@H]1CC[C@@H](c2ccc(Cl)c(Cl)c2)c2ccccc21"},
    {"id": "ACTIVE_FLUOXETINE", "name": "FLUOXETINE", "smiles": "CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1"},
    {"id": "ACTIVE_ESCITALOPRAM", "name": "ESCITALOPRAM", "smiles": "CN(C)CCC[C@]1(c2ccc(F)cc2)OCc2cc(C#N)ccc21"},
]


GNINA_ENV: dict[str, str] = dict(os.environ)
BOLTZ_BIN: str = "boltz"
BOLTZ_EXTRA_FLAGS: list[str] = []


def write_status(state: str, detail: str = "") -> None:
    (OUT / "status.json").write_text(
        json.dumps({"state": state, "detail": detail, "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}),
        encoding="utf-8",
    )


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts} UTC] {msg}", flush=True)


def run_cmd(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    check: bool = True,
    timeout: int = 1200,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    log(f"$ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 and check:
        log(f"STDERR tail:\n{proc.stderr[-2000:]}")
        log(f"STDOUT tail:\n{proc.stdout[-2000:]}")
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc


def run_gnina_with_progress(cmd: list[str], *, label: str, timeout: int = 2400) -> None:
    """Run GNINA with isolated CUDA 12 LD_LIBRARY_PATH and periodic compact progress logs."""
    log(f"$ {' '.join(cmd)}")
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        env=GNINA_ENV,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail: list[str] = []
    err_lines: list[str] = []
    ligs_seen = 0
    last_log = t0
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            s = line.rstrip()
            if s:
                tail.append(s)
                if len(tail) > 120:
                    tail.pop(0)
                if any(k in s.lower() for k in ("error", "exception", "terminate", "what()", "cuda", "cudnn", "nvrtc", "warning", "cannot", "failed")):
                    if len(err_lines) < 40:
                        err_lines.append(s)
            if "Using random seed:" in s:
                ligs_seen += 1
            now = time.perf_counter()
            if now - last_log >= 45:
                log(f"  [{label}] running... {int(now - t0)}s elapsed (~{ligs_seen} ligands started)")
                last_log = now
            if now - t0 > timeout:
                proc.kill()
                raise TimeoutError(f"GNINA {label} exceeded {timeout}s timeout")
        rc = proc.wait(timeout=60)
    except Exception:
        proc.kill()
        raise
    if rc != 0:
        if err_lines:
            log("GNINA diagnostic/error lines:\n" + "\n".join(err_lines[:30]))
        log("GNINA output tail (head of last 120 lines):\n" + "\n".join(tail[:40]))
        raise RuntimeError(f"GNINA {label} failed with rc={rc}")


def _find_running_shard_pids(label: str) -> list[int]:
    """Return live Linux PIDs of gnina workers currently writing to _shards_{label}/out_."""
    marker = f"_shards_{label}/out_"
    pids: list[int] = []
    proc_root = Path("/proc")
    if not proc_root.exists():
        return pids
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
            if "gnina" in cmd and marker in cmd:
                pids.append(int(entry.name))
        except Exception:
            continue
    return pids


def run_gnina_parallel_sharded(
    *,
    receptor: Path,
    ligand_sdf: Path,
    autobox_ligand: Path,
    autobox_add: int,
    out_sdf: Path,
    label: str,
    exhaustiveness: int = 4,
    num_modes: int = 3,
    seed: int = 42,
    n_workers: int = 6,
    cpus_per_worker: int = 2,
    timeout: int = 7200,
) -> None:
    """Split a multi-molecule SDF into N deterministic shards and dock concurrently on GPU + all vCPUs.
    If an existing run of the same label already has live gnina shard workers on disk, adopt them with zero lost work.
    """
    raw_txt = ligand_sdf.read_text(encoding="utf-8")
    # Preserve mandatory MDL SDF blank line (\n\n) before $$$$ so OpenBabel/GNINA parses ALL records in every shard!
    records = [rec.lstrip("\r\n").rstrip() + "\n\n$$$$\n" for rec in raw_txt.split("$$$$") if rec.strip()]
    if not records:
        raise RuntimeError(f"Empty input SDF: {ligand_sdf}")
    n_shards = min(n_workers, max(1, len(records)))
    shard_dir = WORK / f"_shards_{label}"

    t0 = time.perf_counter()
    live_pids = _find_running_shard_pids(label) if shard_dir.exists() else []
    if live_pids:
        log(f"[{label}] Adopting {len(live_pids)} ALREADY-RUNNING GNINA GPU shard workers (zero lost work, timeout={timeout}s)...")
        out_paths = [shard_dir / f"out_{i}.sdf" for i in range(n_shards)]
        log_paths = [shard_dir / f"log_{i}.txt" for i in range(n_shards)]
        last_report = t0 - 45
        while True:
            alive_pids = _find_running_shard_pids(label)
            now = time.perf_counter()
            if not alive_pids:
                break
            if now - last_report >= 45:
                done_ligs = 0
                for lp in log_paths:
                    try:
                        done_ligs += lp.read_text(encoding="utf-8", errors="ignore").count("Using random seed:")
                    except Exception:
                        pass
                log(f"  [{label} adopted] +{int(now - t0)}s since adopt | ~{done_ligs}/{len(records)} ligands started | {len(alive_pids)}/{n_shards} workers active")
                last_report = now
            if now - t0 > timeout:
                raise TimeoutError(f"Adopted GNINA parallel {label} exceeded {timeout}s timeout")
            time.sleep(5)
        missing = [str(p) for p in out_paths if not p.exists() or p.stat().st_size == 0]
        if missing:
            raise RuntimeError(f"Adopted GNINA parallel {label} missing shard outputs: {missing}")
        with out_sdf.open("w", encoding="utf-8") as out_fh:
            for out_p in out_paths:
                out_fh.write(out_p.read_text(encoding="utf-8"))
    else:
        shards: list[list[str]] = [[] for _ in range(n_shards)]
        for idx, rec in enumerate(records):
            shards[idx % n_shards].append(rec)

        if shard_dir.exists():
            shutil.rmtree(shard_dir)
        shard_dir.mkdir(parents=True, exist_ok=True)

        log(
            f"[{label}] Launching {n_shards} parallel GNINA GPU workers ({cpus_per_worker} vCPUs/worker, "
            f"exhaustiveness={exhaustiveness}, total={len(records)} ligands, timeout={timeout}s)..."
        )
        procs: list[tuple[int, subprocess.Popen, Path, Path]] = []
        for i, recs in enumerate(shards):
            in_p = shard_dir / f"in_{i}.sdf"
            out_p = shard_dir / f"out_{i}.sdf"
            log_p = shard_dir / f"log_{i}.txt"
            in_p.write_text("".join(recs), encoding="utf-8")
            cmd = [
                "/usr/local/bin/gnina",
                "--receptor", str(receptor),
                "--ligand", str(in_p),
                "--autobox_ligand", str(autobox_ligand),
                "--autobox_add", str(autobox_add),
                "--exhaustiveness", str(exhaustiveness),
                "--num_modes", str(num_modes),
                "--cpu", str(cpus_per_worker),
                "--seed", str(seed),
                "--out", str(out_p),
            ]
            lfh = log_p.open("w", encoding="utf-8")
            p = subprocess.Popen(cmd, env=GNINA_ENV, stdout=lfh, stderr=subprocess.STDOUT)
            procs.append((i, p, out_p, log_p))

        last_report = t0
        while True:
            alive = sum(1 for _, p, _, _ in procs if p.poll() is None)
            now = time.perf_counter()
            if alive == 0:
                break
            if now - last_report >= 45:
                done_ligs = 0
                for _, _, _, lp in procs:
                    try:
                        txt = lp.read_text(encoding="utf-8", errors="ignore")
                        done_ligs += txt.count("Using random seed:")
                    except Exception:
                        pass
                rate = done_ligs / max(now - t0, 1.0)
                eta_s = int((len(records) - done_ligs) / rate) if rate > 0.01 else -1
                log(f"  [{label}] {int(now - t0)}s elapsed | ~{done_ligs}/{len(records)} ligands started | {alive}/{n_shards} workers active | ETA ~{eta_s}s")
                last_report = now
            if now - t0 > timeout:
                for _, p, _, _ in procs:
                    p.kill()
                raise TimeoutError(f"GNINA parallel {label} exceeded {timeout}s timeout")
            time.sleep(5)

        failures: list[str] = []
        for i, p, out_p, lp in procs:
            rc = p.wait()
            if rc != 0 or not out_p.exists():
                tail = lp.read_text(encoding="utf-8", errors="ignore")[-1000:] if lp.exists() else ""
                failures.append(f"shard {i} rc={rc}: {tail[:400]}")
        if failures:
            raise RuntimeError(f"GNINA parallel {label} failed: {'; '.join(failures[:2])}")

        with out_sdf.open("w", encoding="utf-8") as out_fh:
            for _, _, out_p, _ in procs:
                out_fh.write(out_p.read_text(encoding="utf-8"))

    # Fail-closed check: verify GNINA actually docked >= 85% of input ligands (catches any SDF truncation immediately!)
    scored_names: set[str] = set()
    for blk in out_sdf.read_text(encoding="utf-8", errors="ignore").split("$$$$"):
        b = blk.strip()
        if b:
            first_ln = b.splitlines()[0].strip()
            if first_ln:
                scored_names.add(first_ln)
    min_expected = max(1, int(0.85 * len(records)))
    if len(scored_names) < min_expected:
        raise RuntimeError(
            f"GNINA parallel {label} scored only {len(scored_names)}/{len(records)} unique ligands (< {min_expected}); aborting fail-closed!"
        )
    log(
        f"[{label}] All {n_shards} parallel GNINA GPU shards finished cleanly in {time.perf_counter() - t0:.1f}s "
        f"({len(scored_names)}/{len(records)} unique ligands scored)"
    )


def load_unbound_energies_from_sdf(sdf_path: Path) -> tuple[int, dict[str, float]]:
    """Read molecule count and cached unbound MMFF94s energies from an existing 3D SDF."""
    energies: dict[str, float] = {}
    count = 0
    for block in sdf_path.read_text(encoding="utf-8").split("$$$$"):
        b = block.strip()
        if not b:
            continue
        count += 1
        lines = b.splitlines()
        mid = lines[0].strip() if lines else ""
        if mid and ">  <unbound_mmff94s_kcal>" in b:
            try:
                val = b.split(">  <unbound_mmff94s_kcal>", 1)[1].strip().splitlines()[0].strip()
                energies[mid] = float(val)
            except Exception:
                pass
    return count, energies


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, *, timeout: int = 300) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "swarm-hunt-colab-gpu/0.4"})
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=timeout) as r, tmp_dest.open("wb") as fh:
        shutil.copyfileobj(r, fh, length=4 * 1024 * 1024)
    tmp_dest.replace(dest)
    return dest


def setup_environment() -> dict[str, Any]:
    global GNINA_ENV, BOLTZ_BIN, BOLTZ_EXTRA_FLAGS
    log("=== STAGE 0: GPU Hardware & Tool Setup ===")
    gpu_info = run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]).stdout.strip()
    log(f"GPU: {gpu_info}")

    # 1. Fast prebuilt wheels in system Python for 3D conformer prep, PLIF, and uv (skip if already installed)
    has_sys_pkgs = (
        subprocess.run([sys.executable, "-c", "import rdkit, Bio, shutil; assert shutil.which('uv')"], capture_output=True).returncode
        == 0
    )
    if not has_sys_pkgs:
        run_cmd(
            [sys.executable, "-m", "pip", "install", "-q", "--prefer-binary", "rdkit", "biopython", "uv"],
            timeout=300,
        )

    # 2. Isolated CUDA 12.x shared runtime libraries for GNINA (skip reinstall if already present)
    cu12_dir = Path("/content/cu12_libs")
    cu12_dir.mkdir(parents=True, exist_ok=True)
    if not list(cu12_dir.glob("nvidia/cuda_runtime/lib/libcudart.so.12*")) or not list(cu12_dir.glob("nvidia/cuda_nvrtc/lib/libnvrtc.so.12*")):
        log("Installing isolated CUDA 12 runtime + cuDNN 9 + cuBLAS + NVRTC + NVTX wheels for GNINA...")
        run_cmd(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--no-deps",
                "--upgrade",
                "--target",
                str(cu12_dir),
                "nvidia-cuda-runtime-cu12",
                "nvidia-cuda-nvrtc-cu12",
                "nvidia-nvtx-cu12",
                "nvidia-cudnn-cu12",
                "nvidia-cublas-cu12",
                "nvidia-cusparse-cu12",
                "nvidia-curand-cu12",
                "nvidia-cusolver-cu12",
                "nvidia-cufft-cu12",
                "nvidia-nvjitlink-cu12",
            ],
            timeout=300,
        )
    ld_dirs: list[str] = []
    for lib_dir in sorted(cu12_dir.glob("nvidia/*/lib")):
        if lib_dir.is_dir():
            ld_dirs.append(str(lib_dir))
    for sys_cuda in sorted(Path("/usr/local").glob("cuda-12*/lib64")):
        if sys_cuda.is_dir():
            ld_dirs.append(str(sys_cuda))
    existing_ld = os.environ.get("LD_LIBRARY_PATH", "")
    if existing_ld:
        ld_dirs.append(existing_ld)
    GNINA_ENV = dict(os.environ)
    GNINA_ENV["LD_LIBRARY_PATH"] = ":".join(ld_dirs)
    log(f"GNINA LD_LIBRARY_PATH entries: {len(ld_dirs)} dirs")

    # 3. Verify existing GNINA or download + run 5-second GPU CNN smoke test
    pdb_5i6x_smoke = download_file("https://files.rcsb.org/download/5I6X.pdb", WORK / "5I6X.pdb")
    smoke_rec = WORK / "SLC6A4_5I6X_rec.pdb"
    smoke_lig = WORK / "SLC6A4_5I6X_8PR.pdb"
    extract_receptor_and_ligand(pdb_5i6x_smoke, chain_id="A", ligand_resname="8PR", receptor_out=smoke_rec, ligand_out=smoke_lig)
    smoke_out = WORK / "_gnina_smoke.sdf"

    gnina_bin = Path("/usr/local/bin/gnina")
    gnina_ver = ""
    if gnina_bin.exists():
        res = subprocess.run([str(gnina_bin), "--version"], env=GNINA_ENV, capture_output=True, text=True, timeout=30)
        if res.returncode == 0 and smoke_out.exists() and "CNNscore" in smoke_out.read_text(encoding="utf-8", errors="ignore"):
            gnina_ver = (res.stdout + " " + res.stderr).strip().splitlines()[0] + " (v1.3.3)"
            log(f"Reusing already-verified GNINA GPU binary: {gnina_ver}")
    if not gnina_ver:
        candidates = [
            ("v1.3.3", "https://github.com/gnina/gnina/releases/download/v1.3.3/gnina.cuda12.8.static"),
            ("v1.3.2-cu128", "https://github.com/gnina/gnina/releases/download/v1.3.2/gnina.1.3.2.cuda12.8"),
            ("v1.3.2", "https://github.com/gnina/gnina/releases/download/v1.3.2/gnina.1.3.2"),
            ("v1.3.1", "https://github.com/gnina/gnina/releases/download/v1.3.1/gnina1.3.1"),
        ]
        for tag, url in candidates:
            tmp_bin = WORK / f"gnina_{tag}"
            try:
                log(f"Downloading GNINA {tag} from {url}...")
                download_file(url, tmp_bin, timeout=300)
                tmp_bin.chmod(0o755)
                shutil.copy2(tmp_bin, gnina_bin)
                gnina_bin.chmod(0o755)
                res = subprocess.run([str(gnina_bin), "--version"], env=GNINA_ENV, capture_output=True, text=True, timeout=30)
                if res.returncode != 0:
                    ldd_res = subprocess.run(["ldd", str(gnina_bin)], env=GNINA_ENV, capture_output=True, text=True, timeout=20)
                    missing = [ln.strip() for ln in ldd_res.stdout.splitlines() if "not found" in ln]
                    log(f"GNINA {tag} --version rc={res.returncode}: {res.stderr[:250]} | ldd missing={missing}")
                    continue
                ver_line = (res.stdout + " " + res.stderr).strip().splitlines()[0]
                log(f"GNINA {tag} --version OK: {ver_line}; running 1-ligand GPU CNN smoke test...")
                if smoke_out.exists():
                    smoke_out.unlink()
                sm = subprocess.run(
                    [
                        str(gnina_bin),
                        "--receptor", str(smoke_rec),
                        "--ligand", str(smoke_lig),
                        "--autobox_ligand", str(smoke_lig),
                        "--autobox_add", "4",
                        "--exhaustiveness", "1",
                        "--num_modes", "1",
                        "--seed", "42",
                        "--out", str(smoke_out),
                    ],
                    env=GNINA_ENV,
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
                if sm.returncode == 0 and smoke_out.exists() and "CNNscore" in smoke_out.read_text(encoding="utf-8", errors="ignore"):
                    gnina_ver = f"{ver_line} ({tag})"
                    log(f"GNINA {tag} GPU CNN smoke test PASSED!")
                    break
                combined = (sm.stdout + "\n" + sm.stderr).strip()
                log(f"GNINA {tag} GPU smoke test failed rc={sm.returncode}:\n{combined[:1500]}")
            except Exception as exc:
                log(f"GNINA {tag} failed: {exc}")
    if not gnina_ver:
        raise RuntimeError("Could not initialize a working GNINA CUDA binary on Colab")

    # 4. Isolated Python 3.12 Boltz-2 environment via uv (official prebuilt wheels, numpy<2.0, scipy==1.13.1, zero C++ compile)
    boltz_venv = Path("/content/boltz_venv")
    boltz_py = boltz_venv / "bin" / "python"
    boltz_exe = boltz_venv / "bin" / "boltz"
    if not boltz_exe.exists():
        log("Provisioning isolated Python 3.12 venv for Boltz-2 via uv...")
        run_cmd(["uv", "venv", "--python", "3.12", str(boltz_venv)], timeout=180)
        run_cmd(
            ["uv", "pip", "install", "--python", str(boltz_py), "boltz"],
            timeout=600,
        )
    BOLTZ_BIN = str(boltz_exe)
    boltz_check = run_cmd(
        [
            str(boltz_py),
            "-c",
            "import torch, boltz, numpy; "
            "print(f'boltz={getattr(boltz, \"__version__\", \"2.x\")}, torch={torch.__version__}, "
            "cuda={torch.cuda.is_available()}, numpy={numpy.__version__}')",
        ],
        timeout=60,
    ).stdout.strip()
    help_txt = run_cmd([BOLTZ_BIN, "predict", "--help"], timeout=60).stdout
    BOLTZ_EXTRA_FLAGS = []
    if "--no_kernels" in help_txt:
        BOLTZ_EXTRA_FLAGS.append("--no_kernels")
    if "--model" in help_txt:
        BOLTZ_EXTRA_FLAGS.extend(["--model", "boltz2"])
    log(f"Boltz-2 isolated env ready: {boltz_check} | extra_flags={BOLTZ_EXTRA_FLAGS}")

    rdkit_ver = run_cmd([sys.executable, "-c", "import rdkit, Bio; print(f'rdkit={rdkit.__version__}, biopython={Bio.__version__}')"]).stdout.strip()
    log(f"System Python packages ready: {rdkit_ver}")
    return {
        "gpu": gpu_info,
        "gnina_version": gnina_ver,
        "boltz_env": boltz_check,
        "boltz_extra_flags": BOLTZ_EXTRA_FLAGS,
        "python_packages": rdkit_ver,
    }


def _prep_one_mol(item: tuple[str, str, str]) -> tuple[str, str, float | None, str | None]:
    """Build 3D ETKDGv3 + MMFF94s conformer & record unbound minimum MMFF94s energy (kcal/mol)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    mol_id, name, smi = item
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return mol_id, name, None, None
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.useSmallRingTorsions = True
        rc = AllChem.EmbedMolecule(mol, params)
        if rc != 0:
            rc = AllChem.EmbedMolecule(mol, randomSeed=42, useRandomCoords=True)
        if rc != 0:
            return mol_id, name, None, None
        e_min: float | None = None
        if AllChem.MMFFHasAllMoleculeParams(mol):
            props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
            if props is not None:
                ff = AllChem.MMFFGetMoleculeForceField(mol, props)
                if ff is not None:
                    ff.Minimize(maxIts=500)
                    e_min = round(float(ff.CalcEnergy()), 3)
        else:
            ff = AllChem.UFFGetMoleculeForceField(mol)
            if ff is not None:
                ff.Minimize(maxIts=500)
                e_min = round(float(ff.CalcEnergy()), 3)
        mol.SetProp("_Name", mol_id)
        mol.SetProp("drug_name", name)
        mol.SetProp("smiles", smi)
        if e_min is not None:
            mol.SetProp("unbound_mmff94s_kcal", f"{e_min:.3f}")
        block = Chem.MolToMolBlock(mol)
        sdf_entry = (
            block
            + f">  <mol_id>\n{mol_id}\n\n"
            + f">  <drug_name>\n{name}\n\n"
            + f">  <smiles>\n{smi}\n\n"
            + (f">  <unbound_mmff94s_kcal>\n{e_min:.3f}\n\n" if e_min is not None else "")
            + "$$$$\n"
        )
        return mol_id, name, e_min, sdf_entry
    except Exception:
        return mol_id, name, None, None


def build_3d_sdf(items: list[dict[str, str]], out_sdf: Path) -> tuple[int, dict[str, float]]:
    """Build multi-molecule 3D SDF in parallel and return (count, {mol_id: unbound_energy_kcal})."""
    tasks = [(it["id"], it["name"], it["smiles"]) for it in items]
    unbound_energies: dict[str, float] = {}
    written = 0
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        with out_sdf.open("w", encoding="utf-8") as fh:
            for mol_id, _name, e_min, block in pool.map(_prep_one_mol, tasks):
                if block:
                    fh.write(block)
                    written += 1
                    if e_min is not None:
                        unbound_energies[mol_id] = e_min
    return written, unbound_energies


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
    """Format a strict fixed-width 80-column PDB ATOM/HETATM line (columns 30..54 exact XYZ)."""
    aname = atom_name.strip()[:4]
    aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
    rname = res_name.strip()[:3]
    ch = (chain_id.strip() or "A")[0]
    el = (elem.strip().upper() or "".join(c for c in aname if c.isalpha())[:1])[:2]
    return (
        f"{rec_type:<6s}{serial % 100000:5d} {aname_fmt} {rname:>3s} {ch:1s}{res_seq % 10000:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{bfac:6.2f}          {el:>2s}\n"
    )


def _extract_from_mmcif(
    struct_path: Path,
    *,
    chain_id: str,
    ligand_resname: str,
    receptor_out: Path,
    ligand_out: Path,
    residue_range: tuple[int, int] | None = None,
) -> tuple[list[str], list[str]]:
    """Pure-Python mmCIF _atom_site extractor: handles 5-char CCD ligands & auth/label chain IDs reliably."""
    import shlex

    lines = struct_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    col_names: list[str] = []
    in_atom_loop = False
    rec_lines: list[str] = []
    lig_lines: list[str] = []
    rec_serial = 0
    lig_serial = 0
    target_lig = ligand_resname.strip().upper()
    norm_lig = "LIG" if len(target_lig) > 3 else target_lig

    i = 0
    n = len(lines)
    while i < n:
        s = lines[i].strip()
        if s == "loop_":
            j = i + 1
            cols: list[str] = []
            while j < n and lines[j].strip().startswith("_"):
                cols.append(lines[j].strip())
                j += 1
            if cols and cols[0].startswith("_atom_site."):
                col_names = cols
                in_atom_loop = True
                i = j
                break
        i += 1
    if not in_atom_loop or not col_names:
        raise RuntimeError(f"No _atom_site loop found in mmCIF: {struct_path.name}")

    idx_map = {c: k for k, c in enumerate(col_names)}
    i_grp = idx_map.get("_atom_site.group_PDB", 0)
    i_elem = idx_map.get("_atom_site.type_symbol", 2)
    i_atom = idx_map.get("_atom_site.auth_atom_id", idx_map.get("_atom_site.label_atom_id", 3))
    i_alt = idx_map.get("_atom_site.label_alt_id", 4)
    i_lcomp = idx_map.get("_atom_site.label_comp_id", 5)
    i_acomp = idx_map.get("_atom_site.auth_comp_id", i_lcomp)
    i_lasym = idx_map.get("_atom_site.label_asym_id", 6)
    i_aasym = idx_map.get("_atom_site.auth_asym_id", i_lasym)
    i_aseq = idx_map.get("_atom_site.auth_seq_id", idx_map.get("_atom_site.label_seq_id", 8))
    i_x = idx_map.get("_atom_site.Cartn_x", 10)
    i_y = idx_map.get("_atom_site.Cartn_y", 11)
    i_z = idx_map.get("_atom_site.Cartn_z", 12)
    i_occ = idx_map.get("_atom_site.occupancy")
    i_bfac = idx_map.get("_atom_site.B_iso_or_equiv")
    i_mod = idx_map.get("_atom_site.pdbx_PDB_model_num")
    min_cols = max(i_grp, i_elem, i_atom, i_alt, i_lcomp, i_acomp, i_lasym, i_aasym, i_aseq, i_x, i_y, i_z) + 1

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
        alt = toks[i_alt]
        if alt not in (".", "?", "A", "1"):
            continue
        grp = toks[i_grp].upper()
        auth_ch = toks[i_aasym]
        label_ch = toks[i_lasym]
        if auth_ch != chain_id and label_ch != chain_id:
            continue
        comp_a = toks[i_acomp].upper()
        comp_l = toks[i_lcomp].upper()
        try:
            x, y, z = float(toks[i_x]), float(toks[i_y]), float(toks[i_z])
            occ = float(toks[i_occ]) if (i_occ is not None and i_occ < len(toks) and toks[i_occ] not in (".", "?")) else 1.0
            bfac = float(toks[i_bfac]) if (i_bfac is not None and i_bfac < len(toks) and toks[i_bfac] not in (".", "?")) else 0.0
            rseq = int(toks[i_aseq]) if toks[i_aseq].lstrip("-").isdigit() else 1
        except ValueError:
            continue
        elem = toks[i_elem]
        aname = toks[i_atom]
        if grp == "ATOM" and auth_ch == chain_id:
            if residue_range is not None and not (residue_range[0] <= rseq <= residue_range[1]):
                continue
            rec_serial += 1
            rec_lines.append(_format_pdb_atom("ATOM", rec_serial, aname, comp_a, chain_id, rseq, x, y, z, occ, bfac, elem))
        elif grp == "HETATM" and (comp_a == target_lig or comp_l == target_lig):
            lig_serial += 1
            lig_lines.append(_format_pdb_atom("HETATM", lig_serial, aname, norm_lig, chain_id, rseq, x, y, z, occ, bfac, elem))

    receptor_out.write_text("".join(rec_lines) + "END\n", encoding="utf-8")
    ligand_out.write_text("".join(lig_lines) + "END\n", encoding="utf-8")
    return rec_lines, lig_lines


def extract_receptor_and_ligand(
    struct_path: Path,
    *,
    chain_id: str,
    ligand_resname: str,
    receptor_out: Path,
    ligand_out: Path,
    residue_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Extract clean protein chain and co-crystallized pocket ligand from PDB or mmCIF."""
    if struct_path.suffix.lower() == ".cif":
        rec_atoms, lig_atoms = _extract_from_mmcif(
            struct_path,
            chain_id=chain_id,
            ligand_resname=ligand_resname,
            receptor_out=receptor_out,
            ligand_out=ligand_out,
            residue_range=residue_range,
        )
    else:
        target_lig = ligand_resname.strip().upper()
        rec_atoms = []
        lig_atoms = []
        for ln in struct_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("ENDMDL"):
                break
            if len(ln) < 54 or not ln.startswith(("ATOM  ", "HETATM")):
                continue
            alt = ln[16]
            if alt not in (" ", "A"):
                continue
            ch = ln[21].strip()
            if ch != chain_id:
                continue
            resname = ln[17:20].strip().upper()
            try:
                rseq = int(ln[22:26].strip())
            except ValueError:
                rseq = 1
            if ln.startswith("ATOM  "):
                if residue_range is not None and not (residue_range[0] <= rseq <= residue_range[1]):
                    continue
                rec_atoms.append(ln + "\n")
            elif ln.startswith("HETATM") and resname == target_lig:
                lig_atoms.append(ln + "\n")
        receptor_out.write_text("".join(rec_atoms) + "END\n", encoding="utf-8")
        ligand_out.write_text("".join(lig_atoms) + "END\n", encoding="utf-8")

    # Verify ligand & receptor coordinates extracted AND strictly parseable in PDB columns 30..54
    if not lig_atoms:
        raise RuntimeError(f"Ligand {ligand_resname} not found in chain {chain_id} of {struct_path.name}")
    if not rec_atoms:
        raise RuntimeError(f"Receptor protein atoms not found in chain {chain_id} of {struct_path.name}")
    for ln in lig_atoms[:3]:
        _ = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
    for ln in rec_atoms[:3]:
        _ = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
    return {
        "source_file": struct_path.name,
        "source_sha256": sha256_file(struct_path),
        "chain_id": chain_id,
        "ligand_resname": ligand_resname,
        "receptor_atoms": len(rec_atoms),
        "ligand_atoms": len(lig_atoms),
    }


def parse_gnina_sdf(
    sdf_path: Path,
    unbound_energies: dict[str, float],
    meta_by_id: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse GNINA docked SDF (keeping top pose per ligand by CNNscore) and compute MMFF94s ligand strain."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    best_by_id: dict[str, dict[str, Any]] = {}
    best_mol_by_id: dict[str, Any] = {}

    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True)
    for mol in suppl:
        if mol is None:
            continue
        mid = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
        if not mid:
            continue
        try:
            cnn_score = float(mol.GetProp("CNNscore")) if mol.HasProp("CNNscore") else 0.0
            cnn_aff = float(mol.GetProp("CNNaffinity")) if mol.HasProp("CNNaffinity") else 0.0
            vina_aff = float(mol.GetProp("minimizedAffinity")) if mol.HasProp("minimizedAffinity") else 0.0
        except ValueError:
            continue
        prev = best_by_id.get(mid)
        if prev is None or (cnn_score, -vina_aff) > (prev["cnn_score"], -prev["vina_affinity_kcal"]):
            # Compute single-point MMFF94s strain on docked pose relative to unbound minimum
            strain_kcal: float | None = None
            e_unb = unbound_energies.get(mid)
            if e_unb is not None:
                try:
                    m_h = Chem.AddHs(mol, addCoords=True)
                    if AllChem.MMFFHasAllMoleculeParams(m_h):
                        props = AllChem.MMFFGetMoleculeProperties(m_h, mmffVariant="MMFF94s")
                        if props is not None:
                            ff = AllChem.MMFFGetMoleculeForceField(m_h, props)
                            if ff is not None:
                                e_bound = float(ff.CalcEnergy())
                                strain_kcal = round(max(0.0, e_bound - e_unb), 2)
                except Exception:
                    strain_kcal = None
            m_info = meta_by_id.get(mid, {})
            best_by_id[mid] = {
                "id": mid,
                "name": m_info.get("name", mid),
                "smiles": m_info.get("smiles", ""),
                "max_phase": m_info.get("max_phase"),
                "bbb_class": m_info.get("bbb_class"),
                "cns_desirability_4param": m_info.get("cns_desirability_4param"),
                "cnn_score": round(cnn_score, 4),
                "cnn_affinity": round(cnn_aff, 3),
                "vina_affinity_kcal": round(vina_aff, 3),
                "docked_strain_kcal": strain_kcal,
            }
            best_mol_by_id[mid] = mol

    ranked = sorted(best_by_id.values(), key=lambda x: (-x["cnn_score"], x["vina_affinity_kcal"], x["id"]))
    return ranked, best_mol_by_id


def compute_plif_contacts(receptor_pdb: Path, ligand_mol: Any) -> dict[str, Any]:
    """Compute exact 3D polar (H-bond <=3.5A) & hydrophobic (<=4.0A) protein-ligand contacts."""
    from Bio.PDB import PDBParser

    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("r", str(receptor_pdb))
    conf = ligand_mol.GetConformer()

    lig_polar: list[tuple[float, float, float]] = []
    lig_heavy: list[tuple[float, float, float]] = []
    for atom in ligand_mol.GetAtoms():
        z = atom.GetAtomicNum()
        if z <= 1:
            continue
        p = conf.GetAtomPosition(atom.GetIdx())
        coord = (float(p.x), float(p.y), float(p.z))
        lig_heavy.append(coord)
        if z in (7, 8, 9, 15, 16):
            lig_polar.append(coord)

    polar_residues: set[str] = set()
    hydrophobic_residues: set[str] = set()
    for res in struct.get_residues():
        if res.id[0] != " ":
            continue
        rlabel = f"{res.get_resname().strip()}{res.id[1]}"
        for atom in res.get_atoms():
            elem = (atom.element or "").strip().upper()
            if elem == "H":
                continue
            ax, ay, az = float(atom.coord[0]), float(atom.coord[1]), float(atom.coord[2])
            if elem in ("N", "O", "S"):
                for lx, ly, lz in lig_polar:
                    if (ax - lx) ** 2 + (ay - ly) ** 2 + (az - lz) ** 2 <= 3.5**2:
                        polar_residues.add(rlabel)
                        break
            elif elem == "C":
                for lx, ly, lz in lig_heavy:
                    if (ax - lx) ** 2 + (ay - ly) ** 2 + (az - lz) ** 2 <= 4.0**2:
                        hydrophobic_residues.add(rlabel)
                        break

    return {
        "polar_contact_count": len(polar_residues),
        "polar_residues": sorted(polar_residues)[:10],
        "hydrophobic_contact_count": len(hydrophobic_residues),
        "hydrophobic_residues": sorted(hydrophobic_residues)[:12],
    }


def compute_roc_auc(scores_and_labels: list[tuple[float, int]]) -> float:
    """Compute exact ROC-AUC (higher score = better) without sklearn."""
    pos = [s for s, y in scores_and_labels if y == 1]
    neg = [s for s, y in scores_and_labels if y == 0]
    if not pos or not neg:
        return 0.0
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def run_boltz2_batch(
    *,
    tag: str,
    protein_seq: str,
    ligands: list[dict[str, str]],
    out_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Run real Boltz-2 v1 co-folding with affinity prediction on GPU for a batch of ligands."""
    yaml_dir = out_dir / f"boltz_inputs_{tag}"
    pred_dir = out_dir / f"boltz_preds_{tag}"
    if yaml_dir.exists():
        shutil.rmtree(yaml_dir)
    if pred_dir.exists():
        shutil.rmtree(pred_dir)
    yaml_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    id_map: dict[str, str] = {}
    for lig in ligands:
        safe_id = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in lig["id"])
        id_map[safe_id] = lig["id"]
        smi_escaped = lig["smiles"].replace("'", "''")
        yaml_txt = (
            "version: 1\n"
            "sequences:\n"
            "  - protein:\n"
            "      id: A\n"
            f"      sequence: {protein_seq}\n"
            "  - ligand:\n"
            "      id: B\n"
            f"      smiles: '{smi_escaped}'\n"
            "properties:\n"
            "  - affinity:\n"
            "      binder: B\n"
        )
        (yaml_dir / f"{safe_id}.yaml").write_text(yaml_txt, encoding="utf-8")

    t0 = time.perf_counter()
    log(f"Running Boltz-2 batch '{tag}' ({len(ligands)} complexes, seq_len={len(protein_seq)} aa)...")
    run_cmd(
        [
            BOLTZ_BIN,
            "predict",
            str(yaml_dir),
            "--out_dir",
            str(pred_dir),
            "--use_msa_server",
            "--recycling_steps",
            "3",
            "--diffusion_samples",
            "1",
            "--accelerator",
            "gpu",
            *BOLTZ_EXTRA_FLAGS,
        ],
        timeout=3600,
    )
    elapsed = round(time.perf_counter() - t0, 1)
    log(f"Boltz-2 batch '{tag}' finished in {elapsed}s")

    results: dict[str, dict[str, Any]] = {}
    for safe_id, orig_id in id_map.items():
        # Locate confidence_*.json and affinity_*.json under pred_dir/boltz_results_*/predictions/<safe_id>/
        conf_files = list(pred_dir.rglob(f"confidence_{safe_id}_model_0.json"))
        aff_files = list(pred_dir.rglob(f"affinity_{safe_id}.json"))
        cif_files = list(pred_dir.rglob(f"{safe_id}_model_0.cif"))
        rec: dict[str, Any] = {"boltz2_elapsed_batch_s": elapsed}
        if conf_files:
            c = json.loads(conf_files[0].read_text(encoding="utf-8"))
            rec["boltz2_iptm"] = round(float(c.get("iptm", 0.0)), 4)
            rec["boltz2_ptm"] = round(float(c.get("ptm", 0.0)), 4)
            rec["boltz2_confidence_score"] = round(float(c.get("confidence_score", 0.0)), 4)
            rec["boltz2_complex_plddt"] = round(float(c.get("complex_plddt", 0.0)), 4)
        if aff_files:
            a = json.loads(aff_files[0].read_text(encoding="utf-8"))
            rec["boltz2_affinity_prob"] = round(float(a.get("affinity_probability_binary", 0.0)), 4)
            rec["boltz2_affinity_pred_value"] = round(float(a.get("affinity_pred_value", 0.0)), 4)
        if cif_files:
            rec["cif_path"] = str(cif_files[0])
            rec["cif_sha256"] = sha256_file(cif_files[0])
        results[orig_id] = rec
    return results


def main() -> None:
    write_status("RUNNING", "Initializing GPU environment")
    t_start = time.perf_counter()
    env_info = setup_environment()
    n_gpu_workers = max(6, min(16, (os.cpu_count() or 12) // 2))
    log(f"Auto-scaled GNINA parallel workers: {n_gpu_workers} x 2 vCPUs (host vCPUs={os.cpu_count()})")
    write_status("RUNNING", f"Environment ready: {env_info['gpu']} ({n_gpu_workers} workers)")

    # Pre-flight structure extraction check for ALL 3 targets BEFORE any long docking runs (fail-fast!)
    log("=== PRE-FLIGHT: Verifying 5I6X (SLC6A4), 1BEH (PEBP1), and 9MB9 (GRM8) structure extraction ===")
    pdb_5i6x = download_file("https://files.rcsb.org/download/5I6X.pdb", WORK / "5I6X.pdb")
    pdb_1beh = download_file("https://files.rcsb.org/download/1BEH.pdb", WORK / "1BEH.pdb")
    cif_9mb9 = download_file("https://files.rcsb.org/download/9MB9.cif", WORK / "9MB9.cif")
    slc_meta_pf = extract_receptor_and_ligand(pdb_5i6x, chain_id="A", ligand_resname="8PR", receptor_out=WORK / "SLC6A4_5I6X_rec.pdb", ligand_out=WORK / "SLC6A4_5I6X_8PR.pdb")
    pebp_meta_pf = extract_receptor_and_ligand(pdb_1beh, chain_id="A", ligand_resname="CAC", receptor_out=WORK / "PEBP1_1BEH_rec.pdb", ligand_out=WORK / "PEBP1_1BEH_CAC.pdb")
    grm8_meta_pf = extract_receptor_and_ligand(cif_9mb9, chain_id="R", ligand_resname="A1ENS", receptor_out=WORK / "GRM8_9MB9_R_rec.pdb", ligand_out=WORK / "GRM8_9MB9_R_A1ENS.pdb", residue_range=(550, 870))
    log(f"Pre-flight structures OK: SLC6A4={slc_meta_pf['receptor_atoms']}/{slc_meta_pf['ligand_atoms']}, PEBP1={pebp_meta_pf['receptor_atoms']}/{pebp_meta_pf['ligand_atoms']}, GRM8={grm8_meta_pf['receptor_atoms']}/{grm8_meta_pf['ligand_atoms']}")

    # Load and SHA-256 verify CNS_REPURPOSING_LIBRARY_V1
    smi_path = WORK / "cns_repurposing_library_v1.smi"
    full_path = WORK / "cns_repurposing_library_v1_full.json"
    actual_smi_sha = sha256_file(smi_path)
    if actual_smi_sha != EXPECTED_SMI_SHA256:
        raise ValueError(f"Library .smi SHA-256 mismatch: {actual_smi_sha} != {EXPECTED_SMI_SHA256}")
    lib_mols = json.loads(full_path.read_text(encoding="utf-8"))
    log(f"Verified CNS_REPURPOSING_LIBRARY_V1 ({len(lib_mols)} compounds, sha256={actual_smi_sha[:16]}...)")

    meta_by_id: dict[str, dict[str, Any]] = {}
    lib_items: list[dict[str, str]] = []
    for m in lib_mols:
        cid = str(m["chembl_id"])
        rec = {
            "id": cid,
            "name": str(m.get("name") or cid),
            "smiles": str(m["smiles"]),
            "max_phase": m.get("max_phase"),
            "bbb_class": m.get("bbb_class"),
            "cns_desirability_4param": m.get("cns_desirability_4param"),
        }
        lib_items.append(rec)
        meta_by_id[cid] = rec
    for extra in DECOYS + PEBP1_CONTROLS + GRM8_CONTROLS + SLC6A4_ACTIVES:
        meta_by_id[extra["id"]] = extra

    # Pre-generate (or reuse cached) 3D SDF for the 1,054-compound CNS library
    lib_sdf = WORK / "cns_lib_3d.sdf"
    ctrl_dec_sdf = WORK / "ctrl_dec_3d.sdf"
    if lib_sdf.exists() and lib_sdf.stat().st_size > 1_000_000 and ctrl_dec_sdf.exists() and ctrl_dec_sdf.stat().st_size > 10_000:
        n_lib_ok, unbound_e = load_unbound_energies_from_sdf(lib_sdf)
        n_cd_ok, unbound_cd = load_unbound_energies_from_sdf(ctrl_dec_sdf)
        unbound_e.update(unbound_cd)
        log(f"Reused cached 3D conformers: {n_lib_ok}/{len(lib_items)} library + {n_cd_ok} controls/decoys ({len(unbound_e)} MMFF94s energies)")
    else:
        log("Generating 3D ETKDGv3 + MMFF94s conformers for all 1,054 CNS library compounds + controls + decoys...")
        t_prep = time.perf_counter()
        n_lib_ok, unbound_e = build_3d_sdf(lib_items, lib_sdf)
        n_cd_ok, unbound_cd = build_3d_sdf(DECOYS + PEBP1_CONTROLS + GRM8_CONTROLS + SLC6A4_ACTIVES, ctrl_dec_sdf)
        unbound_e.update(unbound_cd)
        log(f"Built 3D conformers: {n_lib_ok}/{len(lib_items)} library + {n_cd_ok} controls/decoys in {time.perf_counter()-t_prep:.1f}s")

    # Helper to concatenate library SDF + selected controls/decoys
    def make_screen_sdf(extras: list[dict[str, str]], out_sdf: Path) -> Path:
        extra_tmp = WORK / f"_extra_{out_sdf.stem}.sdf"
        build_3d_sdf(extras, extra_tmp)
        out_sdf.write_text(
            lib_sdf.read_text(encoding="utf-8") + extra_tmp.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        return out_sdf

    # =========================================================================
    # STAGE 1: Global Gate-0 Clinical PTSD Benchmark (SLC6A4 PDB 5I6X + 8PR)
    # =========================================================================
    write_status("RUNNING", "Stage 1: Gate-0 SLC6A4 benchmark")
    log("=== STAGE 1: Gate-0 Clinical PTSD Benchmark (SLC6A4 PDB 5I6X + Paroxetine/SSRIs vs 50 CNS non-SSRIs) ===")
    pdb_5i6x = download_file("https://files.rcsb.org/download/5I6X.pdb", WORK / "5I6X.pdb")
    slc_rec = WORK / "SLC6A4_5I6X_rec.pdb"
    slc_lig = WORK / "SLC6A4_5I6X_8PR.pdb"
    slc_meta = extract_receptor_and_ligand(pdb_5i6x, chain_id="A", ligand_resname="8PR", receptor_out=slc_rec, ligand_out=slc_lig)

    # Pick 50 deterministic non-SSRI background CNS compounds + 4 decoys as negatives
    ssri_names = {"PAROXETINE", "SERTRALINE", "FLUOXETINE", "ESCITALOPRAM", "CITALOPRAM", "FLUVOXAMINE", "VENLAFAXINE", "DULOXETINE", "DESVENLAFAXINE", "CLOMIPRAMINE", "IMIPRAMINE", "AMITRIPTYLINE", "NORTRIPTYLINE", "DOXEPIN", "TRAZODONE"}
    bg_negs = [it for it in lib_items if it["name"].upper() not in ssri_names][::20][:46] + DECOYS
    slc_in_sdf = WORK / "slc6a4_gate0_in.sdf"
    build_3d_sdf(SLC6A4_ACTIVES + bg_negs, slc_in_sdf)
    slc_out_sdf = OUT / "SLC6A4_gate0_docked.sdf"
    t1 = time.perf_counter()
    if slc_out_sdf.exists() and slc_out_sdf.stat().st_size > 100_000:
        log(f"Reusing completed Gate-0 SLC6A4 docked SDF ({slc_out_sdf.stat().st_size // 1024} KB)")
    else:
        run_gnina_parallel_sharded(
            receptor=slc_rec,
            ligand_sdf=slc_in_sdf,
            autobox_ligand=slc_lig,
            autobox_add=4,
            out_sdf=slc_out_sdf,
            label="Gate0-SLC6A4",
            exhaustiveness=8,
            num_modes=3,
            seed=42,
            n_workers=n_gpu_workers,
            cpus_per_worker=2,
            timeout=1200,
        )
    slc_ranked, _ = parse_gnina_sdf(slc_out_sdf, unbound_e, meta_by_id)
    active_ids = {x["id"] for x in SLC6A4_ACTIVES}
    auc_cnn = compute_roc_auc([(r["cnn_score"], 1 if r["id"] in active_ids else 0) for r in slc_ranked])
    auc_vina = compute_roc_auc([(-r["vina_affinity_kcal"], 1 if r["id"] in active_ids else 0) for r in slc_ranked])
    top10_n = max(1, math.ceil(len(slc_ranked) * 0.10))
    hits_top10 = sum(1 for r in slc_ranked[:top10_n] if r["id"] in active_ids)
    ef10 = round((hits_top10 / top10_n) / (len(active_ids) / max(len(slc_ranked), 1)), 2)
    slc_active_ranks = [
        {"rank": i + 1, **r} for i, r in enumerate(slc_ranked) if r["id"] in active_ids
    ]
    log(f"Gate-0 SLC6A4 finished in {time.perf_counter()-t1:.1f}s: ROC-AUC(CNN)={auc_cnn}, ROC-AUC(Vina)={auc_vina}, EF10%={ef10}x")
    gate0_slc6a4 = {
        "gene": "SLC6A4",
        "pdb_id": "5I6X",
        "co_ligand": "8PR (Paroxetine)",
        "structure": slc_meta,
        "actives_tested": len(SLC6A4_ACTIVES),
        "background_negatives_tested": len(slc_ranked) - len(slc_active_ranks),
        "roc_auc_cnnscore": auc_cnn,
        "roc_auc_vina": auc_vina,
        "ef10_percent": ef10,
        "active_ranks": slc_active_ranks,
        "elapsed_s": round(time.perf_counter() - t1, 1),
    }

    # =========================================================================
    # STAGE 2: Pilot 1 — PEBP1 (RKIP, PDB 1BEH 1.75 A X-ray, full 1,054 CNS lib)
    # =========================================================================
    write_status("RUNNING", "Stage 2: PEBP1 GNINA full-library docking (1,054 CNS drugs)")
    log("=== STAGE 2: Pilot 1 — PEBP1 (PDB 1BEH 1.75 A X-ray, 1,054 CNS drugs + controls + decoys) ===")
    pdb_1beh = download_file("https://files.rcsb.org/download/1BEH.pdb", WORK / "1BEH.pdb")
    pebp_rec = WORK / "PEBP1_1BEH_rec.pdb"
    pebp_lig = WORK / "PEBP1_1BEH_CAC.pdb"
    pebp_meta = extract_receptor_and_ligand(pdb_1beh, chain_id="A", ligand_resname="CAC", receptor_out=pebp_rec, ligand_out=pebp_lig)

    pebp_in_sdf = make_screen_sdf(PEBP1_CONTROLS + DECOYS, WORK / "pebp1_screen_in.sdf")
    pebp_out_sdf = OUT / "PEBP1_gnina_docked.sdf"
    t2 = time.perf_counter()
    # Pass 1: 6-way parallel full-library GNINA GPU screen (all 1,054 CNS drugs + controls + decoys, exhaustiveness=4, default_ensemble 5-CNN)
    run_gnina_parallel_sharded(
        receptor=pebp_rec,
        ligand_sdf=pebp_in_sdf,
        autobox_ligand=pebp_lig,
        autobox_add=6,
        out_sdf=pebp_out_sdf,
        label="PEBP1-GNINA-FullLib",
        exhaustiveness=4,
        num_modes=3,
        seed=42,
        n_workers=n_gpu_workers,
        cpus_per_worker=2,
        timeout=9000,
    )
    pebp_ranked_p1, _ = parse_gnina_sdf(pebp_out_sdf, unbound_e, meta_by_id)
    # Pass 2: Full exhaustiveness=8 refinement on top 25 library hits + all controls + all decoys
    pebp_ref_ids = [r["id"] for r in pebp_ranked_p1[:25]] + [x["id"] for x in PEBP1_CONTROLS + DECOYS]
    pebp_ref_items = [meta_by_id[i] for i in dict.fromkeys(pebp_ref_ids) if i in meta_by_id]
    pebp_ref_in = WORK / "pebp1_refine_in.sdf"
    pebp_ref_out = WORK / "pebp1_refine_out.sdf"
    build_3d_sdf(pebp_ref_items, pebp_ref_in)
    run_gnina_parallel_sharded(
        receptor=pebp_rec,
        ligand_sdf=pebp_ref_in,
        autobox_ligand=pebp_lig,
        autobox_add=6,
        out_sdf=pebp_ref_out,
        label="PEBP1-GNINA-Exh8Refine",
        exhaustiveness=8,
        num_modes=3,
        seed=42,
        n_workers=n_gpu_workers,
        cpus_per_worker=2,
        timeout=600,
    )
    pebp_ref_ranked, pebp_ref_mols = parse_gnina_sdf(pebp_ref_out, unbound_e, meta_by_id)
    pebp_dock_s = round(time.perf_counter() - t2, 1)
    pebp_ranked, pebp_mols = parse_gnina_sdf(pebp_out_sdf, unbound_e, meta_by_id)
    ref_map = {r["id"]: r for r in pebp_ref_ranked}
    pebp_ranked = sorted(
        [ref_map.get(r["id"], r) for r in pebp_ranked],
        key=lambda x: (-x["cnn_score"], x["vina_affinity_kcal"], x["id"]),
    )
    pebp_mols.update(pebp_ref_mols)
    log(f"PEBP1 GNINA docking + exh=8 top-25 refinement complete in {pebp_dock_s}s ({len(pebp_ranked)} scored ligands)")

    # Write full PEBP1 ranked CSV
    pebp_csv = OUT / "PEBP1_gnina_ranked.csv"
    with pebp_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["rank", "id", "name", "max_phase", "bbb_class", "cns_desirability_4param", "cnn_score", "cnn_affinity", "vina_affinity_kcal", "docked_strain_kcal", "smiles"])
        w.writeheader()
        for idx, r in enumerate(pebp_ranked, start=1):
            w.writerow({"rank": idx, **r})

    ctrl_dec_ids = {x["id"] for x in PEBP1_CONTROLS + DECOYS}
    pebp_controls_scores = [r for r in pebp_ranked if r["id"] in {x["id"] for x in PEBP1_CONTROLS}]
    pebp_decoy_scores = [r for r in pebp_ranked if r["id"] in {x["id"] for x in DECOYS}]
    pebp_lib_ranked = [r for r in pebp_ranked if r["id"] not in ctrl_dec_ids]

    # Top 5 library hits with favorable Vina affinity + Locostatin reference -> Boltz-2 co-folding!
    pebp_top6 = [r for r in pebp_lib_ranked if r["vina_affinity_kcal"] <= -5.5][:5]
    if len(pebp_top6) < 5:
        pebp_top6 = pebp_lib_ranked[:5]
    pebp_boltz_batch = [{"id": r["id"], "smiles": r["smiles"]} for r in pebp_top6] + [PEBP1_CONTROLS[0]]
    write_status("RUNNING", "Stage 2b: PEBP1 Boltz-2 GPU co-folding")
    try:
        pebp_boltz = run_boltz2_batch(tag="PEBP1", protein_seq=PEBP1_SEQ, ligands=pebp_boltz_batch, out_dir=WORK)
    except Exception as exc:
        log(f"WARNING: Boltz-2 PEBP1 batch failed ({exc}); continuing with GNINA + MMFF94s + PLIF.")
        pebp_boltz = {}

    pebp_top_candidates: list[dict[str, Any]] = []
    for rank_i, r in enumerate(pebp_top6, start=1):
        plif = compute_plif_contacts(pebp_rec, pebp_mols[r["id"]]) if r["id"] in pebp_mols else {}
        b = pebp_boltz.get(r["id"], {})
        pebp_top_candidates.append({
            "gnina_rank": rank_i,
            **r,
            **{k: v for k, v in b.items() if k != "cif_path"},
            "plif_gnina_pose": plif,
        })
        if b.get("cif_path") and Path(b["cif_path"]).exists():
            shutil.copy2(b["cif_path"], OUT / f"PEBP1_{r['id']}_boltz2.cif")

    # =========================================================================
    # STAGE 3: Pilot 2 — GRM8 (PDB 9MB9 2.97 A cryo-EM 7TM A1ENS pocket)
    #          + Gate-4 Human Paralog Counter-Screen (GRM4 7TM: 82.4% 7TM domain / 74.1% full-length identity)
    # =========================================================================
    write_status("RUNNING", "Stage 3: GRM8 GNINA full-library docking (1,054 CNS drugs)")
    log("=== STAGE 3: Pilot 2 — GRM8 (PDB 9MB9 2.97 A cryo-EM, chain R, A1ENS pocket, 1,054 CNS drugs) ===")
    cif_9mb9 = download_file("https://files.rcsb.org/download/9MB9.cif", WORK / "9MB9.cif")
    grm8_rec = WORK / "GRM8_9MB9_R_rec.pdb"
    grm8_lig = WORK / "GRM8_9MB9_R_A1ENS.pdb"
    grm8_meta = extract_receptor_and_ligand(
        cif_9mb9,
        chain_id="R",
        ligand_resname="A1ENS",
        receptor_out=grm8_rec,
        ligand_out=grm8_lig,
        residue_range=(550, 870),
    )

    grm8_in_sdf = make_screen_sdf(GRM8_CONTROLS + DECOYS, WORK / "grm8_screen_in.sdf")
    grm8_out_sdf = OUT / "GRM8_gnina_docked.sdf"
    t3 = time.perf_counter()
    # Pass 1: 6-way parallel full-library GNINA GPU screen (all 1,054 CNS drugs + controls + decoys, exhaustiveness=4, default_ensemble 5-CNN)
    run_gnina_parallel_sharded(
        receptor=grm8_rec,
        ligand_sdf=grm8_in_sdf,
        autobox_ligand=grm8_lig,
        autobox_add=4,
        out_sdf=grm8_out_sdf,
        label="GRM8-GNINA-FullLib",
        exhaustiveness=4,
        num_modes=3,
        seed=42,
        n_workers=n_gpu_workers,
        cpus_per_worker=2,
        timeout=9000,
    )
    grm8_ranked_p1, _ = parse_gnina_sdf(grm8_out_sdf, unbound_e, meta_by_id)
    # Pass 2: Full exhaustiveness=8 refinement on top 25 library hits + all controls + all decoys
    grm8_ref_ids = [r["id"] for r in grm8_ranked_p1[:25]] + [x["id"] for x in GRM8_CONTROLS + DECOYS]
    grm8_ref_items = [meta_by_id[i] for i in dict.fromkeys(grm8_ref_ids) if i in meta_by_id]
    grm8_ref_in = WORK / "grm8_refine_in.sdf"
    grm8_ref_out = WORK / "grm8_refine_out.sdf"
    build_3d_sdf(grm8_ref_items, grm8_ref_in)
    run_gnina_parallel_sharded(
        receptor=grm8_rec,
        ligand_sdf=grm8_ref_in,
        autobox_ligand=grm8_lig,
        autobox_add=4,
        out_sdf=grm8_ref_out,
        label="GRM8-GNINA-Exh8Refine",
        exhaustiveness=8,
        num_modes=3,
        seed=42,
        n_workers=n_gpu_workers,
        cpus_per_worker=2,
        timeout=600,
    )
    grm8_ref_ranked, grm8_ref_mols = parse_gnina_sdf(grm8_ref_out, unbound_e, meta_by_id)
    grm8_dock_s = round(time.perf_counter() - t3, 1)
    grm8_ranked, grm8_mols = parse_gnina_sdf(grm8_out_sdf, unbound_e, meta_by_id)
    grm8_ref_map = {r["id"]: r for r in grm8_ref_ranked}
    grm8_ranked = sorted(
        [grm8_ref_map.get(r["id"], r) for r in grm8_ranked],
        key=lambda x: (-x["cnn_score"], x["vina_affinity_kcal"], x["id"]),
    )
    grm8_mols.update(grm8_ref_mols)
    log(f"GRM8 GNINA docking + exh=8 top-25 refinement complete in {grm8_dock_s}s ({len(grm8_ranked)} scored ligands)")

    # Write full GRM8 ranked CSV
    grm8_csv = OUT / "GRM8_gnina_ranked.csv"
    with grm8_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["rank", "id", "name", "max_phase", "bbb_class", "cns_desirability_4param", "cnn_score", "cnn_affinity", "vina_affinity_kcal", "docked_strain_kcal", "smiles"])
        w.writeheader()
        for idx, r in enumerate(grm8_ranked, start=1):
            w.writerow({"rank": idx, **r})

    grm8_cd_ids = {x["id"] for x in GRM8_CONTROLS + DECOYS}
    grm8_controls_scores = [r for r in grm8_ranked if r["id"] in {x["id"] for x in GRM8_CONTROLS}]
    grm8_decoy_scores = [r for r in grm8_ranked if r["id"] in {x["id"] for x in DECOYS}]
    grm8_lib_ranked = [r for r in grm8_ranked if r["id"] not in grm8_cd_ids]

    # Top 5 GRM8 CNS hits + AZ12216052 PAM + A1ENS native ligand -> Boltz-2 on GRM8 7TM AND Gate-4 Paralog GRM4 7TM!
    grm8_top6 = [r for r in grm8_lib_ranked if r["vina_affinity_kcal"] <= -7.0][:5]
    if len(grm8_top6) < 5:
        grm8_top6 = grm8_lib_ranked[:5]
    grm8_boltz_ligs = [{"id": r["id"], "smiles": r["smiles"]} for r in grm8_top6] + GRM8_CONTROLS
    write_status("RUNNING", "Stage 3b: GRM8 7TM Boltz-2 GPU co-folding")
    try:
        grm8_boltz = run_boltz2_batch(tag="GRM8_7TM", protein_seq=GRM8_7TM_SEQ, ligands=grm8_boltz_ligs, out_dir=WORK)
    except Exception as exc:
        log(f"WARNING: Boltz-2 GRM8 batch failed ({exc}); continuing with GNINA + MMFF94s + PLIF.")
        grm8_boltz = {}

    write_status("RUNNING", "Stage 4: GRM4 7TM Paralog Boltz-2 counter-screen")
    log("=== STAGE 4: Gate-4 Human Paralog Selectivity Counter-Screen (GRM4 7TM: 82.4% 7TM domain / 74.1% full-length identity vs GRM8) ===")
    try:
        grm4_boltz = run_boltz2_batch(tag="GRM4_7TM_PARALOG", protein_seq=GRM4_7TM_SEQ, ligands=grm8_boltz_ligs, out_dir=WORK)
    except Exception as exc:
        log(f"WARNING: Boltz-2 GRM4 batch failed ({exc}); continuing with GRM8 outputs.")
        grm4_boltz = {}

    grm8_top_candidates: list[dict[str, Any]] = []
    for rank_i, r in enumerate(grm8_top6, start=1):
        plif = compute_plif_contacts(grm8_rec, grm8_mols[r["id"]]) if r["id"] in grm8_mols else {}
        b8 = grm8_boltz.get(r["id"], {})
        b4 = grm4_boltz.get(r["id"], {})
        iptm8 = b8.get("boltz2_iptm")
        iptm4 = b4.get("boltz2_iptm")
        aff8 = b8.get("boltz2_affinity_prob")
        aff4 = b4.get("boltz2_affinity_prob")
        d_iptm = round(iptm8 - iptm4, 4) if (iptm8 is not None and iptm4 is not None) else None
        d_aff = round(aff8 - aff4, 4) if (aff8 is not None and aff4 is not None) else None
        grm8_top_candidates.append({
            "gnina_rank": rank_i,
            **r,
            **{k: v for k, v in b8.items() if k != "cif_path"},
            "paralog_grm4_boltz2_iptm": iptm4,
            "paralog_grm4_affinity_prob": aff4,
            "paralog_grm4_affinity_pred_value": b4.get("boltz2_affinity_pred_value"),
            "delta_iptm_grm8_minus_grm4": d_iptm,
            "delta_affinity_prob_grm8_minus_grm4": d_aff,
            "selectivity_flag": (
                "SELECTIVE_FAVOR_GRM8" if (d_iptm is not None and d_iptm >= 0.05) else
                ("NON_SELECTIVE_OR_FAVOR_GRM4" if (d_iptm is not None and d_iptm < 0.0) else "NEAR_NEUTRAL_NEEDS_MD")
            ),
            "plif_gnina_pose": plif,
        })
        if b8.get("cif_path") and Path(b8["cif_path"]).exists():
            shutil.copy2(b8["cif_path"], OUT / f"GRM8_{r['id']}_boltz2.cif")
        if b4.get("cif_path") and Path(b4["cif_path"]).exists():
            shutil.copy2(b4["cif_path"], OUT / f"GRM4_paralog_{r['id']}_boltz2.cif")

    grm8_ctrl_boltz = []
    for ctrl in GRM8_CONTROLS:
        cid = ctrl["id"]
        b8 = grm8_boltz.get(cid, {})
        b4 = grm4_boltz.get(cid, {})
        grm8_ctrl_boltz.append({
            "id": cid,
            "name": ctrl["name"],
            "grm8_boltz2_iptm": b8.get("boltz2_iptm"),
            "grm8_affinity_prob": b8.get("boltz2_affinity_prob"),
            "grm4_boltz2_iptm": b4.get("boltz2_iptm"),
            "grm4_affinity_prob": b4.get("boltz2_affinity_prob"),
            "delta_iptm_grm8_minus_grm4": (
                round(b8["boltz2_iptm"] - b4["boltz2_iptm"], 4)
                if ("boltz2_iptm" in b8 and "boltz2_iptm" in b4)
                else None
            ),
        })

    pebp_ctrl_boltz = {
        "id": PEBP1_CONTROLS[0]["id"],
        "name": PEBP1_CONTROLS[0]["name"],
        **{k: v for k, v in pebp_boltz.get(PEBP1_CONTROLS[0]["id"], {}).items() if k != "cif_path"},
    }

    summary = {
        "schema_version": "1.0",
        "executed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "execution_environment": env_info,
        "total_runtime_s": round(time.perf_counter() - t_start, 1),
        "library_id": "CNS_REPURPOSING_LIBRARY_V1",
        "library_smi_sha256": actual_smi_sha,
        "library_compounds_3d_prepped": n_lib_ok,
        "gates_executed": [
            "Gate-0 Global Clinical Benchmark (SLC6A4 PDB 5I6X + 4 FDA SSRIs vs 50 CNS non-SSRIs)",
            "Gate-1 Full-Library GNINA GPU CNN Docking (1,054 CNS drugs on PEBP1 PDB 1BEH & GRM8 PDB 9MB9)",
            "Gate-2 Boltz-2 GPU Co-Folding (ipTM + affinity_probability_binary + affinity_pred_value) + RDKit MMFF94s Strain + 3D PLIF",
            "Gate-4 Human Paralog Selectivity Counter-Screen (GRM8 7TM vs GRM4 7TM: 82.4% 7TM domain / 74.1% full-length identity via Boltz-2)",
        ],
        "gates_pending": [
            "Gate-3 Explicit-Solvent 10 ns OpenMM Molecular Dynamics RMSD (next stage)",
            "Independent 2nd-owner GPU blind replication (required for Rung 3)",
            "Wet-lab biophysical binding / functional assay (SPR / NanoDSF / cAMP PAM)",
        ],
        "gate0_clinical_benchmark_slc6a4": gate0_slc6a4,
        "pilots": {
            "PEBP1": {
                "gene": "PEBP1",
                "uniprot": "P30086",
                "pdb_id": "1BEH",
                "resolution_angstrom": 1.75,
                "structure": pebp_meta,
                "gnina_ligands_scored": len(pebp_ranked),
                "gnina_docking_s": pebp_dock_s,
                "controls_gnina": pebp_controls_scores,
                "decoys_gnina": pebp_decoy_scores,
                "control_boltz2": pebp_ctrl_boltz,
                "top_candidates": pebp_top_candidates,
                "csv_file": pebp_csv.name,
                "csv_sha256": sha256_file(pebp_csv),
            },
            "GRM8": {
                "gene": "GRM8",
                "uniprot": "O00222",
                "pdb_id": "9MB9",
                "resolution_angstrom": 2.97,
                "paralog_counterscreen_gene": "GRM4",
                "paralog_uniprot": "Q14833",
                "paralog_identity_pct": 74.1,
                "paralog_7tm_identity_pct": 82.4,
                "structure": grm8_meta,
                "gnina_ligands_scored": len(grm8_ranked),
                "gnina_docking_s": grm8_dock_s,
                "controls_gnina": grm8_controls_scores,
                "decoys_gnina": grm8_decoy_scores,
                "controls_boltz2_with_grm4_counterscreen": grm8_ctrl_boltz,
                "top_candidates": grm8_top_candidates,
                "csv_file": grm8_csv.name,
                "csv_sha256": sha256_file(grm8_csv),
            },
        },
        "disclaimer": "research synthesis, not medical advice",
    }

    res_json = OUT / "pilot_gpu_results.json"
    res_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Package summary JSON, ranked CSVs, and Boltz-2 CIF structures cleanly into one zip
    zip_path = OUT / "pilot_gpu_results.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT.iterdir()):
            if p.name.endswith((".json", ".csv", ".cif")):
                zf.write(p, arcname=p.name)
    log(f"ALL DONE in {summary['total_runtime_s']}s! Bundle written to {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")
    write_status("DONE", f"Completed in {summary['total_runtime_s']}s")
    log("DONE_MARKER:SWARM_HUNT_COLAB_SUCCESS")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback

        tb = traceback.format_exc()
        log(f"FATAL ERROR:\n{tb}")
        write_status("ERROR", str(exc))
        raise
