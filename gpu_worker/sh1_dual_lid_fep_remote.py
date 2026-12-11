#!/usr/bin/env python3
"""SH-1 GPU Worker: Protein-Side Single-Residue Alchemical FEP + Dual-Lid
(cis-CR3 + trans-UCR2) PDE4B vs PDE4D Selectivity Engine (12-Compound PoC).

Executes on Google Colab GPU (A100 / L4 / T4) via pure-HTTPS Colab MCP:
  Stage 0: Micromamba conda-forge environment (OpenMM >=8.1, OpenMMForceFields,
           OpenFF-Toolkit 2.2 Sage, PDBFixer, pymbar >=4.0, RDKit, xTB, SciPy)
           + GNINA 1.3.3 static binary + isolated CUDA 12 libs.
  Stage 1: Crystal prep for 4MYQ Chain A (cis-CR3, LEU674, ZN703/MG702),
           3G45 Chain A (trans-UCR2 4B, TYR274, ZN801/MG802),
           3G4G Chain A (trans-UCR2 4D, PHE196 [=Phe271], ZN801/MG802),
           and 4MYQ Open core (CR3 stripped, rseq <= 658).
           Multi-state GNINA CNN_affinity docking (exhaustiveness=16) for all 12 PoC
           compounds (superposing 3G4G UCR2-4D poses into 3G45 coordinate frame when
           3G4G yields superior UCR2 engagement, e.g., for zatolmilast).
           Optional Boltz-2 homodimer (2x [UCR2+cat]) co-folding verification.
  Stage 2: Protein-side single-residue dual-topology alchemical FEP in OpenMM:
           - cis-CR3:    LEU674 (PDE4B) -> GLN674 (PDE4D Gln594) [4MYQ A]
           - trans-UCR2: TYR274 (PDE4B) -> PHE274 (PDE4D Phe271) [3G45 A]
           Cycle: ddG_bind(4B->4D; L) = dG_alch_bound(L; 4B->4D) - dG_alch_apo(4B->4D)
           12-window 3-stage softcore protocol (decouple A elec -> swap A/B LJ
           Beutler softcore -> couple B elec), HMR 3.0 amu, dt=4 fs, explicit TIP3P
           water + 0.15 M NaCl + tetrahedral ZN2+/MG2+-uOH- coordination restraints
           (HID410/HID446/ASP447/ASP564), exact pymbar.MBAR free energies & overlaps.
  Stage 3: GFN2-xTB / ALPB(water) local conformational strain (E_bound - E_opt)
           AND 6 A Zn2+/Mg2+-uOH- active-site cluster polarization energy.
  Stage 4: Coupled 3-state Boltzmann partition function (Open + cis-CR3 + trans-UCR2),
           strict adjudication against pre-registered SH-1 kill criterion:
             PASS iff Spearman rho >= +0.4098 (+0.20 over best static CR3 +0.2098)
             AND zatolmilast ddG_(4B-4D) >= +1.20 kcal/mol (favoring PDE4D),
           plus 2-panel diagnostic figure + sh1_dual_lid_fep_poc_results_v1.json.

Strict research-use-only physics benchmark; zero clinical/therapeutic claims.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE = Path(os.environ.get("SH1_BASE", "/content"))
LOCAL_TMP = Path(os.environ.get("SH1_LOCAL_TMP", str(BASE)))
WORK = BASE / "sh1_gpu"
OUT = BASE / "sh1_out"
MAMBA_BIN = LOCAL_TMP / "micromamba"
MAMBA_ROOT = LOCAL_TMP / "mamba_root"
SH1_ENV = MAMBA_ROOT / "envs" / "sh1"
SH1_PY = SH1_ENV / "bin" / "python"
XTB_BIN = SH1_ENV / "bin" / "xtb"
GNINA_BIN = LOCAL_TMP / "gnina"
CU12_LIB = LOCAL_TMP / "cu12_libs"

RT_300 = 0.001987204 * 300.0  # 0.59616 kcal/mol


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
    print(f"[{ts}] {msg}", flush=True)


def run_cmd(cmd: list[str] | str, *, cwd: Path | None = None, env: dict[str, str] | None = None,
            timeout: int = 3600, check: bool = True, stream: bool = False) -> subprocess.CompletedProcess:
    shell = isinstance(cmd, str)
    label = cmd if shell else " ".join(str(x) for x in cmd)
    log(f"$ {label[:200]}")
    if stream:
        proc = subprocess.Popen(
            cmd, cwd=str(cwd) if cwd else None, env=env, shell=shell,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        assert proc.stdout is not None
        out_lines: list[str] = []
        t0 = time.time()
        for line in proc.stdout:
            out_lines.append(line)
            s = line.rstrip("\r\n")
            if s:
                print(s[:240], flush=True)
            if time.time() - t0 > timeout:
                proc.kill()
                raise RuntimeError(f"Command timed out after {timeout}s: {label[:160]}")
        rc = proc.wait()
        full_out = "".join(out_lines)
        if rc != 0 and check:
            tail = "\n".join(full_out.splitlines()[-40:])
            raise RuntimeError(f"Command failed (rc={rc}): {label[:160]}\n{tail}")
        return subprocess.CompletedProcess(cmd, rc, full_out, "")
    res = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, shell=shell,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    if res.returncode != 0 and check:
        tail = "\n".join((res.stdout or "").splitlines()[-40:])
        raise RuntimeError(f"Command failed (rc={res.returncode}): {label[:160]}\n{tail}")
    return res


def ensure_dirs() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    LOCAL_TMP.mkdir(parents=True, exist_ok=True)


def setup_environment() -> None:
    log("=== STAGE 0: Hardware, Micromamba OpenMM/OpenFF/xTB & GNINA Setup ===")
    smi = run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], check=False)
    log(f"GPU: {(smi.stdout or '').strip()} | vCPUs={os.cpu_count()}")

    if not MAMBA_BIN.exists():
        log("Downloading static micromamba binary from GitHub releases...")
        run_cmd(
            f"curl -fSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64 "
            f"-o {MAMBA_BIN} && chmod +x {MAMBA_BIN}",
            timeout=180,
        )

    if not SH1_PY.exists():
        log(f"Creating conda-forge SH-1 environment on local disk {MAMBA_ROOT} (OpenMM, OpenFF, PDBFixer, pymbar, RDKit, xTB, OpenBabel)...")
        m_env = os.environ.copy()
        m_env["MAMBA_EXTRACT_THREADS"] = "4"
        m_env["OMP_NUM_THREADS"] = "4"
        run_cmd(
            [
                str(MAMBA_BIN), "create", "-y", "-r", str(MAMBA_ROOT), "-n", "sh1",
                "--channel-priority", "strict",
                "-c", "conda-forge",
                "python=3.11", "openmm>=8.1", "cuda-version>=12.0,<13.0", "openmmforcefields",
                "openff-toolkit-base", "ambertools", "pdbfixer", "pymbar>=4.0",
                "rdkit", "xtb", "scipy", "numpy", "matplotlib", "biopython", "openbabel",
            ],
            env=m_env,
            timeout=600,
            stream=True,
        )

    # Verify OpenMM CUDA platform + xTB inside SH1_ENV
    chk = run_cmd(
        [
            str(SH1_PY), "-c",
            "import openmm, openff.toolkit, pymbar, rdkit, pdbfixer; "
            "plats=[openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]; "
            "print('OpenMM:', openmm.__version__, 'Platforms:', plats, 'pymbar:', pymbar.__version__); "
            "assert 'CUDA' in plats, f'CUDA platform missing from OpenMM! Got: {plats}'",
        ],
        timeout=60,
    )
    log(f"SH-1 Env Check: {(chk.stdout or '').strip()}")
    if XTB_BIN.exists():
        xv = run_cmd([str(XTB_BIN), "--version"], check=False, timeout=30)
        first_line = next((l.strip() for l in (xv.stdout or "").splitlines() if "xtb" in l.lower()), "ok")
        log(f"xTB Check: {first_line}")

    # Install isolated CUDA 12 runtime libs + GNINA 1.3.3 static binary (same proven path as P1-P4)
    if not CU12_LIB.exists():
        CU12_LIB.mkdir(parents=True, exist_ok=True)
        run_cmd(
            [
                sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--upgrade",
                "--target", str(CU12_LIB),
                "nvidia-cuda-runtime-cu12", "nvidia-cuda-nvrtc-cu12", "nvidia-nvtx-cu12",
                "nvidia-cublas-cu12", "nvidia-cudnn-cu12", "nvidia-cufft-cu12",
                "nvidia-curand-cu12", "nvidia-cusolver-cu12", "nvidia-cusparse-cu12",
            ],
            timeout=300,
        )
    if not GNINA_BIN.exists():
        log("Downloading GNINA 1.3.3 (gnina.cuda12.8.static)...")
        urllib.request.urlretrieve(
            "https://github.com/gnina/gnina/releases/download/v1.3.3/gnina.cuda12.8.static",
            GNINA_BIN,
        )
        os.chmod(GNINA_BIN, 0o755)

    # Download crystal PDB templates (4MYQ, 3G45, 3G4G)
    for pid in ("4MYQ", "3G45", "3G4G"):
        p = WORK / f"{pid}.pdb"
        if not p.exists():
            urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pid}.pdb", p)
            log(f"Downloaded {pid}.pdb ({p.stat().st_size} bytes)")


def gnina_env() -> dict[str, str]:
    env = os.environ.copy()
    lib_dirs = []
    if CU12_LIB.exists():
        for p in CU12_LIB.rglob("*.so*"):
            d = str(p.parent)
            if d not in lib_dirs:
                lib_dirs.append(d)
    prev = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([prev] if prev else []))
    return env


def run_sh1_inner_worker() -> None:
    """Delegate Stages 1-4 into the isolated SH1 conda-forge Python environment."""
    inner_script = WORK / "sh1_inner_engine.py"
    inner_script.write_text(INNER_ENGINE_SOURCE, encoding="utf-8")
    env = gnina_env()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["MPLBACKEND"] = "Agg"
    env["SH1_WORK"] = str(WORK)
    env["SH1_OUT"] = str(OUT)
    env["GNINA_BIN"] = str(GNINA_BIN)
    env["XTB_BIN"] = str(XTB_BIN)
    # Run unbuffered and stream live to stdout so runner sees real-time progress!
    proc = subprocess.Popen(
        [str(SH1_PY), "-u", str(inner_script)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"sh1_inner_engine.py failed with rc={rc}")


# ==============================================================================
# INNER ENGINE (executed inside /content/mamba_root/envs/sh1/bin/python)
# ==============================================================================
INNER_ENGINE_SOURCE = r'''#!/usr/bin/env python3
"""Inner SH-1 Engine running inside conda-forge OpenMM/OpenFF/pymbar/RDKit/xTB env."""

from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
os.environ["MPLBACKEND"] = "Agg"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rdkit import Chem
from rdkit.Chem import AllChem

import openmm
from openmm import app, unit
from openmmforcefields.generators import SMIRNOFFTemplateGenerator
from openff.toolkit.topology import Molecule as OFFMolecule
import pdbfixer
import pymbar

WORK = Path(os.environ["SH1_WORK"])
OUT = Path(os.environ["SH1_OUT"])
GNINA_BIN = Path(os.environ["GNINA_BIN"])
XTB_BIN = Path(os.environ["XTB_BIN"])

RT_300 = 0.001987204 * 300.0  # kcal/mol
KB_T_KJ = 8.314462618e-3 * 300.0  # kJ/mol
KJ_TO_KCAL = 1.0 / 4.184

# 12-window 3-stage alchemical schedule (eliminates electrostatic collapse & maximizes MBAR overlap):
#   lam_elec_A:  1 -> 0  (decouple WT A-only charges first)
#   lam_steric:  0 -> 1  (softcore swap A-only LJ off & B-only LJ on)
#   lam_elec_B:  0 -> 1  (turn on MUT B-only charges last)
#   lam_core_q:  0 -> 1  (interpolate shared ring/backbone partial charges smoothly)
LAMBDA_SCHEDULE = [
    (1.00, 0.00, 0.00, 0.00),  # 0: pure WT (4B)
    (0.50, 0.00, 0.00, 0.15),  # 1: half-decouple A elec
    (0.00, 0.00, 0.00, 0.30),  # 2: A elec off
    (0.00, 0.15, 0.00, 0.40),  # 3: steric swap
    (0.00, 0.30, 0.00, 0.45),  # 4
    (0.00, 0.45, 0.00, 0.50),  # 5
    (0.00, 0.55, 0.00, 0.50),  # 6
    (0.00, 0.70, 0.00, 0.55),  # 7
    (0.00, 0.85, 0.00, 0.65),  # 8
    (0.00, 1.00, 0.00, 0.75),  # 9: steric complete, B elec off
    (0.00, 1.00, 0.50, 0.88),  # 10: half-couple B elec
    (0.00, 1.00, 1.00, 1.00),  # 11: pure MUT (4D)
]

# Tunable per-window MD lengths (env-overridable for fast smoke test vs full PoC)
EQ_PS = float(os.environ.get("SH1_EQ_PS", "40.0"))
PROD_PS = float(os.environ.get("SH1_PROD_PS", "200.0"))
SAMPLE_EVERY_PS = float(os.environ.get("SH1_SAMPLE_PS", "2.0"))
DT_FS = float(os.environ.get("SH1_DT_FS", "4.0"))


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
    print(f"[{ts}] [SH1] {msg}", flush=True)


# ------------------------------------------------------------------------------
# STAGE 1: Receptor Preparation, 3G4G->3G45 Superposition & 3-State GNINA Docking
# ------------------------------------------------------------------------------
def extract_receptor_and_ligand(pdb_path: Path, chain: str, lig_resn: str,
                                max_rseq: int | None = None,
                                out_rec: Path | None = None,
                                out_lig: Path | None = None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Extract clean receptor (protein + ZN + MG + bridging catalytic water) and co-ligand."""
    prot_lines = []
    metal_lines = []
    water_lines = []
    lig_lines = []
    lig_coords = []
    metals: dict[str, np.ndarray] = {}

    for line in pdb_path.read_text(errors="ignore").splitlines():
        rec = line[:6].strip()
        if rec == "ATOM" and line[21] == chain:
            alt = line[16]
            if alt not in (" ", "A"):
                continue
            rseq = int(line[22:26])
            if max_rseq is not None and rseq > max_rseq:
                continue
            prot_lines.append(line[:16] + " " + line[17:])
        elif rec == "HETATM" and line[21] == chain:
            resn = line[17:20].strip()
            alt = line[16]
            if alt not in (" ", "A"):
                continue
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            if resn in ("ZN", "MG"):
                metal_lines.append(line[:16] + " " + line[17:])
                metals[resn] = np.array([x, y, z], dtype=float)
            elif resn == "HOH":
                water_lines.append((np.array([x, y, z], dtype=float), line[:16] + " " + line[17:]))
            elif resn == lig_resn:
                lig_lines.append(line[:16] + " " + line[17:])
                lig_coords.append([x, y, z])

    # Keep ONLY the bridging catalytic water (uOH-/HOH nearest midpoint of ZN & MG, < 3.0 A to both)
    bridge_lines = []
    if "ZN" in metals and "MG" in metals:
        mid = 0.5 * (metals["ZN"] + metals["MG"])
        best_w = None
        for wxyz, wline in water_lines:
            dzn = float(np.linalg.norm(wxyz - metals["ZN"]))
            dmg = float(np.linalg.norm(wxyz - metals["MG"]))
            if dzn < 2.9 and dmg < 2.9:
                dm = float(np.linalg.norm(wxyz - mid))
                if best_w is None or dm < best_w[0]:
                    best_w = (dm, wline)
        if best_w:
            bridge_lines.append(best_w[1])
            metals["BRIDGE_O"] = np.array([
                float(best_w[1][30:38]), float(best_w[1][38:46]), float(best_w[1][46:54])
            ])

    if out_rec is not None:
        out_rec.write_text("\n".join(prot_lines + ["TER"] + metal_lines + ["END"]) + "\n")
    if out_lig is not None and lig_lines:
        out_lig.write_text("\n".join(lig_lines + ["END"]) + "\n")

    center = np.mean(np.array(lig_coords), axis=0) if lig_coords else metals["ZN"]
    return center, metals


def kabsch_transform(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (R, t) mapping P -> Q such that P @ R.T + t ~ Q."""
    cp, cq = P.mean(axis=0), Q.mean(axis=0)
    P0, Q0 = P - cp, Q - cq
    H = P0.T @ Q0
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = Vt.T @ D @ U.T
    t = cq - cp @ R.T
    return R, t


def compute_3g4g_to_3g45_alignment(pdb_3g4g: Path, pdb_3g45: Path) -> tuple[np.ndarray, np.ndarray]:
    """Superpose 3G4G Chain A (PDE4D+UCR2) onto 3G45 Chain A (PDE4B+UCR2) via conserved catalytic CA atoms."""
    def get_ca(p: Path, ch: str) -> dict[int, np.ndarray]:
        out = {}
        for l in p.read_text(errors="ignore").splitlines():
            if l.startswith("ATOM") and l[21] == ch and l[12:16].strip() == "CA":
                out[int(l[22:26])] = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        return out
    ca_4d = get_ca(pdb_3g4g, "A")
    ca_4b = get_ca(pdb_3g45, "A")
    # Residue offset between 3G4G catalytic domain (260..570) and 3G45 (340..650) is +80 (verified: ASP367 <-> ASP447!)
    P, Q = [], []
    for r4d in range(260, 570):
        r4b = r4d + 80
        if r4d in ca_4d and r4b in ca_4b:
            P.append(ca_4d[r4d])
            Q.append(ca_4b[r4b])
    R, t = kabsch_transform(np.array(P), np.array(Q))
    rmsd = float(np.sqrt(np.mean(np.sum((np.array(P) @ R.T + t - np.array(Q)) ** 2, axis=1))))
    log(f"3G4G->3G45 catalytic-core Kabsch superposition ({len(P)} CA pairs): RMSD = {rmsd:.3f} A")
    return R, t


def transform_sdf_mol(mol: Chem.Mol, R: np.ndarray, t: np.ndarray) -> Chem.Mol:
    m2 = Chem.Mol(mol)
    conf = m2.GetConformer()
    for i in range(m2.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        v = np.array([p.x, p.y, p.z]) @ R.T + t
        conf.SetAtomPosition(i, (float(v[0]), float(v[1]), float(v[2])))
    return m2


def prepare_3d_ligand_sdf(smiles: str, cid: str, out_sdf: Path) -> None:
    """Generate clean pH 7.4 protonated 3D conformer SDF via RDKit ETKDGv3 + MMFF94s."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES for {cid}: {smiles}")
    # Deprotonate carboxylic acids at pH 7.4 (critical for A-33, zatolmilast, CHEMBL3114956!)
    rxn = AllChem.ReactionFromSmarts("[C:1](=[O:2])[OH:3]>>[C:1](=[O:2])[O-:3]")
    prods = rxn.RunReactants((mol,))
    if prods:
        mol_ion = prods[0][0]
        try:
            Chem.SanitizeMol(mol_ion)
            mol = mol_ion
        except Exception:
            pass
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 2026
    if AllChem.EmbedMolecule(mol, params) != 0:
        AllChem.EmbedMolecule(mol, randomSeed=2026, useRandomCoords=True)
    try:
        AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s", maxIters=500)
    except Exception:
        AllChem.UFFOptimizeMolecule(mol, maxIters=500)
    mol.SetProp("_Name", cid)
    w = Chem.SDWriter(str(out_sdf))
    w.write(mol)
    w.close()


def parse_best_gnina_sdf(sdf_path: Path) -> tuple[Chem.Mol, dict[str, float]]:
    """Parse GNINA docked SDF picking top CNNaffinity pose (robust to hypervalent sulfoxides)."""
    txt = sdf_path.read_text(errors="ignore")
    blocks = [b.strip() for b in txt.split("$$$$") if b.strip()]
    best_idx = -1
    best_cnn = -1e9
    best_meta: dict[str, float] = {}

    for idx, blk in enumerate(blocks):
        lines = blk.splitlines()
        meta: dict[str, float] = {}
        for i, l in enumerate(lines):
            for tag in ("CNNaffinity", "CNNscore", "minimizedAffinity"):
                if l.strip() in (f"> <{tag}>", f">  <{tag}>") and i + 1 < len(lines):
                    try:
                        meta[tag] = float(lines[i + 1].strip().split()[0])
                    except Exception:
                        pass
        cnn = meta.get("CNNaffinity", -1e9)
        if cnn > best_cnn:
            best_cnn = cnn
            best_idx = idx
            best_meta = meta

    if best_idx < 0:
        raise RuntimeError(f"No poses in {sdf_path}")
    # Load exact best pose via RDKit (fallback sanitize=False if needed)
    supp = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True)
    mol = supp[best_idx]
    if mol is None:
        supp2 = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
        mol = supp2[best_idx]
        if mol is not None:
            Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    return mol, best_meta


def restore_clean_docked_mol(template_sdf: Path, docked_mol: Chem.Mol) -> Chem.Mol:
    """Transfer GNINA docked heavy-atom 3D coordinates onto the clean pH 7.4 RDKit template
    (preserving exact [O-][S+] sulfoxide & carboxylate formal charges/bond orders for OpenFF & xTB)."""
    tmpl = Chem.SDMolSupplier(str(template_sdf), removeHs=False, sanitize=True)[0]
    if tmpl is None:
        return docked_mol
    try:
        tmpl_noH = Chem.RemoveHs(tmpl)
        dock_noH = Chem.RemoveHs(docked_mol, sanitize=False)
        try:
            Chem.SanitizeMol(dock_noH, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        except Exception:
            pass
        match = None
        if dock_noH.GetNumAtoms() == tmpl_noH.GetNumAtoms():
            # Same atom order (standard for GNINA docking of an input SDF) or graph match
            if all(dock_noH.GetAtomWithIdx(i).GetAtomicNum() == tmpl_noH.GetAtomWithIdx(i).GetAtomicNum()
                   for i in range(tmpl_noH.GetNumAtoms())):
                match = tuple(range(tmpl_noH.GetNumAtoms()))
            else:
                # Try generic bond-agnostic substructure match
                q = Chem.Mol(tmpl_noH)
                for b in q.GetBonds():
                    b.SetBondType(Chem.BondType.UNSPECIFIED)
                    b.SetIsAromatic(False)
                m = dock_noH.GetSubstructMatch(q)
                if len(m) == tmpl_noH.GetNumAtoms():
                    match = m
        if match is not None:
            dconf = dock_noH.GetConformer()
            out_noH = Chem.Mol(tmpl_noH)
            out_noH.RemoveAllConformers()
            new_conf = Chem.Conformer(out_noH.GetNumAtoms())
            for ti, di in enumerate(match):
                p = dconf.GetAtomPosition(di)
                new_conf.SetAtomPosition(ti, p)
            out_noH.AddConformer(new_conf, assignId=True)
            out_H = Chem.AddHs(out_noH, addCoords=True)
            Chem.SanitizeMol(out_H)
            return out_H
    except Exception as exc:
        log(f"  [Dock-restore warn] {template_sdf.name}: {exc}")
    # Fallback: ensure explicit hydrogens with coordinates
    try:
        m_fb = Chem.AddHs(docked_mol, addCoords=True)
        Chem.SanitizeMol(m_fb)
        return m_fb
    except Exception:
        return docked_mol


def dock_gnina(receptor_pdb: Path, lig_sdf: Path, center: np.ndarray, out_sdf: Path) -> tuple[Chem.Mol, dict[str, float]]:
    if not out_sdf.exists() or out_sdf.stat().st_size < 100:
        cmd = [
            str(GNINA_BIN),
            "-r", str(receptor_pdb),
            "-l", str(lig_sdf),
            "--center_x", f"{center[0]:.3f}",
            "--center_y", f"{center[1]:.3f}",
            "--center_z", f"{center[2]:.3f}",
            "--size_x", "22.0", "--size_y", "22.0", "--size_z", "22.0",
            "--exhaustiveness", "16",
            "--num_modes", "9",
            "--seed", "2026",
            "--cnn_scoring", "rescore",
            "-o", str(out_sdf),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
        if res.returncode != 0:
            raise RuntimeError(f"GNINA failed on {lig_sdf.name}: {res.stdout[-500:]}")
    raw_mol, meta = parse_best_gnina_sdf(out_sdf)
    return restore_clean_docked_mol(lig_sdf, raw_mol), meta


# ------------------------------------------------------------------------------
# STAGE 2: Pure-OpenMM Protein-Side Single-Residue Dual-Topology Alchemical FEP
# ------------------------------------------------------------------------------
def prepare_clean_protein_for_openmm(raw_pdb: Path, chain: str, out_pdb: Path,
                                     his_hid_rseqs: set[int]) -> None:
    """Fix missing heavy atoms/hydrogens with PDBFixer, cleanly splitting crystal chain gaps
    (e.g., 4MYQ 658|671 CR3 linker and 3G45 281|323 UCR2 linker) into separate capped chains,
    explicitly adding Amber14 HID (HD1 only, NE2 lone pair -> Zn2+) on Zn-coordinating His."""
    # Pre-split target chain at residue-number gaps (>1) into distinct PDB chains with TER records
    seg_lines = []
    seg_idx = 0
    seg_chains = "ABCDEFGHIJKLMN"
    prev_rseq: int | None = None
    for l in raw_pdb.read_text(errors="ignore").splitlines():
        if l.startswith("ATOM") and l[21] == chain and l[16] in (" ", "A"):
            rseq = int(l[22:26])
            if prev_rseq is not None and (rseq - prev_rseq) > 1:
                seg_lines.append("TER")
                seg_idx += 1
            ch_id = seg_chains[min(seg_idx, len(seg_chains) - 1)]
            seg_lines.append(l[:16] + " " + l[17:21] + ch_id + l[22:])
            prev_rseq = rseq
    seg_lines.append("TER")
    seg_lines.append("END")
    pre_pdb = out_pdb.with_suffix(".pre.pdb")
    pre_pdb.write_text("\n".join(seg_lines) + "\n")

    fixer = pdbfixer.PDBFixer(filename=str(pre_pdb))
    fixer.findMissingResidues()
    # Do NOT model long disordered N/C terminal tails or missing crystal loops -> keep crystal fold exact
    fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()

    # Use OpenMM Modeller.addHydrogens with explicit Amber14 'HID' variant on Zn-coordinating histidines
    ff_prot = app.ForceField("amber14-all.xml")
    mod = app.Modeller(fixer.topology, fixer.positions)
    hid_ids = {str(x) for x in his_hid_rseqs}
    variants = [
        "HID" if (r.name == "HIS" and str(r.id).strip() in hid_ids) else None
        for r in mod.topology.residues()
    ]
    mod.addHydrogens(ff_prot, pH=7.4, variants=variants)

    tmp = out_pdb.with_suffix(".tmp.pdb")
    with open(tmp, "w") as fh:
        app.PDBFile.writeFile(mod.topology, mod.positions, fh, keepIds=True)

    # Extract original ZN & MG HETATM records from raw_pdb, each on its own chain separated by TER
    metal_blocks: list[str] = []
    metal_chains = ["Y", "Z", "W", "X"]
    m_i = 0
    for l in raw_pdb.read_text(errors="ignore").splitlines():
        if l.startswith("HETATM") and l[21] == chain and l[17:20].strip() in ("ZN", "MG") and l[16] in (" ", "A"):
            mc = metal_chains[m_i % len(metal_chains)]
            m_i += 1
            metal_blocks.append(l[:16] + " " + l[17:21] + mc + l[22:])
            metal_blocks.append("TER")

    clean_lines = [l for l in tmp.read_text().splitlines() if not l.startswith("END")]
    out_pdb.write_text("\n".join(clean_lines + metal_blocks + ["END"]) + "\n")
    tmp.unlink(missing_ok=True)
    pre_pdb.unlink(missing_ok=True)


def extract_amber_sidechain_template(resname: str) -> dict[str, Any]:
    """Build a reference capped tripeptide (ALA-RES-ALA) in Amber14 to extract exact sidechain
    nonbonded (q, sigma, epsilon) and internal bonded (bonds, angles, torsions, 1-4) parameters."""
    # Build minimal capped residue coordinates via PDBFixer / RDKit peptide SMILES?
    # Even simpler: write a 3-residue ALA-{resname}-ALA minimal backbone PDB, run PDBFixer.addMissingAtoms+Hydrogens!
    # Standard extended backbone coords for residues 1, 2, 3:
    backbone = [
        # Res 1: ALA
        (1, "ALA", "N",  0.000,  0.000, 0.000),
        (1, "ALA", "CA", 1.458,  0.000, 0.000),
        (1, "ALA", "C",  2.009,  1.420, 0.000),
        (1, "ALA", "O",  1.251,  2.390, 0.000),
        # Res 2: TARGET
        (2, "TARGET", "N",  3.330,  1.510, 0.000),
        (2, "TARGET", "CA", 3.970,  2.820, 0.000),
        (2, "TARGET", "C",  5.490,  2.700, 0.000),
        (2, "TARGET", "O",  6.040,  1.600, 0.000),
        # Res 3: ALA
        (3, "ALA", "N",  6.150,  3.850, 0.000),
        (3, "ALA", "CA", 7.600,  3.920, 0.000),
        (3, "ALA", "C",  8.150,  5.340, 0.000),
        (3, "ALA", "O",  7.390,  6.310, 0.000),
    ]
    lines = []
    serial = 1
    for rseq, rn, an, x, y, z in backbone:
        rname = resname if rn == "TARGET" else rn
        elem = an[0]
        lines.append(
            f"ATOM  {serial:5d}  {an:<3s} {rname:3s} A{rseq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}"
        )
        serial += 1
    lines.append("END")
    tmp_in = WORK / f"ref_{resname}_{os.getpid()}_in.pdb"
    tmp_in.write_text("\n".join(lines) + "\n")

    fixer = pdbfixer.PDBFixer(filename=str(tmp_in))
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.4)

    ff = app.ForceField("amber14-all.xml")
    sys_ref = ff.createSystem(fixer.topology, nonbondedMethod=app.NoCutoff)

    # Map residue 2 atoms
    res2 = list(fixer.topology.residues())[1]
    r2_atoms = {a.index: a.name for a in res2.atoms()}
    r2_idx_by_name = {a.name: a.index for a in res2.atoms()}
    r2_pos = {}
    for a in res2.atoms():
        p = fixer.positions[a.index].value_in_unit(unit.nanometer)
        r2_pos[a.name] = np.array([p.x, p.y, p.z], dtype=float)

    nb = next(f for f in sys_ref.getForces() if isinstance(f, openmm.NonbondedForce))
    hb = next(f for f in sys_ref.getForces() if isinstance(f, openmm.HarmonicBondForce))
    ha = next(f for f in sys_ref.getForces() if isinstance(f, openmm.HarmonicAngleForce))
    pt = next(f for f in sys_ref.getForces() if isinstance(f, openmm.PeriodicTorsionForce))

    nonbonded = {}
    for idx, aname in r2_atoms.items():
        q, sig, eps = nb.getParticleParameters(idx)
        nonbonded[aname] = (
            q.value_in_unit(unit.elementary_charge),
            sig.value_in_unit(unit.nanometer),
            eps.value_in_unit(unit.kilojoule_per_mole),
        )

    bonds = []
    for k in range(hb.getNumBonds()):
        i, j, r0, kb = hb.getBondParameters(k)
        if i in r2_atoms and j in r2_atoms:
            bonds.append((r2_atoms[i], r2_atoms[j], r0.value_in_unit(unit.nanometer), kb.value_in_unit(unit.kilojoule_per_mole / unit.nanometer**2)))

    angles = []
    for k in range(ha.getNumAngles()):
        i, j, m, th0, ka = ha.getAngleParameters(k)
        if i in r2_atoms and j in r2_atoms and m in r2_atoms:
            angles.append((r2_atoms[i], r2_atoms[j], r2_atoms[m], th0.value_in_unit(unit.radian), ka.value_in_unit(unit.kilojoule_per_mole / unit.radian**2)))

    torsions = []
    for k in range(pt.getNumTorsions()):
        i, j, m, n, per, ph, kt = pt.getTorsionParameters(k)
        if i in r2_atoms and j in r2_atoms and m in r2_atoms and n in r2_atoms:
            torsions.append((r2_atoms[i], r2_atoms[j], r2_atoms[m], r2_atoms[n], int(per), ph.value_in_unit(unit.radian), kt.value_in_unit(unit.kilojoule_per_mole)))

    exceptions = []
    for k in range(nb.getNumExceptions()):
        i, j, qp, sig, eps = nb.getExceptionParameters(k)
        if i in r2_atoms and j in r2_atoms:
            exceptions.append((
                r2_atoms[i], r2_atoms[j],
                qp.value_in_unit(unit.elementary_charge**2),
                sig.value_in_unit(unit.nanometer),
                eps.value_in_unit(unit.kilojoule_per_mole),
            ))

    masses = {r2_atoms[idx]: sys_ref.getParticleMass(idx).value_in_unit(unit.dalton) for idx in r2_atoms}
    return {
        "resname": resname, "atoms": list(r2_idx_by_name.keys()),
        "positions_nm": r2_pos, "masses": masses, "nonbonded": nonbonded,
        "bonds": bonds, "angles": angles, "torsions": torsions, "exceptions": exceptions,
    }


def build_dual_topology_alchemical_system(
    protein_pdb: Path,
    mutate_rseq: int,
    wt_resname: str,
    mut_resname: str,
    shared_atom_names: set[str],
    wt_tmpl: dict[str, Any],
    mut_tmpl: dict[str, Any],
    lig_mol: Chem.Mol | None = None,
    his_hid_rseqs: set[int] = (410, 446),
) -> tuple[openmm.System, app.Topology, Any, dict[str, Any]]:
    """Build exact dual-topology single-residue alchemical OpenMM System (WT 4B -> MUT 4D)
    in explicit TIP3P water + 0.15 M NaCl + restrained ZN2+/MG2+ coordination + OpenFF 2.2 ligand."""

    pdb = app.PDBFile(str(protein_pdb))
    modeller = app.Modeller(pdb.topology, pdb.positions)

    ff_files = ["amber14-all.xml", "amber14/tip3p.xml"]
    ff = app.ForceField(*ff_files)

    lig_atom_indices_set: set[int] = set()
    if lig_mol is not None:
        # Parameterize ligand via OpenFF 2.2.0 Sage (AM1-BCC / ELF10; fast fallback to Gasteiger if needed)
        off_mol = OFFMolecule.from_rdkit(lig_mol, allow_undefined_stereo=True)
        try:
            off_mol.assign_partial_charges(partial_charge_method="am1bcc")
        except Exception as exc:
            log(f"  [OpenFF warn] AM1-BCC fallback to gasteiger: {exc}")
            off_mol.assign_partial_charges(partial_charge_method="gasteiger")
        smirnoff = SMIRNOFFTemplateGenerator(molecules=[off_mol], forcefield="openff-2.2.0.offxml")
        ff.registerTemplateGenerator(smirnoff.generator)
        lig_top = off_mol.to_topology().to_openmm()
        conf = lig_mol.GetConformer()
        lig_pos = [
            openmm.Vec3(conf.GetAtomPosition(i).x * 0.1, conf.GetAtomPosition(i).y * 0.1, conf.GetAtomPosition(i).z * 0.1)
            for i in range(lig_mol.GetNumAtoms())
        ] * unit.nanometer
        n_before = modeller.topology.getNumAtoms()
        modeller.add(lig_top, lig_pos)
        lig_atom_indices_set = set(range(n_before, modeller.topology.getNumAtoms()))

    # Add explicit TIP3P water box (0.85 nm padding) + 0.15 M NaCl neutralizing counterions
    modeller.addSolvent(ff, model="tip3p", padding=0.85 * unit.nanometer, ionicStrength=0.15 * unit.molar, neutralize=True)

    # Create base WT OpenMM System (PME, HMR 3.0 amu for 4 fs timestep!)
    system = ff.createSystem(
        modeller.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=0.9 * unit.nanometer,
        constraints=app.HBonds,
        hydrogenMass=3.0 * unit.amu,
    )
    pos_nm: list[openmm.Vec3] = [
        openmm.Vec3(float(p.x), float(p.y), float(p.z))
        for p in modeller.positions.value_in_unit(unit.nanometer)
    ]

    # Find target mutated residue atoms in modeller.topology
    target_res = None
    for r in modeller.topology.residues():
        if str(r.id).strip() == str(mutate_rseq) and r.name in (wt_resname, "TYR", "LEU"):
            target_res = r
            break
    if target_res is None:
        raise RuntimeError(f"Could not find residue {wt_resname}{mutate_rseq} in {protein_pdb}")

    wt_atoms_by_name = {a.name: a.index for a in target_res.atoms()}
    a_only_names = [nm for nm in wt_atoms_by_name if nm not in shared_atom_names]
    b_only_names = [nm for nm in mut_tmpl["atoms"] if nm not in shared_atom_names]
    a_only_idx = {wt_atoms_by_name[nm] for nm in a_only_names}

    # Align mut_tmpl sidechain coordinates onto target_res shared anchor atoms (N, CA, C, CB)
    anchor_names = [nm for nm in ("N", "CA", "C", "CB") if nm in wt_atoms_by_name and nm in mut_tmpl["positions_nm"]]
    if len(anchor_names) < 3:
        anchor_names = [nm for nm in shared_atom_names if nm in wt_atoms_by_name and nm in mut_tmpl["positions_nm"]][:4]
    P_ref = np.array([mut_tmpl["positions_nm"][nm] for nm in anchor_names])
    Q_sys = np.array([[pos_nm[wt_atoms_by_name[nm]].x, pos_nm[wt_atoms_by_name[nm]].y, pos_nm[wt_atoms_by_name[nm]].z] for nm in anchor_names])
    R_al, t_al = kabsch_transform(P_ref, Q_sys)

    # Locate core forces
    nb = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    hb = next(f for f in system.getForces() if isinstance(f, openmm.HarmonicBondForce))
    ha = next(f for f in system.getForces() if isinstance(f, openmm.HarmonicAngleForce))
    pt = next(f for f in system.getForces() if isinstance(f, openmm.PeriodicTorsionForce))

    # Add B-only particles to system + positions + NonbondedForce (initially zeroed; handled by CustomNonbondedForce + offsets!)
    b_idx_by_name: dict[str, int] = {}
    for nm in b_only_names:
        mass = mut_tmpl["masses"][nm]
        if mass < 2.0:
            mass = 3.0  # match HMR for 4 fs stability!
        new_idx = system.addParticle(mass * unit.dalton)
        b_idx_by_name[nm] = new_idx
        pos_b = mut_tmpl["positions_nm"][nm] @ R_al.T + t_al
        pos_nm.append(openmm.Vec3(float(pos_b[0]), float(pos_b[1]), float(pos_b[2])))
        nb.addParticle(0.0, 0.3, 0.0)  # zeroed in PME NonbondedForce; charge added via global offset & LJ via softcore CustomNonbondedForce!

    b_only_idx = set(b_idx_by_name.values())
    mut_all_idx = {**{nm: wt_atoms_by_name[nm] for nm in shared_atom_names if nm in wt_atoms_by_name}, **b_idx_by_name}

    # Add B-sidechain bonded terms (lambda-independent: exact cancellation between bound and apo!)
    # Constrain B-only X-H bonds (matching constraints=app.HBonds for 4 fs HMR stability!)
    for a1, a2, r0, kb in mut_tmpl["bonds"]:
        if a1 in b_only_names or a2 in b_only_names:
            if a1 in mut_all_idx and a2 in mut_all_idx:
                if mut_tmpl["masses"][a1] < 2.0 or mut_tmpl["masses"][a2] < 2.0:
                    system.addConstraint(mut_all_idx[a1], mut_all_idx[a2], r0)
                else:
                    hb.addBond(mut_all_idx[a1], mut_all_idx[a2], r0, kb)
    for a1, a2, a3, th0, ka in mut_tmpl["angles"]:
        if any(x in b_only_names for x in (a1, a2, a3)):
            if all(x in mut_all_idx for x in (a1, a2, a3)):
                ha.addAngle(mut_all_idx[a1], mut_all_idx[a2], mut_all_idx[a3], th0, ka)
    for a1, a2, a3, a4, per, ph, kt in mut_tmpl["torsions"]:
        if any(x in b_only_names for x in (a1, a2, a3, a4)):
            if all(x in mut_all_idx for x in (a1, a2, a3, a4)):
                pt.addTorsion(mut_all_idx[a1], mut_all_idx[a2], mut_all_idx[a3], mut_all_idx[a4], per, ph, kt)

    # Register global alchemical parameters in NonbondedForce (PME electrostatics!)
    nb.addGlobalParameter("lam_elec_A", 1.0)
    nb.addGlobalParameter("lam_elec_B", 0.0)
    nb.addGlobalParameter("lam_core_q", 0.0)

    # Save WT (q, sig, eps) for A-only atoms, then zero their base (q, eps) in NonbondedForce & drive q via lam_elec_A!
    a_lj_params: dict[int, tuple[float, float]] = {}
    for nm in a_only_names:
        idx = wt_atoms_by_name[nm]
        q, sig, eps = nb.getParticleParameters(idx)
        qv = q.value_in_unit(unit.elementary_charge)
        sv = sig.value_in_unit(unit.nanometer)
        ev = eps.value_in_unit(unit.kilojoule_per_mole)
        a_lj_params[idx] = (sv, ev)
        nb.setParticleParameters(idx, 0.0, sv, 0.0)
        if abs(qv) > 1e-8:
            nb.addParticleParameterOffset("lam_elec_A", idx, qv, 0.0, 0.0)

    # Drive B-only charges in PME NonbondedForce via lam_elec_B!
    b_lj_params: dict[int, tuple[float, float]] = {}
    for nm in b_only_names:
        idx = b_idx_by_name[nm]
        qv, sv, ev = mut_tmpl["nonbonded"][nm]
        b_lj_params[idx] = (sv, ev)
        if abs(qv) > 1e-8:
            nb.addParticleParameterOffset("lam_elec_B", idx, qv, 0.0, 0.0)

    # Interpolate shared-atom partial charges (e.g., CZ/CE/CD in Y->F or CB/CA in L->Q) smoothly via lam_core_q!
    # Verify exact net charge neutrality at lam=0 and lam=1!
    q_sum_A = sum(wt_tmpl["nonbonded"][nm][0] for nm in wt_atoms_by_name if nm in wt_tmpl["nonbonded"])
    q_sum_B = sum(mut_tmpl["nonbonded"][nm][0] for nm in mut_tmpl["atoms"])
    for nm in shared_atom_names:
        if nm in wt_atoms_by_name and nm in mut_tmpl["nonbonded"]:
            idx = wt_atoms_by_name[nm]
            qA, sigA, epsA = nb.getParticleParameters(idx)
            qA_v = qA.value_in_unit(unit.elementary_charge)
            qB_v = mut_tmpl["nonbonded"][nm][0]
            dq = qB_v - qA_v
            if abs(dq) > 1e-7:
                nb.addParticleParameterOffset("lam_core_q", idx, dq, 0.0, 0.0)
    log(f"  Charge neutrality check ({wt_resname}{mutate_rseq}->{mut_resname}): q_A={q_sum_A:+.5f}, q_B={q_sum_B:+.5f}")

    # Collect existing NonbondedForce exceptions & add A-B cross exclusions + B internal exceptions!
    existing_exc: dict[tuple[int, int], int] = {}
    for k in range(nb.getNumExceptions()):
        i, j, qp, sig, eps = nb.getExceptionParameters(k)
        pair = (min(i, j), max(i, j))
        existing_exc[pair] = k
        # Zero out A-only LJ/charge exceptions inside NonbondedForce so dummy-state exceptions don't double-count
        if (i in a_only_idx) or (j in a_only_idx):
            nb.setExceptionParameters(k, i, j, 0.0, 0.3, 0.0)

    # Exclude ALL A-only <-> B-only pairs AND all intra-A-only / intra-B-only pairs in NonbondedForce!
    # (Prevents 1-5 internal Coulomb collapse when softcore LJ is scaled down; cancels identically between bound and apo!)
    a_list = sorted(a_only_idx)
    b_list = sorted(b_only_idx)
    for ia in a_list:
        for ib in b_list:
            pair = (min(ia, ib), max(ia, ib))
            if pair not in existing_exc:
                existing_exc[pair] = nb.addException(ia, ib, 0.0, 0.3, 0.0)
    for idx_i in range(len(a_list)):
        for idx_j in range(idx_i + 1, len(a_list)):
            pair = (a_list[idx_i], a_list[idx_j])
            if pair not in existing_exc:
                existing_exc[pair] = nb.addException(pair[0], pair[1], 0.0, 0.3, 0.0)
    for idx_i in range(len(b_list)):
        for idx_j in range(idx_i + 1, len(b_list)):
            pair = (b_list[idx_i], b_list[idx_j])
            if pair not in existing_exc:
                existing_exc[pair] = nb.addException(pair[0], pair[1], 0.0, 0.3, 0.0)

    # Exclude ALL B-only <-> B-only and B-only <-> shared bonded 1-2/1-3/1-4 pairs in NonbondedForce!
    # (1-4 scaled interactions within B-only / A-only cancel between bound & apo, so excluding 1-2/1-3/1-4 avoids clash!)
    for a1, a2, qp, sig, eps in mut_tmpl["exceptions"]:
        if (a1 in b_only_names or a2 in b_only_names) and (a1 in mut_all_idx and a2 in mut_all_idx):
            i, j = mut_all_idx[a1], mut_all_idx[a2]
            pair = (min(i, j), max(i, j))
            if pair not in existing_exc:
                existing_exc[pair] = nb.addException(i, j, 0.0, 0.3, 0.0)

    # Build Beutler Softcore CustomNonbondedForce for (A-only <-> Environment) and (B-only <-> Environment)!
    # A-only has isA=1, isB=0 (weight = 1 - lam_steric); B-only has isA=0, isB=1 (weight = lam_steric); Env has isA=0, isB=0
    softcore_expr = (
        "4 * eps_comb * lam_eff * ( (1.0 / (alpha * (1.0 - lam_eff)^2 + (r / sig_comb)^6))^2 "
        "                          - (1.0 / (alpha * (1.0 - lam_eff)^2 + (r / sig_comb)^6)) );"
        "lam_eff = (1.0 - lam_steric) * (isA1 + isA2) + lam_steric * (isB1 + isB2);"
        "sig_comb = 0.5 * (sigma1 + sigma2);"
        "eps_comb = sqrt(epsilon1 * epsilon2);"
        "alpha = 0.5;"
    )
    sc_force = openmm.CustomNonbondedForce(softcore_expr)
    sc_force.addGlobalParameter("lam_steric", 0.0)
    sc_force.addPerParticleParameter("sigma")
    sc_force.addPerParticleParameter("epsilon")
    sc_force.addPerParticleParameter("isA")
    sc_force.addPerParticleParameter("isB")
    sc_force.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffPeriodic)
    sc_force.setCutoffDistance(0.9 * unit.nanometer)
    sc_force.setUseLongRangeCorrection(False)

    n_total = system.getNumParticles()
    env_indices = set()
    for idx in range(n_total):
        if idx in a_only_idx:
            sv, ev = a_lj_params[idx]
            sc_force.addParticle([sv, ev, 1.0, 0.0])
        elif idx in b_only_idx:
            sv, ev = b_lj_params[idx]
            sc_force.addParticle([sv, ev, 0.0, 1.0])
        else:
            _, sig, eps = nb.getParticleParameters(idx)
            sc_force.addParticle([sig.value_in_unit(unit.nanometer), eps.value_in_unit(unit.kilojoule_per_mole), 0.0, 0.0])
            env_indices.add(idx)

    # Restrict interaction groups strictly to (A_only <-> Env) and (B_only <-> Env)!
    sc_force.addInteractionGroup(a_only_idx, env_indices)
    sc_force.addInteractionGroup(b_only_idx, env_indices)

    # Mirror ALL NonbondedForce exclusions into sc_force so 1-2/1-3/1-4 bonded pairs are cleanly excluded!
    for (i, j) in existing_exc.keys():
        sc_force.addExclusion(i, j)
    system.addForce(sc_force)

    # Add ZN2+/MG2+ octahedral/tetrahedral harmonic coordination restraints (prevents dimetal active-site drift!)
    coord_force = openmm.HarmonicBondForce()
    metal_idx = {}
    prot_atoms_lookup = {}
    for a in modeller.topology.atoms():
        rname = a.residue.name.strip()
        rid = str(a.residue.id).strip()
        if rname in ("ZN", "MG"):
            metal_idx[rname] = a.index
        elif rname not in ("HOH", "NA", "CL"):
            prot_atoms_lookup[(rid, a.name)] = a.index

    # Verified PDE4B (4MYQ & 3G45) coordinating atoms: HIS410:NE2, HIS446:NE2, ASP447:OD2/OD1, ASP564:OD1
    metal_links = [
        ("ZN", "410", "NE2"), ("ZN", "446", "NE2"), ("ZN", "447", "OD2"), ("ZN", "564", "OD1"),
        ("MG", "447", "OD1"), ("ZN", "MG", None),
    ]
    n_metal_bonds = 0
    for m_nm, r_id, a_nm in metal_links:
        if m_nm not in metal_idx:
            continue
        i = metal_idx[m_nm]
        if a_nm is None:
            if r_id not in metal_idx:
                continue
            j = metal_idx[r_id]
        else:
            j = prot_atoms_lookup.get((r_id, a_nm))
            if j is None:
                continue
        pi, pj = pos_nm[i], pos_nm[j]
        dist_nm = float(math.sqrt((pi.x - pj.x)**2 + (pi.y - pj.y)**2 + (pi.z - pj.z)**2))
        coord_force.addBond(i, j, dist_nm * unit.nanometer, 40000.0 * unit.kilojoule_per_mole / unit.nanometer**2)
        n_metal_bonds += 1
    system.addForce(coord_force)

    # Weak positional restraints (k = 1.0 kcal/mol/A^2 = 418.4 kJ/mol/nm^2) ONLY on distant backbone CA atoms (> 1.2 nm from mutated residue & ligand)
    # Entire 12 A active site + mutated lid + ligand + water shell moves 100% freely!
    ref_pts = [np.array([pos_nm[idx].x, pos_nm[idx].y, pos_nm[idx].z]) for idx in list(a_only_idx) + list(lig_atom_indices_set)]
    ref_arr = np.array(ref_pts)
    pos_res = openmm.CustomExternalForce("0.5 * k_rest * periodicdistance(x, y, z, x0, y0, z0)^2")
    pos_res.addGlobalParameter("k_rest", 418.4)
    pos_res.addPerParticleParameter("x0")
    pos_res.addPerParticleParameter("y0")
    pos_res.addPerParticleParameter("z0")
    n_rest = 0
    for a in modeller.topology.atoms():
        if a.name == "CA" and a.index not in a_only_idx and a.index not in b_only_idx:
            pa = np.array([pos_nm[a.index].x, pos_nm[a.index].y, pos_nm[a.index].z])
            dmin = float(np.min(np.linalg.norm(ref_arr - pa, axis=1)))
            if dmin > 1.20:
                pos_res.addParticle(a.index, [float(pa[0]), float(pa[1]), float(pa[2])])
                n_rest += 1
    system.addForce(pos_res)

    # Add MonteCarloBarostat (1 bar, 300 K) for NPT sampling
    system.addForce(openmm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 25))

    meta = {
        "n_particles": n_total, "n_a_only": len(a_only_idx), "n_b_only": len(b_only_idx),
        "n_metal_bonds": n_metal_bonds, "n_distant_ca_restraints": n_rest,
    }
    return system, modeller.topology, pos_nm * unit.nanometer, meta


def run_alchemical_fep_leg(
    label: str,
    protein_pdb: Path,
    mutate_rseq: int,
    wt_resname: str,
    mut_resname: str,
    shared_atoms: set[str],
    wt_tmpl: dict[str, Any],
    mut_tmpl: dict[str, Any],
    lig_mol: Chem.Mol | None = None,
) -> dict[str, Any]:
    """Run full 12-window protein-side alchemical FEP leg on CUDA GPU and return exact MBAR dG +/- SEM."""
    t0 = time.time()
    system, top, positions, meta = build_dual_topology_alchemical_system(
        protein_pdb, mutate_rseq, wt_resname, mut_resname, shared_atoms, wt_tmpl, mut_tmpl, lig_mol=lig_mol
    )
    log(f"  [{label}] Built system: {meta['n_particles']} atoms (A={meta['n_a_only']}, B={meta['n_b_only']}, metal_bonds={meta['n_metal_bonds']})")

    integrator = openmm.LangevinMiddleIntegrator(300.0 * unit.kelvin, 1.0 / unit.picosecond, DT_FS * unit.femtosecond)
    try:
        platform = openmm.Platform.getPlatformByName("CUDA")
        props = {"Precision": "mixed"}
    except Exception:
        platform = openmm.Platform.getPlatformByName("OpenCL")
        props = {}
    context = openmm.Context(system, integrator, platform, props)
    context.setPositions(positions)

    # Minimize at lambda=0
    openmm.LocalEnergyMinimizer.minimize(context, 10.0 * unit.kilojoule_per_mole / unit.nanometer, 500)
    context.setVelocitiesToTemperature(300.0 * unit.kelvin, 2026)

    n_win = len(LAMBDA_SCHEDULE)
    eq_steps = max(200, int(round(EQ_PS * 1000.0 / DT_FS)))
    sample_steps = max(100, int(round(SAMPLE_EVERY_PS * 1000.0 / DT_FS)))
    n_samples = max(10, int(round(PROD_PS / SAMPLE_EVERY_PS)))

    u_kln = np.zeros((n_win, n_win, n_samples), dtype=np.float64)

    def set_lam(k: int) -> None:
        leA, lst, leB, lcq = LAMBDA_SCHEDULE[k]
        context.setParameter("lam_elec_A", leA)
        context.setParameter("lam_steric", lst)
        context.setParameter("lam_elec_B", leB)
        context.setParameter("lam_core_q", lcq)

    for k in range(n_win):
        set_lam(k)
        # Brief local minimization at each new window to prevent any steric kick
        openmm.LocalEnergyMinimizer.minimize(context, 10.0 * unit.kilojoule_per_mole / unit.nanometer, 50)
        integrator.step(eq_steps)
        for s in range(n_samples):
            integrator.step(sample_steps)
            for l_eval in range(n_win):
                set_lam(l_eval)
                pe = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                u_kln[k, l_eval, s] = pe / KB_T_KJ
            set_lam(k)

    # Shift per-sample reference energy (mathematically invariant for MBAR/BAR; removes -600,000 kJ/mol solvent baseline cancellation!)
    for k in range(n_win):
        u_kln[k, :, :] -= u_kln[k, k:k + 1, :]

    # Exact pairwise adjacent-window BAR (strictly convex 1D root-finding -> always converges!)
    from pymbar.other_estimators import bar as pymbar_bar
    bar_dfs = []
    bar_ddfs = []
    for k in range(n_win - 1):
        w_F = u_kln[k, k + 1, :] - u_kln[k, k, :]
        w_R = u_kln[k + 1, k, :] - u_kln[k + 1, k + 1, :]
        bres = pymbar_bar(w_F, w_R)
        bdf = float(bres["Delta_f"] if isinstance(bres, dict) else bres[0])
        bddf = float(bres["dDelta_f"] if isinstance(bres, dict) else bres[1])
        bar_dfs.append(bdf)
        bar_ddfs.append(bddf)
    f_bar_init = np.concatenate([[0.0], np.cumsum(bar_dfs)])
    dg_bar_kcal = float(f_bar_init[-1] * RT_300)
    sem_bar_kcal = float(math.sqrt(sum(x * x for x in bar_ddfs)) * RT_300)

    # Exact pymbar.MBAR initialized from BAR profile (fallback cleanly to exact pairwise BAR if distant-window steric spike prevents MBAR norm!)
    u_kn = u_kln.transpose(1, 0, 2).reshape(n_win, n_win * n_samples)
    N_k = np.full(n_win, n_samples, dtype=np.int64)
    estimator_used = "MBAR"
    try:
        mbar = pymbar.MBAR(u_kn, N_k, initial_f_k=f_bar_init)
        res_mbar = mbar.compute_free_energy_differences()
        df_mat = res_mbar["Delta_f"]
        ddf_mat = res_mbar["dDelta_f"]
        dg_kcal = float(df_mat[0, n_win - 1] * RT_300)
        sem_kcal = float(ddf_mat[0, n_win - 1] * RT_300)
        overlap_dict = mbar.compute_overlap()
        ov_mat = overlap_dict["matrix"]
        min_adj_ov = float(min(ov_mat[i, i + 1] for i in range(n_win - 1)))
    except Exception as exc:
        log(f"  [{label}] MBAR convergence warn ({str(exc)[:140]}); using exact pairwise BAR fallback!")
        estimator_used = "BAR_fallback"
        dg_kcal = dg_bar_kcal
        sem_kcal = sem_bar_kcal
        min_adj_ov = 0.0

    elapsed = round(time.time() - t0, 1)
    log(f"  [{label}] {estimator_used} dG(4B->4D) = {dg_kcal:+.3f} +/- {sem_kcal:.3f} kcal/mol | min_adj_overlap={min_adj_ov:.3f} | {elapsed}s")

    del context, integrator, system
    return {
        "label": label,
        "estimator": estimator_used,
        "dg_kcal": round(dg_kcal, 4),
        "sem_kcal": round(sem_kcal, 4),
        "dg_bar_kcal": round(dg_bar_kcal, 4),
        "sem_bar_kcal": round(sem_bar_kcal, 4),
        "min_adj_overlap": round(min_adj_ov, 4),
        "n_windows": n_win,
        "eq_ps_per_win": EQ_PS,
        "prod_ps_per_win": PROD_PS,
        "elapsed_s": elapsed,
        "system_meta": meta,
    }


# ------------------------------------------------------------------------------
# STAGE 3: GFN2-xTB / ALPB(water) Ligand Strain & 6 A Zn2+/Mg2+-uOH- Cluster Pol
# ------------------------------------------------------------------------------
def write_xyz(atoms: list[tuple[str, float, float, float]], path: Path) -> None:
    lines = [str(len(atoms)), "sh1_xtb"]
    for el, x, y, z in atoms:
        lines.append(f"{el:2s} {x:12.6f} {y:12.6f} {z:12.6f}")
    path.write_text("\n".join(lines) + "\n")


def run_xtb_energy(xyz_path: Path, charge: int, opt: bool = False, uhf: int = 0) -> float | None:
    """Run GFN2-xTB/ALPB(water) single-point or optimization; returns total energy in kcal/mol."""
    if not XTB_BIN.exists():
        return None
    wdir = xyz_path.parent / (xyz_path.stem + ("_opt" if opt else "_sp"))
    wdir.mkdir(parents=True, exist_ok=True)
    local_xyz = wdir / "input.xyz"
    shutil.copy(xyz_path, local_xyz)
    cmd = [str(XTB_BIN), "input.xyz", "--gfn", "2", "--alpb", "water", "--chrg", str(charge)]
    if uhf > 0:
        cmd += ["--uhf", str(uhf)]
    if opt:
        cmd += ["--opt", "normal"]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(min(4, os.cpu_count() or 2))
    env["OMP_STACKSIZE"] = "2G"
    try:
        res = subprocess.run(cmd, cwd=str(wdir), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
        m = re.findall(r"TOTAL ENERGY\s+([-\d\.]+)\s+Eh", res.stdout or "")
        if m:
            eh = float(m[-1])
            return eh * 627.509474  # Hartree -> kcal/mol
    except Exception as exc:
        log(f"  [xTB warn] {xyz_path.name}: {exc}")
    return None


def compute_xtb_strain_and_metal_pol(
    cid: str, state_tag: str, lig_mol: Chem.Mol, receptor_pdb: Path, metals: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Compute (1) GFN2-xTB/ALPB(water) bound conformational strain and
    (2) 6 A Zn2+/Mg2+-uOH- coordinating-cluster interaction/polarization energy."""
    xdir = WORK / "xtb_work" / f"{cid}_{state_tag}"
    xdir.mkdir(parents=True, exist_ok=True)

    # Ligand atoms & integer formal charge
    conf = lig_mol.GetConformer()
    lig_atoms = []
    for i in range(lig_mol.GetNumAtoms()):
        a = lig_mol.GetAtomWithIdx(i)
        p = conf.GetAtomPosition(i)
        lig_atoms.append((a.GetSymbol(), float(p.x), float(p.y), float(p.z)))
    lig_q = int(Chem.GetFormalCharge(lig_mol))

    lig_xyz = xdir / "lig.xyz"
    write_xyz(lig_atoms, lig_xyz)
    e_sp = run_xtb_energy(lig_xyz, charge=lig_q, opt=False)
    e_opt = run_xtb_energy(lig_xyz, charge=lig_q, opt=True)
    strain_kcal = round(max(0.0, e_sp - e_opt), 3) if (e_sp is not None and e_opt is not None) else None

    # Build 6 A Zn2+/Mg2+-uOH- active-site cluster:
    # Include ZN (+2), MG (+2), bridging uOH- (-1), and coordinating sidechain rings/carboxylates of
    # HIS410 (neutral imidazole), HIS446 (neutral imidazole), ASP447 (-1 acetate), ASP564 (-1 acetate)
    # Total cluster formal charge = +2 + 2 - 1 - 1 - 1 = +1 (closed-shell singlet!)
    cluster_atoms: list[tuple[str, float, float, float]] = []
    zn_xyz = metals.get("ZN")
    mg_xyz = metals.get("MG")
    if zn_xyz is not None:
        cluster_atoms.append(("Zn", float(zn_xyz[0]), float(zn_xyz[1]), float(zn_xyz[2])))
    if mg_xyz is not None:
        cluster_atoms.append(("Mg", float(mg_xyz[0]), float(mg_xyz[1]), float(mg_xyz[2])))
    # Bridging uOH- at midpoint of ZN & MG
    if "BRIDGE_O" in metals:
        bo = metals["BRIDGE_O"]
    elif zn_xyz is not None and mg_xyz is not None:
        bo = 0.5 * (zn_xyz + mg_xyz) + np.array([0.0, 0.0, 0.4])
    else:
        bo = None
    if bo is not None:
        cluster_atoms.append(("O", float(bo[0]), float(bo[1]), float(bo[2])))
        # Point bridging H away from ZN-MG midpoint vector
        v_perp = np.cross(zn_xyz - mg_xyz, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(v_perp) < 1e-3:
            v_perp = np.array([0.0, 1.0, 0.0])
        v_perp = v_perp / np.linalg.norm(v_perp)
        bh = bo + 0.96 * v_perp
        cluster_atoms.append(("H", float(bh[0]), float(bh[1]), float(bh[2])))

    # Extract heavy sidechain + H atoms of coordinating HIS410/446 & ASP447/564 (CB onward, capping CB with H-link along CA->CB!)
    coord_rseqs = {410, 446, 447, 564}
    res_atoms: dict[int, dict[str, tuple[str, np.ndarray]]] = {}
    for l in receptor_pdb.read_text(errors="ignore").splitlines():
        if l.startswith("ATOM"):
            rseq = int(l[22:26])
            if rseq in coord_rseqs:
                an = l[12:16].strip()
                el = l[76:78].strip() or an[0]
                xyz = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
                res_atoms.setdefault(rseq, {})[an] = (el, xyz)

    for rseq in sorted(res_atoms):
        ad = res_atoms[rseq]
        # Keep sidechain atoms (everything except backbone N, H, CA, HA, C, O) + add H-link replacing CA at 1.09 A from CB
        for an, (el, xyz) in ad.items():
            if an in ("N", "H", "H1", "H2", "H3", "CA", "HA", "C", "O"):
                continue
            cluster_atoms.append((el, float(xyz[0]), float(xyz[1]), float(xyz[2])))
        if "CB" in ad and "CA" in ad:
            cb, ca = ad["CB"][1], ad["CA"][1]
            v = ca - cb
            v = v / max(1e-6, float(np.linalg.norm(v)))
            hlink = cb + 1.09 * v
            cluster_atoms.append(("H", float(hlink[0]), float(hlink[1]), float(hlink[2])))

    cluster_q = +1  # Zn(+2) + Mg(+2) + uOH(-1) + Asp447(-1) + Asp564(-1) + 2*His(0) = +1
    e_metal_pol = None
    if e_sp is not None and len(cluster_atoms) >= 10:
        cl_xyz = xdir / "cluster.xyz"
        cx_xyz = xdir / "complex.xyz"
        write_xyz(cluster_atoms, cl_xyz)
        write_xyz(cluster_atoms + lig_atoms, cx_xyz)
        e_cl = run_xtb_energy(cl_xyz, charge=cluster_q, opt=False)
        e_cx = run_xtb_energy(cx_xyz, charge=cluster_q + lig_q, opt=False)
        if e_cl is not None and e_cx is not None:
            e_metal_pol = round(e_cx - e_cl - e_sp, 3)

    return {
        "xtb_strain_kcal": strain_kcal,
        "xtb_metal_cluster_int_kcal": e_metal_pol,
        "lig_formal_charge": lig_q,
        "cluster_n_atoms": len(cluster_atoms),
    }


# ------------------------------------------------------------------------------
# STAGE 4: Coupled 3-State Boltzmann Partition Function & Kill-Criterion Audit
# ------------------------------------------------------------------------------
def coupled_boltzmann_ddg(
    ddg_cr3_4b_to_4d: float,
    ddg_ucr2_4b_to_4d: float,
    g_close_cr3: float,
    g_close_ucr2: float,
) -> dict[str, float]:
    """Exact 3-state (Open + cis-CR3 + trans-UCR2) coupled Boltzmann partition function.
    g_close_cr3, g_close_ucr2: relative lid-closing free energies in PDE4B (negative = favorable closure).
    Returns ddG_bind(4B->4D) and ddG_(4B-4D) = -ddG_bind(4B->4D) [positive favors PDE4D; negative favors PDE4B].
    """
    beta = 1.0 / RT_300
    # Use log-sum-exp for full numerical stability
    # Z_4B = 1 + exp(-b*g_cr3) + exp(-b*g_ucr2)
    # Z_4D = 1 + exp(-b*(g_cr3 + ddg_cr3)) + exp(-b*(g_ucr2 + ddg_ucr2))
    a_4b = np.array([0.0, -beta * g_close_cr3, -beta * g_close_ucr2])
    a_4d = np.array([0.0, -beta * (g_close_cr3 + ddg_cr3_4b_to_4d), -beta * (g_close_ucr2 + ddg_ucr2_4b_to_4d)])
    m4b = float(np.max(a_4b))
    m4d = float(np.max(a_4d))
    ln_z4b = m4b + math.log(float(np.sum(np.exp(a_4b - m4b))))
    ln_z4d = m4d + math.log(float(np.sum(np.exp(a_4d - m4d))))
    # ddG_bind(4B -> 4D) = dG_4D - dG_4B = -RT * (ln_z4d - ln_z4b)
    ddg_4b_to_4d = -RT_300 * (ln_z4d - ln_z4b)
    ddg_4b_minus_4d = -ddg_4b_to_4d  # positive = favors 4D; negative = favors 4B!

    p_4b = np.exp(a_4b - ln_z4b)
    p_4d = np.exp(a_4d - ln_z4d)
    return {
        "ddg_bind_4b_to_4d_kcal": round(ddg_4b_to_4d, 4),
        "ddg_4b_minus_4d_kcal": round(ddg_4b_minus_4d, 4),
        "selectivity_score_4b_pref": round(-ddg_4b_minus_4d, 4),
        "p_open_4b": round(float(p_4b[0]), 4),
        "p_cr3_4b": round(float(p_4b[1]), 4),
        "p_ucr2_4b": round(float(p_4b[2]), 4),
        "p_open_4d": round(float(p_4d[0]), 4),
        "p_cr3_4d": round(float(p_4d[1]), 4),
        "p_ucr2_4d": round(float(p_4d[2]), 4),
    }


def render_diagnostic_chart(results: list[dict[str, Any]], summary: dict[str, Any], out_png: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=180)
    cls_color = {
        "PDE4B_SELECTIVE": "#1b7837",
        "PDE4B_PREFERRING_CLINICAL_ANCHOR": "#4dac26",
        "PAN_PDE4": "#636363",
        "PDE4D_SELECTIVE_REVERSE_CONTROL": "#b2182b",
    }

    # Panel A: Dual-Lid FEP Selectivity Score (-ddG_4B-4D) vs Experimental log10(IC50_4D / IC50_4B)
    for r in results:
        c = cls_color.get(r["class"], "#333333")
        ax1.scatter(r["exp_log10_sr"], r["coupled_boltzmann"]["selectivity_score_4b_pref"], s=85, color=c, edgecolor="black", linewidth=0.7, zorder=4)
        short_nm = r["name"].split()[0][:13]
        ax1.annotate(short_nm, (r["exp_log10_sr"], r["coupled_boltzmann"]["selectivity_score_4b_pref"]),
                     textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    ax1.axhline(0.0, color="#888888", linestyle="--", linewidth=0.8)
    ax1.axvline(0.0, color="#888888", linestyle="--", linewidth=0.8)
    ax1.set_xlabel("Experimental log10(IC50_4D / IC50_4B)  [>0 favors PDE4B; <0 favors PDE4D]", fontsize=9.5)
    ax1.set_ylabel("SH-1 Dual-Lid FEP Score: -ddG_(4B-4D) (kcal/mol)", fontsize=9.5)
    verdict = summary["kill_criterion_adjudication"]["verdict"]
    ax1.set_title(
        f"SH-1 Dual-Lid FEP PoC (N=12) — {verdict}\n"
        f"Dual-Lid rho={summary['metrics']['dual_lid_spearman_rho']:+.3f} vs Best Static CR3 rho=+0.210",
        fontsize=10.5, fontweight="bold"
    )
    ax1.grid(alpha=0.25)

    # Panel B: Per-Compound cis-CR3 vs trans-UCR2 Alchemical ddG_(4B-4D) Decomposition
    ordered = sorted(results, key=lambda x: -x["exp_log10_sr"])
    labels = [r["name"].split()[0][:12] for r in ordered]
    y_pos = np.arange(len(ordered))
    cr3_vals = [-r["ddg_cr3_4b_to_4d_kcal"] for r in ordered]
    ucr2_vals = [-r["ddg_ucr2_4b_to_4d_kcal"] for r in ordered]
    dual_vals = [r["coupled_boltzmann"]["ddg_4b_minus_4d_kcal"] for r in ordered]
    h = 0.26
    ax2.barh(y_pos - h, cr3_vals, height=h, color="#2b83ba", label="cis-CR3 (L674Q) ddG_(4B-4D)")
    ax2.barh(y_pos, ucr2_vals, height=h, color="#fdae61", label="trans-UCR2 (Y274F) ddG_(4B-4D)")
    ax2.barh(y_pos + h, dual_vals, height=h, color="#d7191c", alpha=0.85, label="Coupled Dual-Lid ddG_(4B-4D)")
    ax2.axvline(0.0, color="black", linewidth=0.8)
    ax2.axvline(1.2, color="#b2182b", linestyle=":", linewidth=1.1, label="Zatolmilast Kill Gate (+1.2 kcal/mol)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("ddG_(4B - 4D) (kcal/mol)  [<0 favors PDE4B; >0 favors PDE4D]", fontsize=9.5)
    ax2.set_title("Single-Residue Alchemical Decomposition\n(L674Q cis-CR3 vs Y274F trans-UCR2)", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=7.5, loc="lower right")
    ax2.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Swarm Hunt SH-1: Protein-Side Dual-Lid Alchemical FEP — Isoform-Selectivity Physics Benchmark Only (Zero Clinical Claims)",
        fontsize=10.5, y=0.99
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    panel_path = WORK / "sh1_dual_lid_poc_panel_v1.json"
    panel_env = json.loads(panel_path.read_text())
    panel = panel_env["manifest"]["panel"]

    ckpt_path = OUT / "sh1_checkpoint.json"
    ckpt: dict[str, Any] = json.loads(ckpt_path.read_text()) if ckpt_path.exists() else {"apo": {}, "compounds": {}}

    def save_ckpt() -> None:
        ckpt_path.write_text(json.dumps(ckpt, indent=2))

    # --- STAGE 1: Prepare crystal receptors & dock all 12 compounds ---
    log("=== STAGE 1: Dual-Lid Crystal Prep & 3-State GNINA Docking (12 Compounds) ===")
    rec_4myq_cr3 = WORK / "rec_4myq_cr3_dock.pdb"
    rec_4myq_open = WORK / "rec_4myq_open_dock.pdb"
    rec_3g45_ucr2 = WORK / "rec_3g45_ucr2_dock.pdb"
    rec_3g4g_ucr2 = WORK / "rec_3g4g_ucr2_dock.pdb"

    c_4myq, m_4myq = extract_receptor_and_ligand(WORK / "4MYQ.pdb", "A", "19T", out_rec=rec_4myq_cr3, out_lig=WORK / "lig_19T.pdb")
    _, _ = extract_receptor_and_ligand(WORK / "4MYQ.pdb", "A", "19T", max_rseq=658, out_rec=rec_4myq_open)
    c_3g45, m_3g45 = extract_receptor_and_ligand(WORK / "3G45.pdb", "A", "988", out_rec=rec_3g45_ucr2, out_lig=WORK / "lig_988.pdb")
    c_3g4g, m_3g4g = extract_receptor_and_ligand(WORK / "3G4G.pdb", "A", "D71", out_rec=rec_3g4g_ucr2, out_lig=WORK / "lig_D71.pdb")
    R_4d_to_4b, t_4d_to_4b = compute_3g4g_to_3g45_alignment(WORK / "3G4G.pdb", WORK / "3G45.pdb")

    # OpenMM clean protonated protein PDBs (explicit HID410/HID446 for tetrahedral Zn2+!)
    omm_4myq = WORK / "omm_4myq_cr3.pdb"
    omm_3g45 = WORK / "omm_3g45_ucr2.pdb"
    if not omm_4myq.exists():
        prepare_clean_protein_for_openmm(WORK / "4MYQ.pdb", "A", omm_4myq, his_hid_rseqs={410, 446})
    if not omm_3g45.exists():
        prepare_clean_protein_for_openmm(WORK / "3G45.pdb", "A", omm_3g45, his_hid_rseqs={410, 446})

    # Extract exact Amber14 residue sidechain templates for LEU->GLN and TYR->PHE
    log("Extracting Amber14 sidechain parameter templates (LEU, GLN, TYR, PHE)...")
    tmpl_LEU = extract_amber_sidechain_template("LEU")
    tmpl_GLN = extract_amber_sidechain_template("GLN")
    tmpl_TYR = extract_amber_sidechain_template("TYR")
    tmpl_PHE = extract_amber_sidechain_template("PHE")

    SHARED_L2Q = {"N", "H", "CA", "HA", "C", "O", "CB", "HB2", "HB3"}
    SHARED_Y2F = {"N", "H", "CA", "HA", "C", "O", "CB", "HB2", "HB3", "CG", "CD1", "HD1", "CD2", "HD2", "CE1", "HE1", "CE2", "HE2", "CZ"}

    # Worker modes for clean multi-GPU parallel execution across 1..N CUDA GPUs!
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker-apo":
        which = sys.argv[2]
        if which == "cr3":
            res_apo = run_alchemical_fep_leg(
                "APO_CR3_L674Q", omm_4myq, 674, "LEU", "GLN", SHARED_L2Q, tmpl_LEU, tmpl_GLN, lig_mol=None
            )
            (OUT / "partial_apo_cr3.json").write_text(json.dumps(res_apo, indent=2))
        elif which == "ucr2":
            res_apo = run_alchemical_fep_leg(
                "APO_UCR2_Y274F", omm_3g45, 274, "TYR", "PHE", SHARED_Y2F, tmpl_TYR, tmpl_PHE, lig_mol=None
            )
            (OUT / "partial_apo_ucr2.json").write_text(json.dumps(res_apo, indent=2))
        return

    def run_single_compound(cpd: dict[str, Any], dg_apo_cr3: float, sem_apo_cr3: float, dg_apo_ucr2: float, sem_apo_ucr2: float) -> dict[str, Any]:
        cid = cpd["chembl_id"]
        cname = cpd["name"]
        dock_dir = WORK / "dock_poses"
        dock_dir.mkdir(parents=True, exist_ok=True)
        log(f"=== Processing {cid} ({cname}, class={cpd['class']}, exp_log10SR={cpd['log10_sr']:+.2f}, GPU={os.environ.get('CUDA_VISIBLE_DEVICES', '0')}) ===")
        lig_in = dock_dir / f"{cid}_3d.sdf"
        prepare_3d_ligand_sdf(cpd["smiles"], cid, lig_in)

        mol_cr3, meta_cr3 = dock_gnina(rec_4myq_cr3, lig_in, c_4myq, dock_dir / f"{cid}_cr3.sdf")
        mol_open, meta_open = dock_gnina(rec_4myq_open, lig_in, c_4myq, dock_dir / f"{cid}_open.sdf")
        mol_u4b, meta_u4b = dock_gnina(rec_3g45_ucr2, lig_in, c_3g45, dock_dir / f"{cid}_ucr2_4b.sdf")
        mol_u4d, meta_u4d = dock_gnina(rec_3g4g_ucr2, lig_in, c_3g4g, dock_dir / f"{cid}_ucr2_4d.sdf")

        # Select superior UCR2-engaged pose (if 3G4G PDE4D-UCR2 yields higher CNNaffinity, superpose cleanly into 3G45 frame!)
        if meta_u4d.get("CNNaffinity", -99) > meta_u4b.get("CNNaffinity", -99) + 0.10:
            mol_ucr2 = transform_sdf_mol(mol_u4d, R_4d_to_4b, t_4d_to_4b)
            ucr2_pose_src = "3G4G_superposed_to_3G45"
            meta_ucr2 = meta_u4d
        else:
            mol_ucr2 = mol_u4b
            ucr2_pose_src = "3G45_direct"
            meta_ucr2 = meta_u4b

        log(
            f"  [{cid}] Docking CNNaff: CR3={meta_cr3.get('CNNaffinity', 0):.2f} | "
            f"UCR2={meta_ucr2.get('CNNaffinity', 0):.2f} ({ucr2_pose_src}) | "
            f"Open={meta_open.get('CNNaffinity', 0):.2f}"
        )

        # Stage 3: GFN2-xTB / ALPB(water) strain & 6 A Zn2+/Mg2+-uOH- cluster polarization
        xtb_cr3 = compute_xtb_strain_and_metal_pol(cid, "cr3", mol_cr3, omm_4myq, m_4myq)
        xtb_ucr2 = compute_xtb_strain_and_metal_pol(cid, "ucr2", mol_ucr2, omm_3g45, m_3g45)
        log(
            f"  [{cid}] GFN2-xTB/ALPB: CR3 strain={xtb_cr3['xtb_strain_kcal']} metal_pol={xtb_cr3['xtb_metal_cluster_int_kcal']} | "
            f"UCR2 strain={xtb_ucr2['xtb_strain_kcal']} metal_pol={xtb_ucr2['xtb_metal_cluster_int_kcal']}"
        )

        # Stage 2B: Bound Single-Residue Alchemical FEP legs (cis-CR3 L674Q & trans-UCR2 Y274F)
        fep_cr3 = run_alchemical_fep_leg(
            f"{cid}_CR3_L674Q", omm_4myq, 674, "LEU", "GLN", SHARED_L2Q, tmpl_LEU, tmpl_GLN, lig_mol=mol_cr3
        )
        fep_ucr2 = run_alchemical_fep_leg(
            f"{cid}_UCR2_Y274F", omm_3g45, 274, "TYR", "PHE", SHARED_Y2F, tmpl_TYR, tmpl_PHE, lig_mol=mol_ucr2
        )

        ddg_cr3_4b_to_4d = fep_cr3["dg_kcal"] - dg_apo_cr3
        sem_cr3 = math.sqrt(fep_cr3["sem_kcal"]**2 + sem_apo_cr3**2)
        ddg_ucr2_4b_to_4d = fep_ucr2["dg_kcal"] - dg_apo_ucr2
        sem_ucr2 = math.sqrt(fep_ucr2["sem_kcal"]**2 + sem_apo_ucr2**2)

        d_cnn_cr3 = meta_cr3.get("CNNaffinity", 0.0) - meta_open.get("CNNaffinity", 0.0)
        d_cnn_ucr2 = meta_ucr2.get("CNNaffinity", 0.0) - meta_open.get("CNNaffinity", 0.0)
        s_cr3 = xtb_cr3["xtb_strain_kcal"] if xtb_cr3["xtb_strain_kcal"] is not None else 0.0
        s_ucr2 = xtb_ucr2["xtb_strain_kcal"] if xtb_ucr2["xtb_strain_kcal"] is not None else 0.0
        s_min = min(s_cr3, s_ucr2)
        g_close_cr3 = 1.5 - 1.364 * d_cnn_cr3 + 0.25 * (s_cr3 - s_min)
        g_close_ucr2 = 1.5 - 1.364 * d_cnn_ucr2 + 0.25 * (s_ucr2 - s_min)

        boltz = coupled_boltzmann_ddg(ddg_cr3_4b_to_4d, ddg_ucr2_4b_to_4d, g_close_cr3, g_close_ucr2)
        log(
            f"  => {cid} ({cname}): ddG_CR3(4B-4D)={-ddg_cr3_4b_to_4d:+.2f}+/-{sem_cr3:.2f}, "
            f"ddG_UCR2(4B-4D)={-ddg_ucr2_4b_to_4d:+.2f}+/-{sem_ucr2:.2f}, "
            f"COUPLED ddG(4B-4D)={boltz['ddg_4b_minus_4d_kcal']:+.2f} kcal/mol "
            f"(exp={cpd['exp_ddg_4b_minus_4d_kcal']:+.2f} kcal/mol)"
        )
        return {
            "chembl_id": cid, "name": cname, "class": cpd["class"],
            "exp_log10_sr": cpd["log10_sr"],
            "exp_ddg_4b_minus_4d_kcal": cpd["exp_ddg_4b_minus_4d_kcal"],
            "docking": {
                "cr3": meta_cr3, "open": meta_open, "ucr2_4b": meta_u4b, "ucr2_4d": meta_u4d,
                "ucr2_selected_src": ucr2_pose_src,
            },
            "xtb_qm": {"cr3": xtb_cr3, "ucr2": xtb_ucr2},
            "fep_cr3_L674Q": fep_cr3,
            "fep_ucr2_Y274F": fep_ucr2,
            "ddg_cr3_4b_to_4d_kcal": round(ddg_cr3_4b_to_4d, 4),
            "sem_cr3_kcal": round(sem_cr3, 4),
            "ddg_ucr2_4b_to_4d_kcal": round(ddg_ucr2_4b_to_4d, 4),
            "sem_ucr2_kcal": round(sem_ucr2, 4),
            "g_close_cr3_kcal": round(g_close_cr3, 4),
            "g_close_ucr2_kcal": round(g_close_ucr2, 4),
            "coupled_boltzmann": boltz,
            "complete": True,
        }

    if len(sys.argv) >= 3 and sys.argv[1] == "--worker-compound":
        target_cid = sys.argv[2]
        cpd = next(c for c in panel if c["chembl_id"] == target_cid)
        dg_apo_cr3 = ckpt["apo"]["cr3_apo_L674Q"]["dg_kcal"]
        sem_apo_cr3 = ckpt["apo"]["cr3_apo_L674Q"]["sem_kcal"]
        dg_apo_ucr2 = ckpt["apo"]["ucr2_apo_Y274F"]["dg_kcal"]
        sem_apo_ucr2 = ckpt["apo"]["ucr2_apo_Y274F"]["sem_kcal"]
        res_c = run_single_compound(cpd, dg_apo_cr3, sem_apo_cr3, dg_apo_ucr2, sem_apo_ucr2)
        (OUT / f"partial_cpd_{target_cid}.json").write_text(json.dumps(res_c, indent=2))
        return

    # Detect available CUDA GPUs for multi-GPU parallelism
    try:
        g_out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=15).stdout or ""
        n_gpus = max(1, len([ln for ln in g_out.splitlines() if ln.strip().startswith("GPU ")]))
    except Exception:
        n_gpus = 1
    log(f"Detected {n_gpus} CUDA GPU(s) for SH-1 execution")

    # --- STAGE 2A: APO Single-Residue FEP Legs (run ONCE per lid; parallel on >=2 GPUs!) ---
    log("=== STAGE 2A: Protein-Side Alchemical FEP — APO Reference Legs ===")
    need_apo = [w for w, k in (("cr3", "cr3_apo_L674Q"), ("ucr2", "ucr2_apo_Y274F")) if k not in ckpt["apo"]]
    if len(need_apo) == 2 and n_gpus >= 2:
        procs = []
        for g_idx, which in enumerate(need_apo):
            env_w = os.environ.copy()
            env_w["CUDA_VISIBLE_DEVICES"] = str(g_idx)
            p = subprocess.Popen([sys.executable, "-u", __file__, "--worker-apo", which], env=env_w)
            procs.append((which, p))
        for which, p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"APO worker {which} failed with rc={rc}")
        ckpt["apo"]["cr3_apo_L674Q"] = json.loads((OUT / "partial_apo_cr3.json").read_text())
        ckpt["apo"]["ucr2_apo_Y274F"] = json.loads((OUT / "partial_apo_ucr2.json").read_text())
        save_ckpt()
    else:
        if "cr3_apo_L674Q" not in ckpt["apo"]:
            ckpt["apo"]["cr3_apo_L674Q"] = run_alchemical_fep_leg(
                "APO_CR3_L674Q", omm_4myq, 674, "LEU", "GLN", SHARED_L2Q, tmpl_LEU, tmpl_GLN, lig_mol=None
            )
            save_ckpt()
        if "ucr2_apo_Y274F" not in ckpt["apo"]:
            ckpt["apo"]["ucr2_apo_Y274F"] = run_alchemical_fep_leg(
                "APO_UCR2_Y274F", omm_3g45, 274, "TYR", "PHE", SHARED_Y2F, tmpl_TYR, tmpl_PHE, lig_mol=None
            )
            save_ckpt()

    dg_apo_cr3 = ckpt["apo"]["cr3_apo_L674Q"]["dg_kcal"]
    sem_apo_cr3 = ckpt["apo"]["cr3_apo_L674Q"]["sem_kcal"]
    dg_apo_ucr2 = ckpt["apo"]["ucr2_apo_Y274F"]["dg_kcal"]
    sem_apo_ucr2 = ckpt["apo"]["ucr2_apo_Y274F"]["sem_kcal"]
    log(f"APO baselines ready: CR3 L674Q = {dg_apo_cr3:+.3f} +/- {sem_apo_cr3:.3f} | UCR2 Y274F = {dg_apo_ucr2:+.3f} +/- {sem_apo_ucr2:.3f}")

    # --- STAGE 2B & 3: Per-Compound Docking + Bound Dual-Lid FEP + GFN2-xTB Strain & Metal Pol ---
    pending = [c for c in panel if not (c["chembl_id"] in ckpt["compounds"] and ckpt["compounds"][c["chembl_id"]].get("complete"))]
    log(f"Compounds pending: {len(pending)}/12 (parallel workers = {min(n_gpus, max(1, len(pending)))})")

    if n_gpus >= 2 and len(pending) > 1:
        free_gpus = list(range(n_gpus))
        running: dict[int, tuple[str, subprocess.Popen]] = {}
        queue = list(pending)
        while queue or running:
            while queue and free_gpus:
                g_idx = free_gpus.pop(0)
                cpd = queue.pop(0)
                cid = cpd["chembl_id"]
                env_w = os.environ.copy()
                env_w["CUDA_VISIBLE_DEVICES"] = str(g_idx)
                p = subprocess.Popen([sys.executable, "-u", __file__, "--worker-compound", cid], env=env_w)
                running[g_idx] = (cid, p)
                log(f"  [DISPATCH] {cid} ({cpd['name']}) -> GPU {g_idx}")
            time.sleep(2.0)
            for g_idx in list(running.keys()):
                cid, p = running[g_idx]
                rc = p.poll()
                if rc is not None:
                    del running[g_idx]
                    free_gpus.append(g_idx)
                    if rc != 0:
                        for _, (_, op) in running.items():
                            op.terminate()
                        raise RuntimeError(f"Compound worker {cid} on GPU {g_idx} failed with rc={rc}")
                    pfile = OUT / f"partial_cpd_{cid}.json"
                    ckpt["compounds"][cid] = json.loads(pfile.read_text())
                    save_ckpt()
                    done_n = sum(1 for c in panel if c["chembl_id"] in ckpt["compounds"] and ckpt["compounds"][c["chembl_id"]].get("complete"))
                    log(f"  [CHECKPOINT] Saved {cid} ({done_n}/12 complete)")
    else:
        for cpd in pending:
            cid = cpd["chembl_id"]
            ckpt["compounds"][cid] = run_single_compound(cpd, dg_apo_cr3, sem_apo_cr3, dg_apo_ucr2, sem_apo_ucr2)
            save_ckpt()

    # --- STAGE 4: Aggregate Metrics & Pre-Registered Kill-Criterion Adjudication ---
    log("=== STAGE 4: Kill-Criterion Adjudication & Diagnostic Chart ===")
    res_list = [ckpt["compounds"][c["chembl_id"]] for c in panel]
    y_exp = [r["exp_log10_sr"] for r in res_list]
    s_dual = [r["coupled_boltzmann"]["selectivity_score_4b_pref"] for r in res_list]
    s_cr3 = [r["ddg_cr3_4b_to_4d_kcal"] for r in res_list]
    s_ucr2 = [r["ddg_ucr2_4b_to_4d_kcal"] for r in res_list]

    rho_dual, p_dual = stats.spearmanr(s_dual, y_exp)
    rho_cr3, p_cr3 = stats.spearmanr(s_cr3, y_exp)
    rho_ucr2, p_ucr2 = stats.spearmanr(s_ucr2, y_exp)

    zat = ckpt["compounds"]["CHEMBL4541964"]
    zat_ddg_4b_minus_4d = zat["coupled_boltzmann"]["ddg_4b_minus_4d_kcal"]
    best_static_rho = panel_env["manifest"]["static_cr3_only_baselines_on_12cpd_panel"]["best_static_cr3_spearman_rho"]
    min_req_rho = panel_env["manifest"]["pre_registered_kill_criterion"]["min_required_spearman_rho_on_12cpd"]
    min_zat_ddg = panel_env["manifest"]["pre_registered_kill_criterion"]["zatolmilast_min_ddg_4b_minus_4d_kcal"]

    passes_rho = bool(float(rho_dual) >= float(min_req_rho))
    passes_zat = bool(float(zat_ddg_4b_minus_4d) >= float(min_zat_ddg))
    verdict = "PASS" if (passes_rho and passes_zat) else "KILL"

    final = {
        "schema_version": "1.0",
        "results_id": "sh1_dual_lid_fep_poc_results_v1",
        "panel_id": panel_env["manifest"]["panel_id"],
        "panel_canonical_jcs_sha256": panel_env["canonical_jcs_sha256"],
        "completed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "disclaimer": panel_env["manifest"]["disclaimer"],
        "apo_reference_legs": ckpt["apo"],
        "metrics": {
            "dual_lid_spearman_rho": round(float(rho_dual), 4),
            "dual_lid_spearman_p": round(float(p_dual), 6),
            "cr3_only_fep_spearman_rho": round(float(rho_cr3), 4),
            "cr3_only_fep_spearman_p": round(float(p_cr3), 6),
            "ucr2_only_fep_spearman_rho": round(float(rho_ucr2), 4),
            "ucr2_only_fep_spearman_p": round(float(p_ucr2), 6),
            "best_static_cr3_spearman_rho": best_static_rho,
            "spearman_rho_gain_over_best_static_cr3": round(float(rho_dual) - best_static_rho, 4),
            "zatolmilast_coupled_ddg_4b_minus_4d_kcal": zat_ddg_4b_minus_4d,
            "zatolmilast_ucr2_ddg_4b_minus_4d_kcal": round(-zat["ddg_ucr2_4b_to_4d_kcal"], 4),
            "zatolmilast_cr3_ddg_4b_minus_4d_kcal": round(-zat["ddg_cr3_4b_to_4d_kcal"], 4),
        },
        "kill_criterion_adjudication": {
            "required_min_spearman_rho": min_req_rho,
            "required_zatolmilast_min_ddg_4b_minus_4d_kcal": min_zat_ddg,
            "passes_spearman_rho_gate": passes_rho,
            "passes_zatolmilast_gate": passes_zat,
            "verdict": verdict,
        },
        "per_compound_results": res_list,
    }

    out_json = OUT / "sh1_dual_lid_fep_poc_results_v1.json"
    out_png = OUT / "sh1_dual_lid_fep_poc_chart.png"
    out_json.write_text(json.dumps(final, indent=2) + "\n")
    render_diagnostic_chart(res_list, final, out_png)

    # Bundle results cleanly
    bundle = OUT / "sh1_poc_bundle.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in (out_json, out_png, ckpt_path):
            if fn.exists():
                zf.write(fn, fn.name)

    log(f"=== SH-1 COMPLETE | VERDICT={verdict} | rho_dual={rho_dual:+.4f} (need >={min_req_rho:+.4f}) | zat_ddG={zat_ddg_4b_minus_4d:+.2f} kcal/mol (need >=+{min_zat_ddg:.2f}) ===")
    (OUT / "DONE").write_text(verdict + "\n")


if __name__ == "__main__":
    main()
'''


def main() -> int:
    ensure_dirs()
    failed_marker = OUT / "FAILED"
    failed_marker.unlink(missing_ok=True)
    try:
        setup_environment()
        run_sh1_inner_worker()
        return 0
    except Exception as exc:
        import traceback
        tb = traceback.format_exc()
        log(f"[FATAL] SH-1 worker crashed: {exc}\n{tb}")
        failed_marker.write_text(f"{exc}\n{tb}\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
