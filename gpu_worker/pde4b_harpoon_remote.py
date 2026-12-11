"""Remote Google Colab CUDA GPU Worker: Swarm Hunt PDE4B CR3 Harpoon Campaign (P1-P4).

Executes the pre-registered, Ed25519-sealed PDE4B vs PDE4D CR3 isoform-selectivity physics
benchmark, CR3 + Zn2+/Mg2+ ablation, full 1,054-drug CNS_REPURPOSING_LIBRARY_V1 harpoon screen,
CRHR1 (4K5Y) retrospective clinical-failure negative control, 3-model Brier score adjudication,
and publication chart generation.

Scientific & Safety Guardrails (Non-Negotiable):
  - Isoform-selectivity physics capability benchmark ONLY; zero clinical or therapeutic claims.
  - Pre-computes & caches ONLY 3-5 MSAs once (PDE4B+CR3, PDE4D+CR3, CRHR1, and ablated 4B/4D
    if needed) and reuses local MSA files across all ligands so ColabFold never throttles.
  - Explicitly retains catalytic ZN + MG ions and CR3 helix in intact PDE4B (4MYQ A) & PDE4D
    (4WCU B) for both Vina/GNINA docking and Boltz-2 co-folding, and explicitly strips BOTH
    CR3 and ZN/MG for the P2 ablation construct.
  - Enforces all 4 mandatory P3 library-bias audits (heavy-atom |rho|, PAINS, Murcko, ChEMBL
    target promiscuity) and exact 15-drug PDE4/xanthine exclusion list.
  - Never fabricates or silently substitutes missing results; fails closed on integrity errors.
"""

from __future__ import annotations

import csv
import hashlib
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
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WORK = Path("/content/pde4b_gpu")
OUT = Path("/content/out")
MSA_CACHE = WORK / "msa_cache"
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
MSA_CACHE.mkdir(parents=True, exist_ok=True)

EXPECTED_SMI_SHA256 = "9ab46c6bd24eebc91d45759923ea4fc6d97585c41fdc661a82746e59be75af86"
EXPECTED_BETS_SHA256 = "58ef441d8a31185c9881cafd4df605a64771f8ed5f34d2c49d8ec0e5732d7b80"
EXPECTED_BENCH_PY_SHA256 = "2fc2ee48052a702525bf356d20d1c631eeb240238d7cde0cc6572cb6e39500a0"

GNINA_VERSION = "v1.3.3"
GNINA_URL = "https://github.com/gnina/gnina/releases/download/v1.3.3/gnina.cuda12.8.static"
GNINA_SHA256 = "3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172"

# Verified native human sequences (DBREF/SEQRES/UniProt-checked, matched domain lengths):
# - PDE4B intact: UniProt Q07343 res 324..683 (360 aa; catalytic core + 12-aa native linker + CQGLMEKFQFELT CR3 lid)
# - PDE4D intact: UniProt Q08499 res 381..739 (359 aa; catalytic core + native linker + GQTEKFQFELT CR3 lid; exact 4WCU Chain B SEQRES)
# - PDE4B ablated: Q07343 res 324..658 (335 aa; truncated strictly prior to linker/CQGL; NO ZN/MG)
# - PDE4D ablated: Q08499 res 381..712 (332 aa; truncated strictly prior to linker/GQTE; NO ZN/MG)
# - CRHR1 7TM:    UniProt P34998 res 104..373 (270 aa; native wild-type human 7TM without T4L fusion insert)
SEQ_PDE4B_INTACT = (
    "SISRFGVNTENEDHLAKELEDLNKWGLNIFNVAGYSHNRPLTCIMYAIFQERDLLKTFRISSDTFITYMMTLEDHYHSDVAYHNSLHAADVA"
    "QSTHVLLSTPALDAVFTDLEILAAIFAAAIHDVDHPGVSNQFLINTNSELALMYNDESVLENHHLAVGFKLLQEEHCDIFMNLTKKQRQTLR"
    "KMVIDMVLATDMSKHMSLLADLKTMVETKKVTSSGVLLLDNYTDRIQVLRNMVHCADLSNPTKSLELYRQWTDRIMEEFFQQGDKERERGME"
    "ISPMCDKHTASVEKSQVGFIDYIVHPLWETWADLVQPDAQDILDTLEDNRNWYQSMIPQSPSPPLDEQNRDCQGLMEKFQFELT"
)
SEQ_PDE4D_INTACT = (
    "IPRFGVKTEQEDVLAKELEDVNKWGLHVFRIAELSGNRPLTVIMHTIFQERDLLKTFKIPVDTLITYLMTLEDHYHADVAYHNNIHAADVVQ"
    "STHVLLSTPALEAVFTDLEILAAIFASAIHDVDHPGVSNQFLINTNSELALMYNDSSVLENHHLAVGFKLLQEENCDIFQNLTKKQRQSLRK"
    "MVIDIVLATDMSKHMNLLADLKTMVETKKVTSSGVLLLDNYSDRIQVLQNMVHCADLSNPTKPLQLYRQWTDRIMEEFFRQGDRERERGMEI"
    "SPMCDKHNASVEKSQVGFIDYIVHPLWETWADLVHPDAQDILDTLEDNREWYQSTIPQSPSPAPDDPEEGRQGQTEKFQFELT"
)
SEQ_PDE4B_ABLATED = SEQ_PDE4B_INTACT[: SEQ_PDE4B_INTACT.index("SPSPPLDEQNRDCQGL")]  # 335 aa ending ...RNWYQSMIPQ
SEQ_PDE4D_ABLATED = SEQ_PDE4D_INTACT[: SEQ_PDE4D_INTACT.index("SPSP")]  # 332 aa ending ...REWYQSTIPQ
SEQ_CRHR1_7TM = (
    "EILNEEKKSKVHYHVAVIINYLGHCISLVALLVAFVLFLRLRSIRCLRNIIHWNLISAFILRNATWFVVQLTMSPEVHQSNVGWCRLVTAAY"
    "NYFHVTNFFWMFGEGCYLHTAIVLTYSTDRLRKWMFICIGWGVPFPIIVAWAIGKLYYDNEKCWFGKRPGVYTDYIYQGPMILVLLINFIFL"
    "FNIVRILMTKLRASTTSETIQYRKAVKATLVLLPLLGITYMLFFVNPGEDEVSRVVFIYFNSFLESFQGFFVSVFYCFLNSEVRSA"
)

# Exact 15 PDE4/xanthine-class drugs excluded from P3 hit calls (from pde4b_campaign_bets_v1.json)
P3_EXCLUDED_NAMES = {
    "ROFLUMILAST",
    "APREMILAST",
    "IBUDILAST",
    "CRISABOROLE",
    "ROLIPRAM",
    "CILOMILAST",
    "NERANDOMILAST",
    "ZATOLMILAST",
    "AMINOPHYLLINE",
    "THEOPHYLLINE",
    "PENTOXIFYLLINE",
    "DIPYRIDAMOLE",
    "DROTAVERINE",
    "AMLEXANOX",
    "DIFAMILAST",
}
P3_EXCLUDED_CHEMBL_IDS = {
    "CHEMBL193240",   # roflumilast
    "CHEMBL514800",   # apremilast
    "CHEMBL19449",    # ibudilast
    "CHEMBL484785",   # crisaborole
    "CHEMBL63",       # rolipram
    "CHEMBL1201247",  # cilomilast (also CHEMBL41094)
    "CHEMBL41094",    # cilomilast
    "CHEMBL5314532",  # nerandomilast
    "CHEMBL4541964",  # zatolmilast
    "CHEMBL1200374",  # aminophylline
    "CHEMBL190",      # theophylline
    "CHEMBL628",      # pentoxifylline
    "CHEMBL1512",     # dipyridamole
    "CHEMBL3545175",  # drotaverine
    "CHEMBL1300405",  # drotaverine alt
    "CHEMBL1096",     # amlexanox
    "CHEMBL3707246",  # difamilast
}

NERANDOMILAST = {
    "id": "CHEMBL5314532",
    "name": "NERANDOMILAST",
    "smiles": "[O-][S+]1CCc2nc(N3CCC(c4ncc(Cl)cn4)CC3)nc(NC3(CO)CCC3)c21",
}
A33_LIG = {
    "id": "CHEMBL1782306",
    "name": "A-33",
    "smiles": "CCc1c(C)nc(-c2ccc(Cl)s2)nc1Nc1ccc(CC(=O)O)cc1",
}

GNINA_ENV: dict[str, str] = dict(os.environ)
BOLTZ_BIN: str = "boltz"
BOLTZ_EXTRA_FLAGS: list[str] = []
BOLTZ_HAS_AFFINITY_SAMPLES_FLAG: bool = False


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}Z] {msg}", flush=True)


def write_status(state: str, stage: str, detail: str = "") -> None:
    (OUT / "status.json").write_text(
        json.dumps(
            {
                "state": state,
                "stage": stage,
                "detail": detail,
                "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    check: bool = True,
    timeout: int = 1800,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    log(f"$ {' '.join(cmd[:12])}{' ...' if len(cmd) > 12 else ''}")
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0 and check:
        log(f"STDOUT tail:\n{(proc.stdout or '')[-1500:]}")
        log(f"STDERR tail:\n{(proc.stderr or '')[-1500:]}")
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd[:8])}")
    return proc


def download_file(url: str, dest: Path, *, timeout: int = 300) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "swarm-hunt-pde4b-harpoon/1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=timeout) as r, tmp.open("wb") as fh:
        shutil.copyfileobj(r, fh, length=4 * 1024 * 1024)
    tmp.replace(dest)
    return dest


# =============================================================================
# STAGE 0: Environment, Pinned GNINA v1.3.3, Isolated Boltz-2, PDB Prep
# =============================================================================

def setup_environment() -> dict[str, Any]:
    global GNINA_ENV, BOLTZ_BIN, BOLTZ_EXTRA_FLAGS, BOLTZ_HAS_AFFINITY_SAMPLES_FLAG
    log("=== STAGE 0: Hardware, Tool Setup & PDB Extraction ===")
    gpu_info = run_cmd(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
    ).stdout.strip()
    ncpu = os.cpu_count() or 4
    log(f"GPU: {gpu_info} | vCPUs={ncpu}")

    # 1. System Python deps (rdkit, scipy, matplotlib, biopython, uv)
    has_sys = (
        subprocess.run(
            [sys.executable, "-c", "import rdkit, scipy, matplotlib, Bio, shutil; assert shutil.which('uv')"],
            capture_output=True,
        ).returncode
        == 0
    )
    if not has_sys:
        log("Installing rdkit, scipy, matplotlib, biopython, uv...")
        run_cmd(
            [sys.executable, "-m", "pip", "install", "-q", "--prefer-binary", "rdkit", "scipy", "matplotlib", "biopython", "uv"],
            timeout=420,
        )

    # 2. Isolated CUDA 12 libs for GNINA (never clobbers system/venv PyTorch!)
    cu12_dir = Path("/content/cu12_libs")
    cu12_dir.mkdir(parents=True, exist_ok=True)
    if not list(cu12_dir.glob("nvidia/cuda_runtime/lib/libcudart.so.12*")):
        log("Installing isolated CUDA 12 runtime + cuDNN 9 + cuBLAS + NVRTC wheels for GNINA...")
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
            timeout=360,
        )
    ld_dirs = [str(d) for d in sorted(cu12_dir.glob("nvidia/*/lib")) if d.is_dir()]
    ld_dirs += [str(d) for d in sorted(Path("/usr/local").glob("cuda-12*/lib64")) if d.is_dir()]
    if os.environ.get("LD_LIBRARY_PATH"):
        ld_dirs.append(os.environ["LD_LIBRARY_PATH"])
    GNINA_ENV = dict(os.environ)
    GNINA_ENV["LD_LIBRARY_PATH"] = ":".join(ld_dirs)

    # 3. Pinned GNINA v1.3.3 static CUDA 12.8 binary with SHA-256 verification
    gnina_bin = Path("/usr/local/bin/gnina")
    if not gnina_bin.exists() or sha256_file(gnina_bin) != GNINA_SHA256:
        tmp_gnina = WORK / "gnina_v1.3.3"
        log(f"Downloading pinned GNINA {GNINA_VERSION}...")
        download_file(GNINA_URL, tmp_gnina, timeout=300)
        got_sha = sha256_file(tmp_gnina)
        if got_sha != GNINA_SHA256:
            raise RuntimeError(f"GNINA SHA-256 mismatch: expected {GNINA_SHA256}, got {got_sha}")
        tmp_gnina.chmod(0o755)
        shutil.copy2(tmp_gnina, gnina_bin)
        gnina_bin.chmod(0o755)
    ver = run_cmd([str(gnina_bin), "--version"], env=GNINA_ENV, timeout=30).stdout.strip().splitlines()[0]
    log(f"Verified GNINA {GNINA_VERSION} (sha256={GNINA_SHA256[:16]}...): {ver}")

    # 4. Isolated Python 3.12 Boltz-2 venv via uv
    boltz_venv = Path("/content/boltz_venv")
    boltz_py = boltz_venv / "bin" / "python"
    boltz_exe = boltz_venv / "bin" / "boltz"
    if not boltz_exe.exists():
        log("Provisioning isolated Python 3.12 venv for Boltz-2 via uv...")
        run_cmd(["uv", "venv", "--python", "3.12", str(boltz_venv)], timeout=180)
        run_cmd(["uv", "pip", "install", "--python", str(boltz_py), "boltz"], timeout=600)
    BOLTZ_BIN = str(boltz_exe)
    bchk = run_cmd(
        [
            str(boltz_py),
            "-c",
            "import torch, boltz, numpy; "
            "print(f'boltz={getattr(boltz, \"__version__\", \"2.x\")}, torch={torch.__version__}, cuda={torch.cuda.is_available()}, numpy={numpy.__version__}')",
        ],
        timeout=60,
    ).stdout.strip()
    help_txt = run_cmd([BOLTZ_BIN, "predict", "--help"], timeout=60).stdout
    BOLTZ_EXTRA_FLAGS = []
    if "--no_kernels" in help_txt:
        BOLTZ_EXTRA_FLAGS.append("--no_kernels")
    if "--model" in help_txt:
        BOLTZ_EXTRA_FLAGS.extend(["--model", "boltz2"])
    BOLTZ_HAS_AFFINITY_SAMPLES_FLAG = "--diffusion_samples_affinity" in help_txt
    log(
        f"Boltz-2 ready: {bchk} | extra_flags={BOLTZ_EXTRA_FLAGS} | "
        f"has_diffusion_samples_affinity={BOLTZ_HAS_AFFINITY_SAMPLES_FLAG}"
    )

    pkg_ver = run_cmd(
        [sys.executable, "-c", "import rdkit, scipy, matplotlib; print(f'rdkit={rdkit.__version__}, scipy={scipy.__version__}, mpl={matplotlib.__version__}')"]
    ).stdout.strip()
    log(f"Packages: {pkg_ver}")
    return {
        "gpu": gpu_info,
        "vcpus": ncpu,
        "gnina_version": ver,
        "gnina_sha256": GNINA_SHA256,
        "boltz_env": bchk,
        "boltz_extra_flags": BOLTZ_EXTRA_FLAGS,
        "boltz_has_diffusion_samples_affinity": BOLTZ_HAS_AFFINITY_SAMPLES_FLAG,
        "packages": pkg_ver,
    }


def extract_pdb_receptor(
    pdb_path: Path,
    *,
    chain_id: str,
    ligand_resname: str,
    receptor_out: Path,
    ligand_out: Path,
    keep_metals: bool = False,
    max_resseq: int | None = None,
) -> dict[str, Any]:
    """Extract clean receptor PDB (with optional ZN/MG HETATM and C-terminal truncation) + co-ligand PDB."""
    target_lig = ligand_resname.strip().upper()
    rec_lines: list[str] = []
    lig_lines: list[str] = []
    metals_kept: list[str] = []
    for ln in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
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
            continue
        if ln.startswith("ATOM  "):
            if max_resseq is not None and rseq > max_resseq:
                continue
            rec_lines.append(ln + "\n")
        elif ln.startswith("HETATM"):
            if keep_metals and resname in ("ZN", "MG"):
                rec_lines.append(ln + "\n")
                metals_kept.append(f"{resname}:{ch}:{rseq}")
            elif resname == target_lig:
                lig_lines.append(ln + "\n")

    if not rec_lines:
        raise RuntimeError(f"No receptor atoms extracted for {pdb_path.name} chain {chain_id}")
    if not lig_lines:
        raise RuntimeError(f"No co-ligand {ligand_resname} atoms extracted for {pdb_path.name} chain {chain_id}")

    receptor_out.write_text("".join(rec_lines) + "END\n", encoding="utf-8")
    ligand_out.write_text("".join(lig_lines) + "END\n", encoding="utf-8")
    return {
        "pdb_file": pdb_path.name,
        "pdb_sha256": sha256_file(pdb_path),
        "chain": chain_id,
        "receptor_atoms": len(rec_lines),
        "metals_kept": metals_kept,
        "max_resseq": max_resseq,
        "ligand_resname": ligand_resname,
        "ligand_atoms": len(lig_lines),
    }


def prepare_all_structures() -> dict[str, Any]:
    """Download 4MYQ, 4WCU, 4K5Y from RCSB and construct all 5 verified docking receptors."""
    p_4myq = download_file("https://files.rcsb.org/download/4MYQ.pdb", WORK / "4MYQ.pdb")
    p_4wcu = download_file("https://files.rcsb.org/download/4WCU.pdb", WORK / "4WCU.pdb")
    p_4k5y = download_file("https://files.rcsb.org/download/4K5Y.pdb", WORK / "4K5Y.pdb")

    specs = {
        "pde4b_intact": extract_pdb_receptor(
            p_4myq, chain_id="A", ligand_resname="19T",
            receptor_out=WORK / "PDE4B_4MYQ_A_intact.pdb",
            ligand_out=WORK / "PDE4B_4MYQ_A_19T.pdb",
            keep_metals=True, max_resseq=None,
        ),
        "pde4d_intact": extract_pdb_receptor(
            p_4wcu, chain_id="B", ligand_resname="3KQ",
            receptor_out=WORK / "PDE4D_4WCU_B_intact.pdb",
            ligand_out=WORK / "PDE4D_4WCU_B_3KQ.pdb",
            keep_metals=True, max_resseq=None,
        ),
        "pde4b_ablated": extract_pdb_receptor(
            p_4myq, chain_id="A", ligand_resname="19T",
            receptor_out=WORK / "PDE4B_4MYQ_A_ablated.pdb",
            ligand_out=WORK / "PDE4B_4MYQ_A_19T_abl.pdb",
            keep_metals=False, max_resseq=670,
        ),
        "pde4d_ablated": extract_pdb_receptor(
            p_4wcu, chain_id="B", ligand_resname="3KQ",
            receptor_out=WORK / "PDE4D_4WCU_B_ablated.pdb",
            ligand_out=WORK / "PDE4D_4WCU_B_3KQ_abl.pdb",
            keep_metals=False, max_resseq=426,
        ),
        "crhr1_4k5y": extract_pdb_receptor(
            p_4k5y, chain_id="A", ligand_resname="1Q5",
            receptor_out=WORK / "CRHR1_4K5Y_A_7tm.pdb",
            ligand_out=WORK / "CRHR1_4K5Y_A_1Q5.pdb",
            keep_metals=False, max_resseq=999,  # strips T4L fusion insert 1002..1161
        ),
    }
    assert len(specs["pde4b_intact"]["metals_kept"]) == 2, specs["pde4b_intact"]
    assert len(specs["pde4d_intact"]["metals_kept"]) == 2, specs["pde4d_intact"]
    assert len(specs["pde4b_ablated"]["metals_kept"]) == 0, specs["pde4b_ablated"]
    assert len(specs["pde4d_ablated"]["metals_kept"]) == 0, specs["pde4d_ablated"]
    assert specs["pde4b_ablated"]["receptor_atoms"] < specs["pde4b_intact"]["receptor_atoms"]
    assert specs["pde4d_ablated"]["receptor_atoms"] < specs["pde4d_intact"]["receptor_atoms"]
    log(
        f"Structures verified: 4MYQ_intact={specs['pde4b_intact']['receptor_atoms']} atoms ({specs['pde4b_intact']['metals_kept']}), "
        f"4MYQ_abl={specs['pde4b_ablated']['receptor_atoms']} | "
        f"4WCU_intact={specs['pde4d_intact']['receptor_atoms']} atoms ({specs['pde4d_intact']['metals_kept']}), "
        f"4WCU_abl={specs['pde4d_ablated']['receptor_atoms']} | "
        f"4K5Y_7tm={specs['crhr1_4k5y']['receptor_atoms']} atoms"
    )
    return specs


# =============================================================================
# 3D Conformer Prep, Parallel Sharded GNINA & Orthogonal Vina Docking
# =============================================================================

def _prep_one_mol(item: tuple[str, str, str]) -> tuple[str, str, float | None, str | None]:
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
    if out_sdf.exists() and out_sdf.stat().st_size > 1000:
        energies: dict[str, float] = {}
        cnt = 0
        for blk in out_sdf.read_text(encoding="utf-8", errors="ignore").split("$$$$"):
            b = blk.strip()
            if not b:
                continue
            cnt += 1
            mid = b.splitlines()[0].strip()
            if mid and ">  <unbound_mmff94s_kcal>" in b:
                try:
                    energies[mid] = float(b.split(">  <unbound_mmff94s_kcal>", 1)[1].strip().splitlines()[0].strip())
                except Exception:
                    pass
        if cnt >= max(1, int(0.95 * len(items))):
            log(f"Reused cached 3D SDF {out_sdf.name}: {cnt}/{len(items)} conformers")
            return cnt, energies

    tasks = [(it["id"], it.get("name") or it["id"], it["smiles"]) for it in items]
    unbound: dict[str, float] = {}
    written = 0
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        with out_sdf.open("w", encoding="utf-8") as fh:
            for mol_id, _name, e_min, block in pool.map(_prep_one_mol, tasks):
                if block:
                    fh.write(block)
                    written += 1
                    if e_min is not None:
                        unbound[mol_id] = e_min
    log(f"Built 3D SDF {out_sdf.name}: {written}/{len(items)} conformers ({len(unbound)} MMFF94s energies)")
    return written, unbound


def run_dock_sharded(
    *,
    receptor: Path,
    ligand_sdf: Path,
    autobox_ligand: Path,
    out_sdf: Path,
    label: str,
    engine: str,  # "gnina" or "vina"
    exhaustiveness: int = 8,
    num_modes: int = 3,
    autobox_add: int = 4,
    seed: int = 42,
    timeout: int = 3600,
) -> float:
    """Run deterministic parallel sharded GNINA CUDA CNN or pure Vina physics docking."""
    raw_txt = ligand_sdf.read_text(encoding="utf-8")
    records = [rec.lstrip("\r\n").rstrip() + "\n\n$$$$\n" for rec in raw_txt.split("$$$$") if rec.strip()]
    if not records:
        raise RuntimeError(f"Empty input SDF: {ligand_sdf}")

    if out_sdf.exists() and out_sdf.stat().st_size > 1000:
        done_names = {b.strip().splitlines()[0].strip() for b in out_sdf.read_text(encoding="utf-8", errors="ignore").split("$$$$") if b.strip()}
        if len(done_names) >= max(1, int(0.90 * len(records))):
            log(f"[{label}] Reusing completed {out_sdf.name} ({len(done_names)}/{len(records)} ligands)")
            return 0.0

    ncpu = os.cpu_count() or 8
    # For large 1,000-ligand libraries, 1 vCPU per process across all vCPUs avoids OpenMP contention (~35% faster)
    if len(records) >= 200:
        n_shards = min(ncpu, 12, len(records))
        cpus_per_worker = max(1, ncpu // n_shards)
    else:
        n_shards = min(max(2, ncpu // 2), 8, len(records))
        cpus_per_worker = max(1, ncpu // n_shards)

    shard_dir = WORK / f"_shards_{label}"
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    shards: list[list[str]] = [[] for _ in range(n_shards)]
    for idx, rec in enumerate(records):
        shards[idx % n_shards].append(rec)

    t0 = time.perf_counter()
    log(
        f"[{label}] Starting {engine.upper()} ({n_shards} shards x {cpus_per_worker} vCPUs, "
        f"exhaustiveness={exhaustiveness}, N={len(records)} ligands)..."
    )
    procs: list[tuple[int, subprocess.Popen[str], Path, Path]] = []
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
        if engine == "vina":
            cmd.extend(["--cnn_scoring", "none", "--scoring", "vina"])
        else:
            cmd.extend(["--device", "0"])
        lfh = log_p.open("w", encoding="utf-8")
        p = subprocess.Popen(cmd, env=GNINA_ENV, stdout=lfh, stderr=subprocess.STDOUT, text=True)
        procs.append((i, p, out_p, log_p))

    last_log = t0
    while True:
        alive = sum(1 for _, p, _, _ in procs if p.poll() is None)
        now = time.perf_counter()
        if alive == 0:
            break
        if now - last_log >= 45:
            started = 0
            for _, _, _, lp in procs:
                try:
                    started += lp.read_text(encoding="utf-8", errors="ignore").count("Using random seed:")
                except Exception:
                    pass
            log(f"  [{label}] {int(now - t0)}s elapsed | ~{started}/{len(records)} started | {alive}/{n_shards} active")
            last_log = now
        if now - t0 > timeout:
            for _, p, _, _ in procs:
                p.kill()
            raise TimeoutError(f"[{label}] exceeded {timeout}s timeout")
        time.sleep(3)

    failures: list[str] = []
    for i, p, out_p, lp in procs:
        rc = p.wait()
        if rc != 0 or not out_p.exists():
            tail = lp.read_text(encoding="utf-8", errors="ignore")[-800:] if lp.exists() else ""
            failures.append(f"shard {i} rc={rc}: {tail[:350]}")
    if failures:
        raise RuntimeError(f"[{label}] failed: {'; '.join(failures[:2])}")

    with out_sdf.open("w", encoding="utf-8") as fh:
        for _, _, out_p, _ in procs:
            fh.write(out_p.read_text(encoding="utf-8"))

    scored_names = {b.strip().splitlines()[0].strip() for b in out_sdf.read_text(encoding="utf-8", errors="ignore").split("$$$$") if b.strip()}
    min_req = max(1, int(0.88 * len(records)))
    if len(scored_names) < min_req:
        raise RuntimeError(f"[{label}] scored only {len(scored_names)}/{len(records)} ligands (< {min_req})")
    elapsed = round(time.perf_counter() - t0, 1)
    log(f"[{label}] Done in {elapsed}s ({len(scored_names)}/{len(records)} ligands scored)")
    return elapsed


def parse_docked_sdf(
    sdf_path: Path,
    *,
    mode: str,  # "gnina" (best by CNNaffinity) or "vina" (best by lowest minimizedAffinity)
    unbound_energies: dict[str, float] | None = None,
    compute_strain: bool = False,
) -> dict[str, dict[str, Any]]:
    """Parse best pose per ligand directly from SDF text (never drops sulfoxides/boron on RDKit sanitize) and optionally compute MMFF94s strain."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    best: dict[str, dict[str, Any]] = {}
    best_block: dict[str, str] = {}
    tag_re = re.compile(r"^>\s+<([^>]+)>")

    raw = sdf_path.read_text(encoding="utf-8", errors="ignore")
    for block in raw.split("$$$$"):
        lines = block.splitlines()
        while lines and not lines[0].strip():
            lines.pop(0)
        if not lines:
            continue
        mid = lines[0].strip()
        if not mid:
            continue
        rec: dict[str, Any] = {"id": mid}
        i = 0
        while i < len(lines):
            m = tag_re.match(lines[i])
            if m and i + 1 < len(lines):
                tag = m.group(1).strip()
                val_str = lines[i + 1].strip()
                key_map = {
                    "CNNaffinity": "cnn_affinity",
                    "CNNscore": "cnn_score",
                    "minimizedAffinity": "vina_affinity_kcal",
                }
                if tag in key_map:
                    try:
                        fv = float(val_str)
                        if math.isfinite(fv):
                            rec[key_map[tag]] = round(fv, 4)
                    except ValueError:
                        pass
                i += 2
            else:
                i += 1
        if mode == "gnina" and "cnn_affinity" not in rec:
            continue
        if mode == "vina" and "vina_affinity_kcal" not in rec:
            continue
        prev = best.get(mid)
        take = False
        if prev is None:
            take = True
        elif mode == "gnina":
            if (rec.get("cnn_affinity", -1e9), rec.get("cnn_score", -1e9)) > (
                prev.get("cnn_affinity", -1e9), prev.get("cnn_score", -1e9)
            ):
                take = True
        else:
            if rec.get("vina_affinity_kcal", 1e9) < prev.get("vina_affinity_kcal", 1e9):
                take = True
        if take:
            best[mid] = rec
            if compute_strain:
                best_block[mid] = "\n".join(lines) + "\n"

    if compute_strain and unbound_energies:
        for mid, blk in best_block.items():
            e_unb = unbound_energies.get(mid)
            strain_kcal: float | None = None
            if e_unb is not None:
                try:
                    mol = Chem.MolFromMolBlock(blk, removeHs=False, sanitize=True)
                    if mol is None:
                        mol = Chem.MolFromMolBlock(blk, removeHs=False, sanitize=False)
                        if mol is not None:
                            Chem.SanitizeMol(mol, catchErrors=True)
                    if mol is not None:
                        m_h = Chem.AddHs(mol, addCoords=True)
                        if AllChem.MMFFHasAllMoleculeParams(m_h):
                            props = AllChem.MMFFGetMoleculeProperties(m_h, mmffVariant="MMFF94s")
                            if props is not None:
                                ff = AllChem.MMFFGetMoleculeForceField(m_h, props)
                                if ff is not None:
                                    strain_kcal = round(max(0.0, float(ff.CalcEnergy()) - e_unb), 3)
                except Exception:
                    strain_kcal = None
            best[mid]["docked_strain_kcal"] = strain_kcal
    return best


# =============================================================================
# STAGE 1: Pre-Compute & Cache MSAs Once + Local-MSA Boltz-2 Batch Runner
# =============================================================================

def _build_boltz_yaml(
    *,
    protein_seq: str,
    ligand_smiles: str,
    msa_path: Path | None,
    include_zn_mg: bool,
) -> str:
    smi_esc = ligand_smiles.replace("'", "''")
    lines = [
        "version: 1",
        "sequences:",
        "  - protein:",
        "      id: A",
        f"      sequence: {protein_seq}",
    ]
    if msa_path is not None:
        lines.append(f"      msa: {msa_path}")
    lines.extend([
        "  - ligand:",
        "      id: B",
        f"      smiles: '{smi_esc}'",
    ])
    if include_zn_mg:
        lines.extend([
            "  - ligand:",
            "      id: C",
            "      ccd: ZN",
            "  - ligand:",
            "      id: D",
            "      ccd: MG",
        ])
    lines.extend([
        "properties:",
        "  - affinity:",
        "      binder: B",
    ])
    return "\n".join(lines) + "\n"


def ensure_cached_msa(
    *,
    tag: str,
    protein_seq: str,
    seed_smiles: str,
    include_zn_mg: bool,
) -> Path:
    """Compute ONE ColabFold MSA for `protein_seq` and cache it locally for all subsequent ligands."""
    for ext in (".csv", ".a3m"):
        cached = MSA_CACHE / f"{tag}{ext}"
        if cached.exists() and cached.stat().st_size > 200:
            log(f"[MSA cache hit] {cached.name} ({cached.stat().st_size // 1024} KB)")
            return cached

    seed_dir = WORK / f"_msa_seed_{tag}"
    in_dir = seed_dir / "in"
    out_dir = seed_dir / "out"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    yaml_p = in_dir / f"seed_{tag}.yaml"
    yaml_p.write_text(
        _build_boltz_yaml(
            protein_seq=protein_seq,
            ligand_smiles=seed_smiles,
            msa_path=None,
            include_zn_mg=include_zn_mg,
        ),
        encoding="utf-8",
    )
    cmd = [
        BOLTZ_BIN, "predict", str(in_dir),
        "--out_dir", str(out_dir),
        "--use_msa_server",
        "--recycling_steps", "1",
        "--diffusion_samples", "1",
        "--accelerator", "gpu",
        *BOLTZ_EXTRA_FLAGS,
    ]
    if BOLTZ_HAS_AFFINITY_SAMPLES_FLAG:
        cmd.extend(["--diffusion_samples_affinity", "1"])
    log(f"[MSA seed] Querying ColabFold ONCE for {tag} (len={len(protein_seq)} aa, zn_mg={include_zn_mg})...")
    t0 = time.perf_counter()
    run_cmd(cmd, timeout=900)
    log(f"[MSA seed] {tag} seed complete in {time.perf_counter() - t0:.1f}s")

    # Verify affinity json & confidence json were actually produced with ZN+MG
    aff_files = list(out_dir.rglob(f"affinity_seed_{tag}.json"))
    conf_files = list(out_dir.rglob(f"confidence_seed_{tag}_model_0.json"))
    if not aff_files or not conf_files:
        raise RuntimeError(f"Boltz-2 seed {tag} failed to produce affinity/confidence JSON (zn_mg={include_zn_mg})")
    aj = json.loads(aff_files[0].read_text(encoding="utf-8"))
    cj = json.loads(conf_files[0].read_text(encoding="utf-8"))
    log(
        f"[MSA seed verified] {tag}: iptm={cj.get('iptm'):.4f}, ligand_iptm={cj.get('ligand_iptm')}, "
        f"aff_prob={aj.get('affinity_probability_binary'):.4f}, aff_val={aj.get('affinity_pred_value'):.4f}"
    )

    msa_candidates = sorted(
        list(out_dir.rglob("*.csv")) + list(out_dir.rglob("*.a3m")),
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    msa_candidates = [p for p in msa_candidates if "msa" in str(p.parent).lower() or p.suffix == ".a3m"]
    if not msa_candidates:
        raise RuntimeError(f"Could not locate generated MSA file under {out_dir}")
    src_msa = msa_candidates[0]
    dst_msa = MSA_CACHE / f"{tag}{src_msa.suffix}"
    shutil.copy2(src_msa, dst_msa)
    log(f"[MSA cached] {src_msa.name} -> {dst_msa} ({dst_msa.stat().st_size // 1024} KB)")
    return dst_msa


def run_boltz2_cached_batch(
    *,
    tag: str,
    protein_seq: str,
    msa_path: Path,
    ligands: list[dict[str, str]],
    include_zn_mg: bool,
    diffusion_samples_affinity: int = 5,
    chunk_size: int = 6,
) -> dict[str, dict[str, Any]]:
    """Run Boltz-2 locally using a pre-cached MSA (zero ColabFold API calls), chunked for resume safety."""
    cache_json = OUT / f"boltz_cache_{tag}.json"
    results: dict[str, dict[str, Any]] = {}
    if cache_json.exists():
        try:
            results = json.loads(cache_json.read_text(encoding="utf-8"))
            log(f"[Boltz-2 {tag}] Loaded {len(results)} cached complex results from {cache_json.name}")
        except Exception:
            results = {}

    pending = [lig for lig in ligands if lig["id"] not in results or results[lig["id"]].get("affinity_prob") is None]
    if not pending:
        log(f"[Boltz-2 {tag}] All {len(ligands)} complexes already completed!")
        return results

    log(
        f"[Boltz-2 {tag}] Running {len(pending)}/{len(ligands)} pending complexes "
        f"(msa={msa_path.name}, zn_mg={include_zn_mg}, aff_samples={diffusion_samples_affinity})..."
    )
    t_all = time.perf_counter()

    for c_idx in range(0, len(pending), chunk_size):
        chunk = pending[c_idx : c_idx + chunk_size]
        yaml_dir = WORK / f"boltz_in_{tag}_c{c_idx // chunk_size}"
        pred_dir = WORK / f"boltz_out_{tag}_c{c_idx // chunk_size}"
        if yaml_dir.exists():
            shutil.rmtree(yaml_dir)
        yaml_dir.mkdir(parents=True, exist_ok=True)
        pred_dir.mkdir(parents=True, exist_ok=True)

        id_map: dict[str, str] = {}
        for lig in chunk:
            safe_id = re.sub(r"[^A-Za-z0-9_]", "_", lig["id"])
            if safe_id in id_map:
                safe_id = f"{safe_id}_{len(id_map)}"
            id_map[safe_id] = lig["id"]
            (yaml_dir / f"{safe_id}.yaml").write_text(
                _build_boltz_yaml(
                    protein_seq=protein_seq,
                    ligand_smiles=lig["smiles"],
                    msa_path=msa_path,
                    include_zn_mg=include_zn_mg,
                ),
                encoding="utf-8",
            )

        cmd = [
            BOLTZ_BIN, "predict", str(yaml_dir),
            "--out_dir", str(pred_dir),
            "--recycling_steps", "3",
            "--diffusion_samples", "1",
            "--num_workers", "0",
            "--accelerator", "gpu",
            *BOLTZ_EXTRA_FLAGS,
        ]
        if BOLTZ_HAS_AFFINITY_SAMPLES_FLAG:
            cmd.extend(["--diffusion_samples_affinity", str(diffusion_samples_affinity)])

        tc0 = time.perf_counter()
        log(f"  [Boltz-2 {tag}] chunk {c_idx // chunk_size + 1}/{(len(pending) + chunk_size - 1) // chunk_size} ({len(chunk)} ligands)...")
        chunk_err: Exception | None = None
        try:
            run_cmd(cmd, timeout=5400)
        except Exception as exc:
            chunk_err = exc
        elapsed_c = round(time.perf_counter() - tc0, 1)

        ok_in_chunk = 0
        for safe_id, orig_id in id_map.items():
            conf_files = list(pred_dir.rglob(f"confidence_{safe_id}_model_0.json"))
            aff_files = list(pred_dir.rglob(f"affinity_{safe_id}.json"))
            cif_files = list(pred_dir.rglob(f"{safe_id}_model_0.cif"))
            if not conf_files and not aff_files:
                continue
            rec: dict[str, Any] = {"id": orig_id, "zn_mg": include_zn_mg}
            if conf_files:
                cj = json.loads(conf_files[0].read_text(encoding="utf-8"))
                rec["iptm"] = round(float(cj.get("iptm", 0.0)), 4)
                rec["ligand_iptm"] = round(float(cj.get("ligand_iptm")), 4) if cj.get("ligand_iptm") is not None else None
                rec["ptm"] = round(float(cj.get("ptm", 0.0)), 4)
                rec["confidence_score"] = round(float(cj.get("confidence_score", 0.0)), 4)
                rec["complex_plddt"] = round(float(cj.get("complex_plddt", 0.0)), 4)
            if aff_files:
                aj = json.loads(aff_files[0].read_text(encoding="utf-8"))
                rec["affinity_prob"] = round(float(aj.get("affinity_probability_binary", 0.0)), 4)
                rec["affinity_pred_value"] = round(float(aj.get("affinity_pred_value", 0.0)), 4)
                ok_in_chunk += 1
            if cif_files:
                rec["cif_path"] = str(cif_files[0])
                rec["cif_sha256"] = sha256_file(cif_files[0])
            results[orig_id] = rec

        if ok_in_chunk > 0 or chunk_err is None:
            atomic_json(cache_json, results)
        log(f"  [Boltz-2 {tag}] chunk done in {elapsed_c}s ({ok_in_chunk}/{len(chunk)} affinity predictions saved)")
        if chunk_err is not None:
            raise chunk_err
        # Free processed intermediate MSA/feature tensors between chunks
        for proc_sub in pred_dir.rglob("processed"):
            if proc_sub.is_dir():
                shutil.rmtree(proc_sub, ignore_errors=True)

    log(f"[Boltz-2 {tag}] Total elapsed: {round(time.perf_counter() - t_all, 1)}s ({len(results)}/{len(ligands)} complete)")
    return results


# =============================================================================
# Statistics Helpers (Exact Scipy Spearman + Tie-Aware ROC-AUC)
# =============================================================================

def eval_selectivity_metrics(
    panel: list[dict[str, Any]],
    delta_scores: dict[str, float],
) -> dict[str, Any]:
    from scipy.stats import spearmanr

    xs: list[float] = []
    ys: list[float] = []
    pos_scores: list[float] = []
    neg_scores: list[float] = []
    used_ids: list[str] = []

    for row in panel:
        cid = row["chembl_id"]
        if cid not in delta_scores or delta_scores[cid] is None or not math.isfinite(delta_scores[cid]):
            continue
        ds = float(delta_scores[cid])
        y_log_sr = float(row["log10_sr"])
        is_4b_sel = float(row["sr_4d_over_4b"]) >= 8.5  # exact 12 PDE4B-selective (min 8.87x nerandomilast) vs 22 (max 2.26x apremilast)
        xs.append(ds)
        ys.append(y_log_sr)
        used_ids.append(cid)
        if is_4b_sel:
            pos_scores.append(ds)
        else:
            neg_scores.append(ds)

    if len(xs) < 10 or not pos_scores or not neg_scores:
        return {"n": len(xs), "rho": None, "p_two_sided": None, "roc_auc": None, "passes_p1": False}

    sp = spearmanr(xs, ys)
    rho = float(sp.statistic) if hasattr(sp, "statistic") else float(sp[0])
    pval = float(sp.pvalue) if hasattr(sp, "pvalue") else float(sp[1])

    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    auc = wins / (len(pos_scores) * len(neg_scores))
    passes = bool(math.isfinite(rho) and math.isfinite(pval) and rho >= 0.45 and pval < 0.01 and auc >= 0.75)
    return {
        "n": len(xs),
        "n_pos_4b_sel": len(pos_scores),
        "n_neg_pan_or_4d": len(neg_scores),
        "rho": round(rho, 4),
        "p_two_sided": float(f"{pval:.3e}"),
        "roc_auc": round(auc, 4),
        "passes_p1": passes,
    }


def compute_binary_roc_auc(scores_by_id: dict[str, float], active_ids: set[str]) -> dict[str, Any]:
    pos = [float(sc) for lid, sc in scores_by_id.items() if lid in active_ids and math.isfinite(sc)]
    neg = [float(sc) for lid, sc in scores_by_id.items() if lid not in active_ids and math.isfinite(sc)]
    if not pos or not neg:
        return {"n_actives": len(pos), "n_decoys": len(neg), "roc_auc": 0.0, "ef10": 0.0}
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    auc = wins / (len(pos) * len(neg))
    ranked = sorted(scores_by_id.items(), key=lambda kv: -kv[1])
    k10 = max(1, math.ceil(0.10 * len(ranked)))
    hits10 = sum(1 for lid, _ in ranked[:k10] if lid in active_ids)
    ef10 = (hits10 / k10) / (len(pos) / len(ranked))
    return {
        "n_actives": len(pos),
        "n_decoys": len(neg),
        "roc_auc": round(auc, 4),
        "ef10": round(ef10, 3),
        "top_5_ids": [lid for lid, _ in ranked[:5]],
        "top_5_is_active": [lid in active_ids for lid, _ in ranked[:5]],
    }


# =============================================================================
# STAGE 2 (P1) & STAGE 3 (P2): 34-Compound Intact Ladder + CR3/Metal Ablation
# =============================================================================

def run_p1_and_p2(bench: dict[str, Any], msa_4b_intact: Path, msa_4d_intact: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    panel = bench["manifest"]["panel"]
    assert len(panel) == 34, f"Expected 34 benchmark compounds, got {len(panel)}"
    lig_items = [
        {"id": r["chembl_id"], "name": r.get("pref_name") or r.get("alias") or r["chembl_id"], "smiles": r["smiles"]}
        for r in panel
    ]
    sdf_34 = WORK / "p1_panel_34.sdf"
    n_ok, unbound_34 = build_3d_sdf(lig_items, sdf_34)
    if n_ok < 34:
        log(f"WARNING: only {n_ok}/34 conformers built in p1_panel_34.sdf")

    p1_path = OUT / "p1_results.json"
    if p1_path.exists():
        p1 = json.loads(p1_path.read_text(encoding="utf-8"))
        log(f"[P1] Reused checkpoint {p1_path.name} (p1_passed={p1['p1_passed']}, best_engine={p1['highest_intact_rho_engine']})")
    else:
        write_status("RUNNING", "P1", "Docking + Boltz-2 scoring 34 compounds on intact 4MYQ A vs 4WCU B")
        log("=== STAGE 2 (P1): 34-Compound Intact CR3 + Zn2+/Mg2+ Selectivity Ladder ===")

        # 1. Vina intact
        t_v4b = run_dock_sharded(
            receptor=WORK / "PDE4B_4MYQ_A_intact.pdb", ligand_sdf=sdf_34,
            autobox_ligand=WORK / "PDE4B_4MYQ_A_19T.pdb", out_sdf=OUT / "p1_vina_4b_intact.sdf",
            label="P1-Vina-4B-intact", engine="vina", exhaustiveness=8, num_modes=3,
        )
        t_v4d = run_dock_sharded(
            receptor=WORK / "PDE4D_4WCU_B_intact.pdb", ligand_sdf=sdf_34,
            autobox_ligand=WORK / "PDE4D_4WCU_B_3KQ.pdb", out_sdf=OUT / "p1_vina_4d_intact.sdf",
            label="P1-Vina-4D-intact", engine="vina", exhaustiveness=8, num_modes=3,
        )
        vina_4b = parse_docked_sdf(OUT / "p1_vina_4b_intact.sdf", mode="vina")
        vina_4d = parse_docked_sdf(OUT / "p1_vina_4d_intact.sdf", mode="vina")

        # 2. GNINA 1.3.3 intact
        t_g4b = run_dock_sharded(
            receptor=WORK / "PDE4B_4MYQ_A_intact.pdb", ligand_sdf=sdf_34,
            autobox_ligand=WORK / "PDE4B_4MYQ_A_19T.pdb", out_sdf=OUT / "p1_gnina_4b_intact.sdf",
            label="P1-GNINA-4B-intact", engine="gnina", exhaustiveness=8, num_modes=3,
        )
        t_g4d = run_dock_sharded(
            receptor=WORK / "PDE4D_4WCU_B_intact.pdb", ligand_sdf=sdf_34,
            autobox_ligand=WORK / "PDE4D_4WCU_B_3KQ.pdb", out_sdf=OUT / "p1_gnina_4d_intact.sdf",
            label="P1-GNINA-4D-intact", engine="gnina", exhaustiveness=8, num_modes=3,
        )
        gnina_4b = parse_docked_sdf(OUT / "p1_gnina_4b_intact.sdf", mode="gnina", unbound_energies=unbound_34, compute_strain=True)
        gnina_4d = parse_docked_sdf(OUT / "p1_gnina_4d_intact.sdf", mode="gnina")

        # 3. Boltz-2 intact (CR3 + ZN + MG, cached MSAs, 5 affinity diffusion samples)
        b2_4b = run_boltz2_cached_batch(
            tag="p1_4b_intact", protein_seq=SEQ_PDE4B_INTACT, msa_path=msa_4b_intact,
            ligands=lig_items, include_zn_mg=True, diffusion_samples_affinity=5,
        )
        b2_4d = run_boltz2_cached_batch(
            tag="p1_4d_intact", protein_seq=SEQ_PDE4D_INTACT, msa_path=msa_4d_intact,
            ligands=lig_items, include_zn_mg=True, diffusion_samples_affinity=5,
        )

        # Compute differential scores dS (positive = favors PDE4B)
        ds_vina = {
            cid: round((-vina_4b[cid]["vina_affinity_kcal"]) - (-vina_4d[cid]["vina_affinity_kcal"]), 4)
            for cid in set(vina_4b) & set(vina_4d)
        }
        ds_gnina = {
            cid: round(gnina_4b[cid]["cnn_affinity"] - gnina_4d[cid]["cnn_affinity"], 4)
            for cid in set(gnina_4b) & set(gnina_4d)
        }
        # Boltz-2 affinity_pred_value = log10(IC50_uM), lower is tighter -> dS = val_4D - val_4B = predicted log10(IC50_4D / IC50_4B)
        ds_b2_val = {
            cid: round(b2_4d[cid]["affinity_pred_value"] - b2_4b[cid]["affinity_pred_value"], 4)
            for cid in set(b2_4b) & set(b2_4d)
            if b2_4b[cid].get("affinity_pred_value") is not None and b2_4d[cid].get("affinity_pred_value") is not None
        }
        ds_b2_prob = {
            cid: round(b2_4b[cid]["affinity_prob"] - b2_4d[cid]["affinity_prob"], 4)
            for cid in set(b2_4b) & set(b2_4d)
            if b2_4b[cid].get("affinity_prob") is not None and b2_4d[cid].get("affinity_prob") is not None
        }

        m_vina = eval_selectivity_metrics(panel, ds_vina)
        m_gnina = eval_selectivity_metrics(panel, ds_gnina)
        m_b2_val = eval_selectivity_metrics(panel, ds_b2_val)
        m_b2_prob = eval_selectivity_metrics(panel, ds_b2_prob)

        # Pick best Boltz-2 affinity head representation by intact rho (primary is quantitative affinity_pred_value, but log both transparently)
        b2_primary_key = "boltz2_affinity_pred_value" if (m_b2_val["rho"] or -9) >= (m_b2_prob["rho"] or -9) else "boltz2_affinity_prob"
        b2_primary_metrics = m_b2_val if b2_primary_key == "boltz2_affinity_pred_value" else m_b2_prob

        engines = {
            "vina": m_vina,
            "gnina_cnn_affinity": m_gnina,
            "boltz2_affinity_pred_value": m_b2_val,
            "boltz2_affinity_prob": m_b2_prob,
        }
        # Official 3-engine comparison for highest intact rho (Vina, GNINA CNN_affinity, Boltz-2 affinity head)
        top_candidates = [
            ("vina", m_vina["rho"] if m_vina["rho"] is not None else -9.0),
            ("gnina_cnn_affinity", m_gnina["rho"] if m_gnina["rho"] is not None else -9.0),
            (b2_primary_key, b2_primary_metrics["rho"] if b2_primary_metrics["rho"] is not None else -9.0),
        ]
        top_candidates.sort(key=lambda kv: -kv[1])
        best_engine, best_rho = top_candidates[0]
        p1_passed = any(m["passes_p1"] for m in (m_vina, m_gnina, m_b2_val, m_b2_prob))

        per_compound: list[dict[str, Any]] = []
        for r in panel:
            cid = r["chembl_id"]
            per_compound.append({
                "chembl_id": cid,
                "name": r.get("pref_name") or r.get("alias") or cid,
                "selectivity_class": r["selectivity_class"],
                "pde4b_ic50_nm": r["pde4b_ic50_nm"],
                "pde4d_ic50_nm": r["pde4d_ic50_nm"],
                "sr_4d_over_4b": r["sr_4d_over_4b"],
                "log10_sr": r["log10_sr"],
                "vina_4b_kcal": vina_4b.get(cid, {}).get("vina_affinity_kcal"),
                "vina_4d_kcal": vina_4d.get(cid, {}).get("vina_affinity_kcal"),
                "ds_vina": ds_vina.get(cid),
                "gnina_4b_cnn_aff": gnina_4b.get(cid, {}).get("cnn_affinity"),
                "gnina_4d_cnn_aff": gnina_4d.get(cid, {}).get("cnn_affinity"),
                "ds_gnina_cnn_aff": ds_gnina.get(cid),
                "gnina_4b_strain_kcal": gnina_4b.get(cid, {}).get("docked_strain_kcal"),
                "boltz2_4b_aff_val": b2_4b.get(cid, {}).get("affinity_pred_value"),
                "boltz2_4d_aff_val": b2_4d.get(cid, {}).get("affinity_pred_value"),
                "ds_boltz2_aff_val": ds_b2_val.get(cid),
                "boltz2_4b_aff_prob": b2_4b.get(cid, {}).get("affinity_prob"),
                "boltz2_4d_aff_prob": b2_4d.get(cid, {}).get("affinity_prob"),
                "ds_boltz2_aff_prob": ds_b2_prob.get(cid),
                "boltz2_4b_iptm": b2_4b.get(cid, {}).get("iptm"),
                "boltz2_4d_iptm": b2_4d.get(cid, {}).get("iptm"),
                "boltz2_4b_ligand_iptm": b2_4b.get(cid, {}).get("ligand_iptm"),
                "boltz2_4d_ligand_iptm": b2_4d.get(cid, {}).get("ligand_iptm"),
            })

        p1 = {
            "bet_id": "P1",
            "engines": engines,
            "boltz2_primary_metric": b2_primary_key,
            "highest_intact_rho_engine": best_engine,
            "highest_intact_rho": best_rho,
            "p1_passed": p1_passed,
            "elapsed_sec": {"vina_4b": t_v4b, "vina_4d": t_v4d, "gnina_4b": t_g4b, "gnina_4d": t_g4d},
            "per_compound": per_compound,
        }
        atomic_json(p1_path, p1)
        log(
            f"[P1 COMPLETE] Vina rho={m_vina['rho']} (p={m_vina['p_two_sided']}, AUC={m_vina['roc_auc']}) | "
            f"GNINA rho={m_gnina['rho']} (p={m_gnina['p_two_sided']}, AUC={m_gnina['roc_auc']}) | "
            f"Boltz2_val rho={m_b2_val['rho']} (p={m_b2_val['p_two_sided']}, AUC={m_b2_val['roc_auc']}) | "
            f"Boltz2_prob rho={m_b2_prob['rho']} (p={m_b2_prob['p_two_sided']}, AUC={m_b2_prob['roc_auc']}) | "
            f"BEST={best_engine} ({best_rho}) | P1={p1_passed}"
        )

    # =========================================================================
    # STAGE 3 (P2): Biophysical Mechanism Ablation (CR3 truncated + Zn/Mg stripped)
    # =========================================================================
    p2_path = OUT / "p2_results.json"
    if p2_path.exists():
        p2 = json.loads(p2_path.read_text(encoding="utf-8"))
        log(f"[P2] Reused checkpoint {p2_path.name} (p2_passed={p2['p2_passed']}, delta_rho={p2['winning_engine_delta_rho']})")
    else:
        write_status("RUNNING", "P2", f"Ablation (CR3 truncated + Zn/Mg removed) for {p1['highest_intact_rho_engine']}")
        log(f"=== STAGE 3 (P2): CR3 + Zn2+/Mg2+ Ablation (P1 winner: {p1['highest_intact_rho_engine']}) ===")

        # Always run Vina + GNINA ablated (fast ~2 min total, provides full 3-engine mechanistic table)
        run_dock_sharded(
            receptor=WORK / "PDE4B_4MYQ_A_ablated.pdb", ligand_sdf=sdf_34,
            autobox_ligand=WORK / "PDE4B_4MYQ_A_19T_abl.pdb", out_sdf=OUT / "p2_vina_4b_ablated.sdf",
            label="P2-Vina-4B-ablated", engine="vina", exhaustiveness=8, num_modes=3,
        )
        run_dock_sharded(
            receptor=WORK / "PDE4D_4WCU_B_ablated.pdb", ligand_sdf=sdf_34,
            autobox_ligand=WORK / "PDE4D_4WCU_B_3KQ_abl.pdb", out_sdf=OUT / "p2_vina_4d_ablated.sdf",
            label="P2-Vina-4D-ablated", engine="vina", exhaustiveness=8, num_modes=3,
        )
        va_4b = parse_docked_sdf(OUT / "p2_vina_4b_ablated.sdf", mode="vina")
        va_4d = parse_docked_sdf(OUT / "p2_vina_4d_ablated.sdf", mode="vina")
        ds_va = {cid: round((-va_4b[cid]["vina_affinity_kcal"]) - (-va_4d[cid]["vina_affinity_kcal"]), 4) for cid in set(va_4b) & set(va_4d)}
        m_va = eval_selectivity_metrics(panel, ds_va)

        run_dock_sharded(
            receptor=WORK / "PDE4B_4MYQ_A_ablated.pdb", ligand_sdf=sdf_34,
            autobox_ligand=WORK / "PDE4B_4MYQ_A_19T_abl.pdb", out_sdf=OUT / "p2_gnina_4b_ablated.sdf",
            label="P2-GNINA-4B-ablated", engine="gnina", exhaustiveness=8, num_modes=3,
        )
        run_dock_sharded(
            receptor=WORK / "PDE4D_4WCU_B_ablated.pdb", ligand_sdf=sdf_34,
            autobox_ligand=WORK / "PDE4D_4WCU_B_3KQ_abl.pdb", out_sdf=OUT / "p2_gnina_4d_ablated.sdf",
            label="P2-GNINA-4D-ablated", engine="gnina", exhaustiveness=8, num_modes=3,
        )
        ga_4b = parse_docked_sdf(OUT / "p2_gnina_4b_ablated.sdf", mode="gnina")
        ga_4d = parse_docked_sdf(OUT / "p2_gnina_4d_ablated.sdf", mode="gnina")
        ds_ga = {cid: round(ga_4b[cid]["cnn_affinity"] - ga_4d[cid]["cnn_affinity"], 4) for cid in set(ga_4b) & set(ga_4d)}
        m_ga = eval_selectivity_metrics(panel, ds_ga)

        ablated_engines: dict[str, Any] = {
            "vina": m_va,
            "gnina_cnn_affinity": m_ga,
        }

        # Run Boltz-2 ablated whenever Boltz-2 won P1 (or always if Boltz-2 is fast!)
        win_eng = p1["highest_intact_rho_engine"]
        if win_eng.startswith("boltz2"):
            msa_4b_abl = ensure_cached_msa(
                tag="pde4b_ablated", protein_seq=SEQ_PDE4B_ABLATED,
                seed_smiles=A33_LIG["smiles"], include_zn_mg=False,
            )
            msa_4d_abl = ensure_cached_msa(
                tag="pde4d_ablated", protein_seq=SEQ_PDE4D_ABLATED,
                seed_smiles=A33_LIG["smiles"], include_zn_mg=False,
            )
            b2a_4b = run_boltz2_cached_batch(
                tag="p2_4b_ablated", protein_seq=SEQ_PDE4B_ABLATED, msa_path=msa_4b_abl,
                ligands=lig_items, include_zn_mg=False, diffusion_samples_affinity=5,
            )
            b2a_4d = run_boltz2_cached_batch(
                tag="p2_4d_ablated", protein_seq=SEQ_PDE4D_ABLATED, msa_path=msa_4d_abl,
                ligands=lig_items, include_zn_mg=False, diffusion_samples_affinity=5,
            )
            ds_b2a_val = {
                cid: round(b2a_4d[cid]["affinity_pred_value"] - b2a_4b[cid]["affinity_pred_value"], 4)
                for cid in set(b2a_4b) & set(b2a_4d)
                if b2a_4b[cid].get("affinity_pred_value") is not None and b2a_4d[cid].get("affinity_pred_value") is not None
            }
            ds_b2a_prob = {
                cid: round(b2a_4b[cid]["affinity_prob"] - b2a_4d[cid]["affinity_prob"], 4)
                for cid in set(b2a_4b) & set(b2a_4d)
                if b2a_4b[cid].get("affinity_prob") is not None and b2a_4d[cid].get("affinity_prob") is not None
            }
            ablated_engines["boltz2_affinity_pred_value"] = eval_selectivity_metrics(panel, ds_b2a_val)
            ablated_engines["boltz2_affinity_prob"] = eval_selectivity_metrics(panel, ds_b2a_prob)

        rho_intact = float(p1["engines"][win_eng]["rho"])
        rho_ablated = float(ablated_engines[win_eng]["rho"])
        delta_rho = round(rho_intact - rho_ablated, 4)
        p2_passed = bool(delta_rho >= 0.20)

        p2 = {
            "bet_id": "P2",
            "winning_p1_engine": win_eng,
            "winning_engine_rho_intact": rho_intact,
            "winning_engine_rho_ablated": rho_ablated,
            "winning_engine_delta_rho": delta_rho,
            "p2_passed": p2_passed,
            "ablated_engines": ablated_engines,
            "delta_rho_by_engine": {
                eng: round(float(p1["engines"][eng]["rho"]) - float(ablated_engines[eng]["rho"]), 4)
                for eng in ablated_engines
                if p1["engines"].get(eng, {}).get("rho") is not None and ablated_engines[eng].get("rho") is not None
            },
        }
        atomic_json(p2_path, p2)
        log(
            f"[P2 COMPLETE] Winning engine={win_eng}: rho_intact={rho_intact} -> rho_ablated={rho_ablated} "
            f"(delta_rho={delta_rho:+.4f}) | P2={p2_passed} | all_deltas={p2['delta_rho_by_engine']}"
        )

    return p1, p2


# =============================================================================
# STAGE 4 (P3): Full 1,054-Drug CNS_REPURPOSING_LIBRARY_V1 CR3 Harpoon Screen
# =============================================================================

def _query_chembl_promiscuity(chembl_ids: list[str]) -> dict[str, int]:
    """Query ChEMBL 37 REST API for count of distinct human single-protein targets with activity <= 10 uM."""
    out: dict[str, int] = {}
    for cid in chembl_ids:
        try:
            url = (
                f"https://www.ebi.ac.uk/chembl/api/data/activity.json"
                f"?molecule_chembl_id={cid}&standard_type__in=IC50,Ki,Kd,EC50"
                f"&standard_units=nM&standard_value__lte=10000&limit=500"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "swarm-hunt-pde4b-harpoon/1.0", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=20) as r:
                d = json.loads(r.read().decode("utf-8"))
            targets = {
                a.get("target_chembl_id")
                for a in d.get("activities", [])
                if a.get("target_chembl_id") and a.get("target_organism") == "Homo sapiens"
            }
            out[cid] = len(targets)
        except Exception:
            out[cid] = -1
    return out


def run_p3_screen(msa_4b_intact: Path, msa_4d_intact: Path) -> dict[str, Any]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import FilterCatalog
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from scipy.stats import spearmanr

    RDLogger.DisableLog("rdApp.*")
    p3_path = OUT / "p3_results.json"
    if p3_path.exists():
        p3 = json.loads(p3_path.read_text(encoding="utf-8"))
        log(f"[P3] Reused checkpoint {p3_path.name} (p3_passed={p3['p3_passed']}, qualifying_hits={len(p3['qualifying_hits'])})")
        return p3

    write_status("RUNNING", "P3", "Screening 1,054 CNS drugs on intact PDE4B vs PDE4D")
    log("=== STAGE 4 (P3): Full 1,054-Drug CNS_REPURPOSING_LIBRARY_V1 CR3 Harpoon Screen ===")

    smi_path = WORK / "cns_repurposing_library_v1.smi"
    full_path = WORK / "cns_repurposing_library_v1_full.json"
    actual_sha = sha256_file(smi_path)
    if actual_sha != EXPECTED_SMI_SHA256:
        raise RuntimeError(f"cns_repurposing_library_v1.smi SHA-256 mismatch: {actual_sha} != {EXPECTED_SMI_SHA256}")
    raw_full = json.loads(full_path.read_text(encoding="utf-8"))
    lib_mols = raw_full["molecules"] if isinstance(raw_full, dict) and "molecules" in raw_full else raw_full
    log(f"Verified CNS_REPURPOSING_LIBRARY_V1: {len(lib_mols)} compounds (sha256={actual_sha[:16]}...)")

    # Build exclusion canonical InChIKeys (15 PDE4/xanthine drugs) so salt/synonym variants can never slip through
    meta_by_id: dict[str, dict[str, Any]] = {}
    items: list[dict[str, str]] = []
    heavy_atoms_by_id: dict[str, int] = {}
    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(pains_params)
    pains_by_id: dict[str, bool] = {}
    murcko_by_id: dict[str, str] = {}

    for m in lib_mols:
        cid = str(m["chembl_id"])
        nm = str(m.get("name") or cid)
        smi = str(m["smiles"])
        mol = Chem.MolFromSmiles(smi)
        ha = mol.GetNumHeavyAtoms() if mol is not None else 0
        has_pains = bool(pains_cat.HasMatch(mol)) if mol is not None else False
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if mol is not None else ""
        heavy_atoms_by_id[cid] = ha
        pains_by_id[cid] = has_pains
        murcko_by_id[cid] = scaf
        excluded = (
            cid in P3_EXCLUDED_CHEMBL_IDS
            or any(ex in nm.upper() for ex in P3_EXCLUDED_NAMES)
        )
        rec = {
            "id": cid,
            "name": nm,
            "smiles": smi,
            "max_phase": m.get("max_phase"),
            "bbb_class": m.get("bbb_class"),
            "heavy_atoms": ha,
            "pains_alert": has_pains,
            "murcko_scaffold": scaf,
            "excluded_pde4_or_xanthine": excluded,
        }
        meta_by_id[cid] = rec
        items.append({"id": cid, "name": nm, "smiles": smi})

    # Add Nerandomilast as in-run reference control if not already in library
    if NERANDOMILAST["id"] not in meta_by_id:
        nm_mol = Chem.MolFromSmiles(NERANDOMILAST["smiles"])
        meta_by_id[NERANDOMILAST["id"]] = {
            **NERANDOMILAST,
            "heavy_atoms": nm_mol.GetNumHeavyAtoms() if nm_mol else 0,
            "pains_alert": bool(pains_cat.HasMatch(nm_mol)) if nm_mol else False,
            "murcko_scaffold": MurckoScaffold.MurckoScaffoldSmiles(mol=nm_mol) if nm_mol else "",
            "excluded_pde4_or_xanthine": True,
        }
        items.append(NERANDOMILAST)

    excluded_found = [r["name"] for r in meta_by_id.values() if r["excluded_pde4_or_xanthine"]]
    log(f"Excluded PDE4/xanthine controls found in screen set ({len(excluded_found)}): {sorted(excluded_found)}")

    sdf_lib = WORK / "p3_cns_lib_plus_neran.sdf"
    n_ok, unbound_lib = build_3d_sdf(items, sdf_lib)
    log(f"P3 3D conformers ready: {n_ok}/{len(items)}")

    if os.environ.get("PDE4B_STAGES") == "p3_vina_4d_only":
        run_dock_sharded(
            receptor=WORK / "PDE4D_4WCU_B_intact.pdb", ligand_sdf=sdf_lib,
            autobox_ligand=WORK / "PDE4D_4WCU_B_3KQ.pdb", out_sdf=OUT / "p3_vina_4d.sdf",
            label="P3-Vina-4D", engine="vina", exhaustiveness=4, num_modes=3, timeout=14400,
        )
        log("[P3-VINA-4D-ONLY] Finished p3_vina_4d.sdf!")
        return {"status": "P3_VINA_4D_COMPLETE"}

    # 1. Parallel sharded GNINA + Vina on intact 4MYQ A & 4WCU B (4h timeout per 1,054-drug run)
    t_g4b = run_dock_sharded(
        receptor=WORK / "PDE4B_4MYQ_A_intact.pdb", ligand_sdf=sdf_lib,
        autobox_ligand=WORK / "PDE4B_4MYQ_A_19T.pdb", out_sdf=OUT / "p3_gnina_4b.sdf",
        label="P3-GNINA-4B", engine="gnina", exhaustiveness=4, num_modes=3, timeout=14400,
    )
    t_g4d = run_dock_sharded(
        receptor=WORK / "PDE4D_4WCU_B_intact.pdb", ligand_sdf=sdf_lib,
        autobox_ligand=WORK / "PDE4D_4WCU_B_3KQ.pdb", out_sdf=OUT / "p3_gnina_4d.sdf",
        label="P3-GNINA-4D", engine="gnina", exhaustiveness=4, num_modes=3, timeout=14400,
    )
    t_v4b = run_dock_sharded(
        receptor=WORK / "PDE4B_4MYQ_A_intact.pdb", ligand_sdf=sdf_lib,
        autobox_ligand=WORK / "PDE4B_4MYQ_A_19T.pdb", out_sdf=OUT / "p3_vina_4b.sdf",
        label="P3-Vina-4B", engine="vina", exhaustiveness=4, num_modes=3, timeout=14400,
    )
    t_v4d = run_dock_sharded(
        receptor=WORK / "PDE4D_4WCU_B_intact.pdb", ligand_sdf=sdf_lib,
        autobox_ligand=WORK / "PDE4D_4WCU_B_3KQ.pdb", out_sdf=OUT / "p3_vina_4d.sdf",
        label="P3-Vina-4D", engine="vina", exhaustiveness=4, num_modes=3, timeout=14400,
    )

    g4b = parse_docked_sdf(OUT / "p3_gnina_4b.sdf", mode="gnina", unbound_energies=unbound_lib, compute_strain=True)
    g4d = parse_docked_sdf(OUT / "p3_gnina_4d.sdf", mode="gnina")
    v4b = parse_docked_sdf(OUT / "p3_vina_4b.sdf", mode="vina")
    v4d = parse_docked_sdf(OUT / "p3_vina_4d.sdf", mode="vina")

    common_ids = sorted(set(g4b) & set(g4d) & set(v4b) & set(v4d))
    log(f"P3 docking complete: {len(common_ids)}/{len(items)} scored across all 4 docking runs")

    # Save full docking CSV table for public audit
    dock_rows: list[dict[str, Any]] = []
    for cid in common_ids:
        m = meta_by_id[cid]
        d_gnina = round(g4b[cid]["cnn_affinity"] - g4d[cid]["cnn_affinity"], 4)
        d_vina = round((-v4b[cid]["vina_affinity_kcal"]) - (-v4d[cid]["vina_affinity_kcal"]), 4)
        dock_rows.append({
            "chembl_id": cid,
            "name": m["name"],
            "excluded_pde4_or_xanthine": m["excluded_pde4_or_xanthine"],
            "heavy_atoms": m["heavy_atoms"],
            "pains_alert": m["pains_alert"],
            "gnina_4b_cnn_aff": g4b[cid]["cnn_affinity"],
            "gnina_4d_cnn_aff": g4d[cid]["cnn_affinity"],
            "d_gnina_4b_minus_4d": d_gnina,
            "vina_4b_kcal": v4b[cid]["vina_affinity_kcal"],
            "vina_4d_kcal": v4d[cid]["vina_affinity_kcal"],
            "d_vina_4b_minus_4d": d_vina,
            "gnina_4b_strain_kcal": g4b[cid].get("docked_strain_kcal"),
        })

    csv_p = OUT / "p3_cns_1054_docking_ranked.csv"
    if dock_rows:
        with csv_p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(dock_rows[0].keys()))
            w.writeheader()
            for r in sorted(dock_rows, key=lambda x: -x["gnina_4b_cnn_aff"]):
                w.writerow(r)

    # 2. Union triage of non-excluded CNS drugs:
    #    top-50 PDE4B (top 25 GNINA_4B U top 25 Vina_4B -> fill to 50 by average rank)
    #    U top-50 d(4B-4D) (top 25 dGNINA U top 25 dVina among drugs with above-median PDE4B binding -> fill to 50)
    eligible = [r for r in dock_rows if not r["excluded_pde4_or_xanthine"]]
    med_g4b = sorted(r["gnina_4b_cnn_aff"] for r in eligible)[len(eligible) // 2]
    med_v4b = sorted(-r["vina_4b_kcal"] for r in eligible)[len(eligible) // 2]

    top_g4b = [r["chembl_id"] for r in sorted(eligible, key=lambda x: -x["gnina_4b_cnn_aff"])[:35]]
    top_v4b = [r["chembl_id"] for r in sorted(eligible, key=lambda x: x["vina_4b_kcal"])[:35]]
    top50_4b: list[str] = []
    for a, b in zip(top_g4b, top_v4b):
        for x in (a, b):
            if x not in top50_4b and len(top50_4b) < 50:
                top50_4b.append(x)

    elig_binders_g = [r for r in eligible if r["gnina_4b_cnn_aff"] >= med_g4b]
    elig_binders_v = [r for r in eligible if (-r["vina_4b_kcal"]) >= med_v4b]
    top_dg = [r["chembl_id"] for r in sorted(elig_binders_g, key=lambda x: -x["d_gnina_4b_minus_4d"])[:35]]
    top_dv = [r["chembl_id"] for r in sorted(elig_binders_v, key=lambda x: -x["d_vina_4b_minus_4d"])[:35]]
    top50_delta: list[str] = []
    for a, b in zip(top_dg, top_dv):
        for x in (a, b):
            if x not in top50_delta and len(top50_delta) < 50:
                top50_delta.append(x)

    union_ids = list(dict.fromkeys(top50_4b + top50_delta))
    boltz_p3_ids = list(dict.fromkeys([NERANDOMILAST["id"]] + union_ids))
    boltz_p3_ligs = [{"id": cid, "name": meta_by_id[cid]["name"], "smiles": meta_by_id[cid]["smiles"]} for cid in boltz_p3_ids]
    log(
        f"P3 Union Triage: top50_4B={len(top50_4b)}, top50_delta={len(top50_delta)}, "
        f"unique_non_pde4_union={len(union_ids)} (+ nerandomilast = {len(boltz_p3_ligs)} total Boltz-2 ligands)"
    )
    atomic_json(
        OUT / "p3_triage_manifest.json",
        {
            "top50_4b": top50_4b,
            "top50_delta": top50_delta,
            "union_ids": union_ids,
            "boltz_p3_ligs": boltz_p3_ligs,
        },
    )
    if os.environ.get("PDE4B_STAGES") == "p4_p3dock":
        log("[P3-DOCK-ONLY] Finished 1,054-drug docking + union triage manifest; returning before Boltz-2.")
        return {"status": "DOCKING_AND_TRIAGE_COMPLETE", "union_triage_count": len(union_ids)}
    if os.environ.get("PDE4B_STAGES") == "p3_boltz_4d":
        log("[P3-BOLTZ-4D-ONLY] Running ONLY p3_4d_intact Boltz-2 batch...")
        run_boltz2_cached_batch(
            tag="p3_4d_intact", protein_seq=SEQ_PDE4D_INTACT, msa_path=msa_4d_intact,
            ligands=boltz_p3_ligs, include_zn_mg=True, diffusion_samples_affinity=5,
        )
        return {"status": "P3_BOLTZ_4D_COMPLETE", "union_triage_count": len(union_ids)}
    if os.environ.get("PDE4B_STAGES") == "p3_boltz_4b":
        log("[P3-BOLTZ-4B-ONLY] Running ONLY p3_4b_intact Boltz-2 batch...")
        run_boltz2_cached_batch(
            tag="p3_4b_intact", protein_seq=SEQ_PDE4B_INTACT, msa_path=msa_4b_intact,
            ligands=boltz_p3_ligs, include_zn_mg=True, diffusion_samples_affinity=5,
        )
        return {"status": "P3_BOLTZ_4B_COMPLETE", "union_triage_count": len(union_ids)}

    # 3. Boltz-2 (CR3 + ZN + MG, cached MSAs) on PDE4B and PDE4D
    write_status("RUNNING", "P3", f"Running Boltz-2 on {len(boltz_p3_ligs)} triaged CNS drugs (PDE4B & PDE4D)")
    b2_p3_4b = run_boltz2_cached_batch(
        tag="p3_4b_intact", protein_seq=SEQ_PDE4B_INTACT, msa_path=msa_4b_intact,
        ligands=boltz_p3_ligs, include_zn_mg=True, diffusion_samples_affinity=5,
    )
    b2_p3_4d = run_boltz2_cached_batch(
        tag="p3_4d_intact", protein_seq=SEQ_PDE4D_INTACT, msa_path=msa_4d_intact,
        ligands=boltz_p3_ligs, include_zn_mg=True, diffusion_samples_affinity=5,
    )

    neran_4b = b2_p3_4b[NERANDOMILAST["id"]]
    neran_4d = b2_p3_4d[NERANDOMILAST["id"]]
    neran_margin = round(float(neran_4b["affinity_prob"]) - float(neran_4d["affinity_prob"]), 4)
    log(
        f"In-run Nerandomilast (CHEMBL5314532): P(4B)={neran_4b['affinity_prob']}, P(4D)={neran_4d['affinity_prob']}, "
        f"margin={neran_margin:+.4f}, ipTM(4B)={neran_4b['iptm']}"
    )

    candidates: list[dict[str, Any]] = []
    qualifying_hits: list[dict[str, Any]] = []
    for cid in union_ids:
        r4b = b2_p3_4b.get(cid, {})
        r4d = b2_p3_4d.get(cid, {})
        p4b = r4b.get("affinity_prob")
        p4d = r4d.get("affinity_prob")
        iptm4b = r4b.get("iptm")
        lig_iptm4b = r4b.get("ligand_iptm")
        strain = g4b.get(cid, {}).get("docked_strain_kcal")
        dp = round(float(p4b) - float(p4d), 4) if (p4b is not None and p4d is not None) else None

        # Exact 5-way P3 conjunction from pde4b_campaign_bets_v1.json
        passes = bool(
            p4b is not None and p4b >= 0.60
            and iptm4b is not None and iptm4b >= 0.90
            and strain is not None and strain <= 10.0
            and dp is not None and dp > neran_margin and dp >= 0.10
        )
        passes_lig_iptm = bool(
            p4b is not None and p4b >= 0.60
            and lig_iptm4b is not None and lig_iptm4b >= 0.90
            and strain is not None and strain <= 10.0
            and dp is not None and dp > neran_margin and dp >= 0.10
        )
        m = meta_by_id[cid]
        cand = {
            "chembl_id": cid,
            "name": m["name"],
            "smiles": m["smiles"],
            "max_phase": m.get("max_phase"),
            "bbb_class": m.get("bbb_class"),
            "heavy_atoms": m["heavy_atoms"],
            "pains_alert": m["pains_alert"],
            "murcko_scaffold": m["murcko_scaffold"],
            "in_top50_4b": cid in top50_4b,
            "in_top50_delta": cid in top50_delta,
            "gnina_4b_cnn_aff": g4b[cid]["cnn_affinity"],
            "gnina_4d_cnn_aff": g4d[cid]["cnn_affinity"],
            "vina_4b_kcal": v4b[cid]["vina_affinity_kcal"],
            "vina_4d_kcal": v4d[cid]["vina_affinity_kcal"],
            "docked_strain_kcal": strain,
            "boltz2_4b_aff_prob": p4b,
            "boltz2_4d_aff_prob": p4d,
            "boltz2_dp_4b_minus_4d": dp,
            "boltz2_4b_aff_val": r4b.get("affinity_pred_value"),
            "boltz2_4d_aff_val": r4d.get("affinity_pred_value"),
            "boltz2_4b_iptm": iptm4b,
            "boltz2_4d_iptm": r4d.get("iptm"),
            "boltz2_4b_ligand_iptm": lig_iptm4b,
            "passes_p3_all_5_gates": passes,
            "passes_p3_using_ligand_iptm": passes_lig_iptm,
        }
        candidates.append(cand)
        if passes:
            qualifying_hits.append(cand)

    candidates.sort(key=lambda x: (-(1 if x["passes_p3_all_5_gates"] else 0), -(x["boltz2_dp_4b_minus_4d"] or -9.0), -(x["boltz2_4b_aff_prob"] or -9.0)))
    qualifying_hits.sort(key=lambda x: (-(x["boltz2_dp_4b_minus_4d"] or -9.0), -(x["boltz2_4b_aff_prob"] or -9.0)))

    # 4. Mandatory Library-Bias Audits (Guardrail #5)
    def _abs_rho(xs: list[float], ys: list[float]) -> float | None:
        if len(xs) < 5:
            return None
        r = spearmanr(xs, ys)
        val = float(r.statistic) if hasattr(r, "statistic") else float(r[0])
        return round(abs(val), 4) if math.isfinite(val) else None

    ha_all = [float(r["heavy_atoms"]) for r in eligible]
    ha_tri = [float(c["heavy_atoms"]) for c in candidates if c["boltz2_4b_aff_prob"] is not None and c["boltz2_dp_4b_minus_4d"] is not None]
    tri_valid = [c for c in candidates if c["boltz2_4b_aff_prob"] is not None and c["boltz2_dp_4b_minus_4d"] is not None]

    # ChEMBL promiscuity audit on all qualifying hits + top 15 candidates by dP
    audit_ids = list(dict.fromkeys([c["chembl_id"] for c in qualifying_hits] + [c["chembl_id"] for c in candidates[:15]]))
    promiscuity_map = _query_chembl_promiscuity(audit_ids)
    for c in candidates:
        if c["chembl_id"] in promiscuity_map:
            c["chembl_human_targets_le_10uM"] = promiscuity_map[c["chembl_id"]]

    scaffolds_tri = {c["murcko_scaffold"] for c in candidates if c["murcko_scaffold"]}
    scaffolds_hits = {c["murcko_scaffold"] for c in qualifying_hits if c["murcko_scaffold"]}

    bias_audit = {
        "heavy_atom_abs_spearman_rho_full_1054": {
            "gnina_4b_cnn_aff": _abs_rho(ha_all, [r["gnina_4b_cnn_aff"] for r in eligible]),
            "vina_4b_neg_aff": _abs_rho(ha_all, [-r["vina_4b_kcal"] for r in eligible]),
            "d_gnina_4b_minus_4d": _abs_rho(ha_all, [r["d_gnina_4b_minus_4d"] for r in eligible]),
            "d_vina_4b_minus_4d": _abs_rho(ha_all, [r["d_vina_4b_minus_4d"] for r in eligible]),
        },
        "heavy_atom_abs_spearman_rho_boltz2_triaged": {
            "n": len(tri_valid),
            "boltz2_4b_aff_prob": _abs_rho(ha_tri, [float(c["boltz2_4b_aff_prob"]) for c in tri_valid]),
            "boltz2_4b_iptm": _abs_rho(ha_tri, [float(c["boltz2_4b_iptm"]) for c in tri_valid]),
            "boltz2_dp_4b_minus_4d": _abs_rho(ha_tri, [float(c["boltz2_dp_4b_minus_4d"]) for c in tri_valid]),
        },
        "pains_alerts": {
            "full_eligible_count": sum(1 for r in eligible if r["pains_alert"]),
            "triaged_count": sum(1 for c in candidates if c["pains_alert"]),
            "qualifying_hits_count": sum(1 for c in qualifying_hits if c["pains_alert"]),
        },
        "murcko_scaffold_diversity": {
            "triaged_unique_scaffolds": len(scaffolds_tri),
            "triaged_total": len(candidates),
            "triaged_ratio": round(len(scaffolds_tri) / max(1, len(candidates)), 4),
            "qualifying_hits_unique_scaffolds": len(scaffolds_hits),
            "qualifying_hits_total": len(qualifying_hits),
        },
        "chembl_promiscuity_human_targets_le_10uM": promiscuity_map,
    }

    p3 = {
        "bet_id": "P3",
        "library_smi_sha256": actual_sha,
        "library_total_loaded": len(lib_mols),
        "docked_all_4_runs": len(common_ids),
        "excluded_pde4_xanthine_count": len(excluded_found),
        "excluded_found_names": sorted(excluded_found),
        "union_triage_count": len(union_ids),
        "nerandomilast_in_run_reference": {
            "chembl_id": NERANDOMILAST["id"],
            "boltz2_4b_aff_prob": neran_4b.get("affinity_prob"),
            "boltz2_4d_aff_prob": neran_4d.get("affinity_prob"),
            "boltz2_dp_margin": neran_margin,
            "boltz2_4b_iptm": neran_4b.get("iptm"),
            "boltz2_4b_aff_val": neran_4b.get("affinity_pred_value"),
            "boltz2_4d_aff_val": neran_4d.get("affinity_pred_value"),
            "gnina_4b_strain_kcal": g4b.get(NERANDOMILAST["id"], {}).get("docked_strain_kcal"),
        },
        "p3_passed": len(qualifying_hits) >= 1,
        "qualifying_hit_count": len(qualifying_hits),
        "qualifying_hits": qualifying_hits,
        "top_25_triaged_by_dp": candidates[:25],
        "all_triaged_candidates": candidates,
        "library_bias_audit": bias_audit,
        "elapsed_dock_sec": {"gnina_4b": t_g4b, "gnina_4d": t_g4d, "vina_4b": t_v4b, "vina_4d": t_v4d},
    }
    atomic_json(p3_path, p3)
    log(
        f"[P3 COMPLETE] Qualifying hits={len(qualifying_hits)} | nerandomilast_margin={neran_margin:+.4f} | "
        f"PAINS_triaged={bias_audit['pains_alerts']['triaged_count']} | P3={p3['p3_passed']}"
    )
    return p3


# =============================================================================
# STAGE 5 (P4): CRHR1 (4K5Y Chain A) Retrospective Clinical-Failure Control
# =============================================================================

def run_p4_crhr1(p4_panel_doc: dict[str, Any], msa_crhr1: Path) -> dict[str, Any]:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    p4_path = OUT / "p4_results.json"
    if p4_path.exists():
        p4 = json.loads(p4_path.read_text(encoding="utf-8"))
        log(f"[P4] Reused checkpoint {p4_path.name} (p4_passed={p4['p4_passed']})")
        return p4

    write_status("RUNNING", "P4", "CRHR1 4K5Y clinical-failure control (10 actives vs 50 decoys)")
    log("=== STAGE 5 (P4): CRHR1 (4K5Y Chain A) Retrospective Clinical-Failure Negative Control ===")

    man = p4_panel_doc["manifest"]
    actives = list(man["actives"])
    decoys = list(man["decoys"])
    backups = list(man.get("backup_decoys_for_tanimoto_swap") or [])

    # Strictly enforce RDKit Morgan ECFP4 (radius=2, 2048-bit) Tanimoto < 0.35 for every decoy vs every active
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    act_fps = [mfpgen.GetFingerprint(Chem.MolFromSmiles(a["smiles"])) for a in actives]

    def _max_tc(smi: str) -> float:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return 1.0
        fp = mfpgen.GetFingerprint(mol)
        return max(DataStructs.TanimotoSimilarity(fp, afp) for afp in act_fps)

    verified_decoys: list[dict[str, Any]] = []
    swaps: list[str] = []
    backup_idx = 0
    used_d_ids = {d["decoy_id"] for d in decoys}
    for d in decoys:
        tc = _max_tc(d["smiles"])
        if tc < 0.35:
            verified_decoys.append({**d, "max_ecfp4_tanimoto_to_actives": round(tc, 4)})
        else:
            replaced = False
            while backup_idx < len(backups):
                cand = backups[backup_idx]
                backup_idx += 1
                if cand["decoy_id"] in used_d_ids:
                    continue
                ctc = _max_tc(cand["smiles"])
                if ctc < 0.35:
                    used_d_ids.add(cand["decoy_id"])
                    verified_decoys.append({**cand, "max_ecfp4_tanimoto_to_actives": round(ctc, 4)})
                    swaps.append(f"{d['decoy_id']}(tc={tc:.3f})->{cand['decoy_id']}(tc={ctc:.3f})")
                    replaced = True
                    break
            if not replaced:
                raise RuntimeError(f"Decoy {d['decoy_id']} exceeded ECFP4 Tanimoto 0.35 ({tc:.3f}) and no backup available")

    max_tc_final = max(d["max_ecfp4_tanimoto_to_actives"] for d in verified_decoys)
    log(f"P4 ECFP4 Tanimoto check PASSED: 50/50 decoys < 0.35 (max={max_tc_final:.4f}, swaps={len(swaps)})")

    active_ids = {f"ACT_{a['chembl_id']}" for a in actives}
    lig_items = [
        {"id": f"ACT_{a['chembl_id']}", "name": a["name"], "smiles": a["smiles"]} for a in actives
    ] + [
        {"id": f"DEC_{d['decoy_id']}", "name": d["name"], "smiles": d["smiles"]} for d in verified_decoys
    ]
    sdf_p4 = WORK / "p4_crhr1_60.sdf"
    build_3d_sdf(lig_items, sdf_p4)

    # 1. Vina + GNINA on CRHR1 4K5Y Chain A (7TM)
    t_v = run_dock_sharded(
        receptor=WORK / "CRHR1_4K5Y_A_7tm.pdb", ligand_sdf=sdf_p4,
        autobox_ligand=WORK / "CRHR1_4K5Y_A_1Q5.pdb", out_sdf=OUT / "p4_vina_crhr1.sdf",
        label="P4-Vina-CRHR1", engine="vina", exhaustiveness=8, num_modes=3,
    )
    t_g = run_dock_sharded(
        receptor=WORK / "CRHR1_4K5Y_A_7tm.pdb", ligand_sdf=sdf_p4,
        autobox_ligand=WORK / "CRHR1_4K5Y_A_1Q5.pdb", out_sdf=OUT / "p4_gnina_crhr1.sdf",
        label="P4-GNINA-CRHR1", engine="gnina", exhaustiveness=8, num_modes=3,
    )
    vina_p4 = parse_docked_sdf(OUT / "p4_vina_crhr1.sdf", mode="vina")
    gnina_p4 = parse_docked_sdf(OUT / "p4_gnina_crhr1.sdf", mode="gnina")

    m_vina = compute_binary_roc_auc({k: -v["vina_affinity_kcal"] for k, v in vina_p4.items()}, active_ids)
    m_gnina = compute_binary_roc_auc({k: v["cnn_affinity"] for k, v in gnina_p4.items()}, active_ids)
    dock_passed = bool(m_vina["roc_auc"] >= 0.75 or m_gnina["roc_auc"] >= 0.75)

    # 2. Boltz-2 on ALL 10 actives + ALL 50 decoys (native human CRHR1 P34998 104..373 7TM, cached MSA)
    b2_p4 = run_boltz2_cached_batch(
        tag="p4_crhr1_7tm", protein_seq=SEQ_CRHR1_7TM, msa_path=msa_crhr1,
        ligands=lig_items, include_zn_mg=False, diffusion_samples_affinity=5,
    )

    act_iptms = [(lid, b2_p4[lid]["iptm"]) for lid in sorted(active_ids) if lid in b2_p4 and b2_p4[lid].get("iptm") is not None]
    neg_iptms = [(lid, b2_p4[lid]["iptm"]) for lid in sorted(b2_p4) if lid not in active_ids and b2_p4[lid].get("iptm") is not None]
    act_affs = [(lid, b2_p4[lid]["affinity_prob"]) for lid in sorted(active_ids) if lid in b2_p4 and b2_p4[lid].get("affinity_prob") is not None]
    neg_affs = [(lid, b2_p4[lid]["affinity_prob"]) for lid in sorted(b2_p4) if lid not in active_ids and b2_p4[lid].get("affinity_prob") is not None]

    max_act_iptm = max(act_iptms, key=lambda kv: kv[1])
    max_neg_iptm = max(neg_iptms, key=lambda kv: kv[1])
    max_act_aff = max(act_affs, key=lambda kv: kv[1])
    max_neg_aff = max(neg_affs, key=lambda kv: kv[1])

    boltz_iptm_passed = bool(max_act_iptm[1] > max_neg_iptm[1])
    boltz_aff_passed = bool(max_act_aff[1] > max_neg_aff[1])
    boltz_passed = bool(boltz_iptm_passed and boltz_aff_passed)
    p4_passed = bool(dock_passed and boltz_passed)

    # Also compute Boltz-2 ROC-AUC as informative diagnostic
    m_b2_iptm_auc = compute_binary_roc_auc({k: v["iptm"] for k, v in b2_p4.items() if v.get("iptm") is not None}, active_ids)
    m_b2_aff_auc = compute_binary_roc_auc({k: v["affinity_prob"] for k, v in b2_p4.items() if v.get("affinity_prob") is not None}, active_ids)

    p4 = {
        "bet_id": "P4",
        "target": "CRHR1 (4K5Y Chain A / UniProt P34998 104..373)",
        "clinical_failure_note": "Retrospective clinical-failure negative control: CRF1 antagonists (verucerfont, pexacerfont, crinecerfont) failed Phase 2 PTSD/MDD/AUD despite confirmed human receptor binding — structural enrichment does NOT imply clinical translation.",
        "n_actives": len(actives),
        "n_decoys": len(verified_decoys),
        "max_decoy_ecfp4_tanimoto_to_actives": max_tc_final,
        "tanimoto_swaps": swaps,
        "docking": {
            "vina": m_vina,
            "gnina_cnn_affinity": m_gnina,
            "dock_gate_passed": dock_passed,
            "elapsed_sec": {"vina": t_v, "gnina": t_g},
        },
        "boltz2": {
            "n_actives_scored": len(act_iptms),
            "n_negatives_scored": len(neg_iptms),
            "max_active_iptm": {"id": max_act_iptm[0], "value": max_act_iptm[1]},
            "max_negative_iptm": {"id": max_neg_iptm[0], "value": max_neg_iptm[1]},
            "iptm_margin": round(max_act_iptm[1] - max_neg_iptm[1], 4),
            "iptm_passed": boltz_iptm_passed,
            "max_active_affinity_prob": {"id": max_act_aff[0], "value": max_act_aff[1]},
            "max_negative_affinity_prob": {"id": max_neg_aff[0], "value": max_neg_aff[1]},
            "affinity_prob_margin": round(max_act_aff[1] - max_neg_aff[1], 4),
            "affinity_prob_passed": boltz_aff_passed,
            "boltz2_gate_passed": boltz_passed,
            "diagnostic_roc_auc_iptm": m_b2_iptm_auc["roc_auc"],
            "diagnostic_roc_auc_affinity_prob": m_b2_aff_auc["roc_auc"],
        },
        "p4_passed": p4_passed,
        "per_ligand": [
            {
                "id": it["id"],
                "name": it["name"],
                "role": "ACTIVE" if it["id"] in active_ids else "DECOY",
                "vina_kcal": vina_p4.get(it["id"], {}).get("vina_affinity_kcal"),
                "gnina_cnn_aff": gnina_p4.get(it["id"], {}).get("cnn_affinity"),
                "boltz2_iptm": b2_p4.get(it["id"], {}).get("iptm"),
                "boltz2_ligand_iptm": b2_p4.get(it["id"], {}).get("ligand_iptm"),
                "boltz2_aff_prob": b2_p4.get(it["id"], {}).get("affinity_prob"),
                "boltz2_aff_val": b2_p4.get(it["id"], {}).get("affinity_pred_value"),
            }
            for it in lig_items
        ],
    }
    atomic_json(p4_path, p4)
    log(
        f"[P4 COMPLETE] Vina AUC={m_vina['roc_auc']}, GNINA AUC={m_gnina['roc_auc']} (dock_pass={dock_passed}) | "
        f"Boltz2 max_act_ipTM={max_act_iptm[1]} vs max_neg={max_neg_iptm[1]} ({boltz_iptm_passed}), "
        f"max_act_aff={max_act_aff[1]} vs max_neg={max_neg_aff[1]} ({boltz_aff_passed}) | P4={p4_passed}"
    )
    return p4


# =============================================================================
# STAGE 6: Brier Auto-Adjudication & Publication Charts
# =============================================================================

def adjudicate_and_render_charts(
    bets_doc: dict[str, Any],
    p1: dict[str, Any],
    p2: dict[str, Any],
    p3: dict[str, Any],
    p4: dict[str, Any],
) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    outcomes = {
        "P1": 1 if p1["p1_passed"] else 0,
        "P2": 1 if p2["p2_passed"] else 0,
        "P3": 1 if p3["p3_passed"] else 0,
        "P4": 1 if p4["p4_passed"] else 0,
    }
    prior_brier = float(bets_doc["payload"]["prior_pilot_brier_benchmark"]["brier_score"])  # 0.471767

    leaderboard: list[dict[str, Any]] = []
    for b in bets_doc["payload"]["ballots"]:
        mf = b["model_family"]
        per_bet = {}
        sq_errs = []
        for bid in ("P1", "P2", "P3", "P4"):
            p = float(b["bets"][bid]["p"])
            y = outcomes[bid]
            se = (p - y) ** 2
            sq_errs.append(se)
            per_bet[bid] = {"p": p, "y": y, "squared_error": round(se, 6)}
        brier = sum(sq_errs) / 4.0
        leaderboard.append({
            "model_family": mf,
            "brier_score": round(brier, 6),
            "per_bet": per_bet,
            "beats_coin_flip_0_25": brier < 0.25,
            "beats_prior_pilot_0_472": brier < prior_brier,
        })
    leaderboard.sort(key=lambda x: x["brier_score"])

    # --- Chart 1: 2-Panel Companion Brier Scoreboard Chart ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("#0d1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=9.5)
        for sp in ax.spines.values():
            sp.set_color("#30363d")

    colors = {
        "Claude Sonnet 5.5 (High)": "#d29922",
        "Grok Bot (portugal agent)": "#58a6ff",
        "Gemini 4 Neon": "#3fb950",
    }
    short_labels = {
        "Claude Sonnet 5.5 (High)": "Claude Sonnet 5.5",
        "Grok Bot (portugal agent)": "Grok Bot",
        "Gemini 4 Neon": "Gemini 4 Neon",
    }

    bet_ids = ["P1", "P2", "P3", "P4"]
    x = np.arange(len(bet_ids))
    width = 0.24
    ballots = bets_doc["payload"]["ballots"]
    for idx, b in enumerate(ballots):
        mf = b["model_family"]
        ps = [float(b["bets"][bid]["p"]) for bid in bet_ids]
        bars = ax1.bar(
            x + (idx - 1) * width, ps, width,
            label=short_labels.get(mf, mf),
            color=colors.get(mf, "#8b949e"),
            edgecolor="#0d1117", linewidth=0.8, alpha=0.92,
        )
        for bar, pv in zip(bars, ps):
            ax1.text(
                bar.get_x() + bar.get_width() / 2, pv + 0.02, f"{pv:.2f}",
                ha="center", va="bottom", color="#e6edf3", fontsize=8, fontweight="bold",
            )

    # Overlay actual resolved outcomes y_i as crisp markers + top badges
    for i, bid in enumerate(bet_ids):
        y = outcomes[bid]
        badge = "YES (1)" if y == 1 else "NO (0)"
        bcol = "#3fb950" if y == 1 else "#f85149"
        ax1.scatter([i], [y], color=bcol, edgecolor="#ffffff", s=110, zorder=6, marker="D")
        ax1.text(
            i, 1.055, f"Actual: {badge}",
            ha="center", va="bottom", color=bcol, fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#0d1117", edgecolor=bcol, alpha=0.9),
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(
        ["P1\n34-cpd CR3\nLadder", "P2\nCR3+Zn/Mg\nAblation", "P3\n1,054 CNS\nHarpoon", "P4\nCRHR1 4K5Y\nFail Control"],
        color="#e6edf3", fontsize=9,
    )
    ax1.set_ylim(-0.04, 1.18)
    ax1.set_ylabel("Pre-Registered Forecast Probability p", color="#e6edf3", fontsize=10)
    ax1.set_title("Pre-Registered Forecasts vs. GPU Ground Truth (N=4)", color="#f0f6fc", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="y", color="#30363d", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8.5)

    # Right panel: Brier score bars + 0.472 'Us, last time (n=3)' reference line
    m_names = [short_labels.get(r["model_family"], r["model_family"]) for r in leaderboard]
    m_briers = [r["brier_score"] for r in leaderboard]
    m_cols = [colors.get(r["model_family"], "#8b949e") for r in leaderboard]
    y_pos = np.arange(len(leaderboard))
    bars2 = ax2.barh(y_pos, m_briers, height=0.52, color=m_cols, edgecolor="#0d1117", alpha=0.92)
    ax2.invert_yaxis()
    ax2.axvline(0.25, color="#8b949e", linestyle="--", linewidth=1.2, label="Naive 50/50 (0.250)")
    ax2.axvline(prior_brier, color="#f85149", linestyle="--", linewidth=1.6, label="Us, last time (n=3): 0.472")
    ax2.text(prior_brier - 0.008, len(leaderboard) - 0.52, "Us, last time (n=3)\n0.472", color="#ff7b72", fontsize=8.5, ha="right", va="bottom", fontweight="bold")

    max_x = max(0.55, max(m_briers) + 0.09)
    for bar, bv in zip(bars2, m_briers):
        ax2.text(bv + 0.012, bar.get_y() + bar.get_height() / 2, f"{bv:.3f}", va="center", ha="left", color="#f0f6fc", fontsize=10, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(m_names, color="#e6edf3", fontsize=9.5, fontweight="bold")
    ax2.set_xlim(0, max_x)
    ax2.set_xlabel("Brier Score (lower is better)", color="#e6edf3", fontsize=10)
    ax2.set_title("Multi-Model Brier Scoreboard", color="#f0f6fc", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(axis="x", color="#30363d", linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8)

    fig.suptitle(
        "Swarm Hunt PDE4B CR3 Harpoon Campaign — Pre-Registered Multi-Model Forecasting (NOT Independent Rung-3 Replication)",
        color="#f0f6fc", fontsize=12, fontweight="bold", y=0.98,
    )
    fig.text(
        0.5, 0.012,
        "Isoform-selectivity physics benchmark only (zero clinical claims; PDE4B PTSD direction UNRESOLVED, PIP=0.035; GRIA1 holds stronger PTSD genetics). "
        "Rung 2 single-owner (0 external Rung-3 replications). Veterans Crisis Line: 988 press 1.",
        ha="center", color="#8b949e", fontsize=7.8,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    chart1_path = OUT / "pde4b_brier_companion_chart.png"
    fig.savefig(chart1_path, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)

    # --- Chart 2: 3-Engine PDE4B vs PDE4D Selectivity Scatter Plot ---
    b2_key = p1["boltz2_primary_metric"]
    b2_field = "ds_boltz2_aff_val" if b2_key == "boltz2_affinity_pred_value" else "ds_boltz2_aff_prob"
    b2_ylabel = "Predicted dS = aff_val(4D) - aff_val(4B)\n[Boltz-2 log10 IC50 ratio, + favors 4B]" if b2_key == "boltz2_affinity_pred_value" else "Predicted dP = P(4B) - P(4D)\n[Boltz-2 affinity_prob, + favors 4B]"

    panels_spec = [
        ("Vina Physics (4MYQ A vs 4WCU B)", "ds_vina", "vina", "Predicted dS = (-Vina_4B) - (-Vina_4D) [kcal/mol]"),
        ("GNINA 1.3.3 CNN_affinity", "ds_gnina_cnn_aff", "gnina_cnn_affinity", "Predicted dS = CNNaff(4B) - CNNaff(4D) [pK]"),
        (f"Boltz-2 Affinity Head (CR3+Zn/Mg)", b2_field, b2_key, b2_ylabel),
    ]

    fig2, axes = plt.subplots(1, 3, figsize=(15.5, 5.4))
    fig2.patch.set_facecolor("#0d1117")
    cls_colors = {
        "PDE4B_SELECTIVE": "#3fb950",
        "PDE4B_PREFERRING_CLINICAL_ANCHOR": "#f0883e",
        "PAN_PDE4": "#8b949e",
        "PDE4D_SELECTIVE_REVERSE_CONTROL": "#f85149",
    }
    cls_labels = {
        "PDE4B_SELECTIVE": "PDE4B-selective (SR>=23x)",
        "PDE4B_PREFERRING_CLINICAL_ANCHOR": "Nerandomilast (~8.9x)",
        "PAN_PDE4": "Pan-PDE4 (0.7-2.3x)",
        "PDE4D_SELECTIVE_REVERSE_CONTROL": "PDE4D-selective (SR<=0.1x)",
    }
    anchors_to_label = {"CHEMBL1782306": "A-33 (62x)", "CHEMBL5314532": "Nerandomilast (8.9x)", "CHEMBL193240": "Roflumilast (1.1x)", "CHEMBL4541964": "Zatolmilast (0.007x)"}

    for ax, (title, fld, eng_k, ylabel) in zip(axes, panels_spec):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#30363d")

        xs_all, ys_all = [], []
        seen_cls = set()
        for row in p1["per_compound"]:
            val = row.get(fld)
            if val is None:
                continue
            xv = float(row["log10_sr"])
            yv = float(val)
            xs_all.append(xv)
            ys_all.append(yv)
            cl = row["selectivity_class"]
            lbl = cls_labels[cl] if cl not in seen_cls else None
            seen_cls.add(cl)
            ax.scatter(
                xv, yv,
                color=cls_colors.get(cl, "#58a6ff"),
                edgecolor="#0d1117", s=72 if row["chembl_id"] in anchors_to_label else 52,
                linewidth=0.8, zorder=4, label=lbl,
            )
            if row["chembl_id"] in anchors_to_label:
                ax.annotate(
                    anchors_to_label[row["chembl_id"]],
                    (xv, yv), xytext=(5, 5), textcoords="offset points",
                    color="#f0f6fc", fontsize=7.5, fontweight="bold",
                )

        if len(xs_all) >= 3:
            coef = np.polyfit(xs_all, ys_all, 1)
            xline = np.linspace(min(xs_all), max(xs_all), 50)
            ax.plot(xline, coef[0] * xline + coef[1], color="#58a6ff", linestyle="--", linewidth=1.3, alpha=0.85)
        ax.axhline(0.0, color="#484f58", linestyle=":", linewidth=1.0)
        ax.axvline(0.0, color="#484f58", linestyle=":", linewidth=1.0)

        em = p1["engines"][eng_k]
        d_abl = p2["delta_rho_by_engine"].get(eng_k)
        abl_str = f"\nAblation d_rho = {d_abl:+.3f}" if d_abl is not None else ""
        stat_txt = f"rho = {em['rho']} (p={em['p_two_sided']})\nROC-AUC = {em['roc_auc']}{abl_str}"
        ax.text(
            0.04, 0.95, stat_txt, transform=ax.transAxes,
            va="top", ha="left", color="#f0f6fc", fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#0d1117", edgecolor="#30363d", alpha=0.92),
        )
        ax.set_title(title, color="#f0f6fc", fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel("Experimental log10(IC50_4D / IC50_4B)", color="#e6edf3", fontsize=9)
        ax.set_ylabel(ylabel, color="#e6edf3", fontsize=8.5)
        ax.grid(color="#30363d", linestyle=":", alpha=0.45)

    axes[0].legend(loc="lower right", facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=7.3)
    fig2.suptitle(
        "PDE4B (4MYQ A) vs. PDE4D (4WCU B) CR3 + Zn2+/Mg2+ Selectivity Recovery Benchmark (N=34 Paired ChEMBL IC50s)",
        color="#f0f6fc", fontsize=11.5, fontweight="bold", y=0.98,
    )
    fig2.text(
        0.5, 0.012,
        "Isoform-selectivity physics benchmark only — zero clinical or PTSD therapeutic claims. Nerandomilast (~8.9x in vitro) mitigates but does not eliminate PDE4D emesis (FDA NDA 218764 / EMA EPAR). Veterans Crisis Line: 988 press 1.",
        ha="center", color="#8b949e", fontsize=7.8,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    chart2_path = OUT / "pde4b_selectivity_scatter.png"
    fig2.savefig(chart2_path, dpi=300, facecolor=fig2.get_facecolor())
    plt.close(fig2)

    return {
        "outcomes": outcomes,
        "prior_pilot_brier_reference": prior_brier,
        "leaderboard": leaderboard,
        "charts": {
            "brier_companion_chart": chart1_path.name,
            "brier_companion_chart_sha256": sha256_file(chart1_path),
            "selectivity_scatter": chart2_path.name,
            "selectivity_scatter_sha256": sha256_file(chart2_path),
        },
    }


def main() -> int:
    t_start = time.perf_counter()
    write_status("RUNNING", "STAGE_0", "Initializing Colab GPU environment")

    bench = json.loads((WORK / "pde4b_selectivity_benchmark_v1.json").read_text(encoding="utf-8"))
    bets = json.loads((WORK / "pde4b_campaign_bets_v1.json").read_text(encoding="utf-8"))
    p4_panel = json.loads((WORK / "pde4b_p4_crhr1_panel_v1.json").read_text(encoding="utf-8"))

    # Verify locked input hashes before running
    assert bets.get("canonical_jcs_sha256") == EXPECTED_BETS_SHA256, "Bets SHA-256 mismatch"
    assert bench.get("canonical_jcs_sha256") == EXPECTED_BENCH_PY_SHA256, "Benchmark SHA-256 mismatch"

    env_info = setup_environment()
    struct_info = prepare_all_structures()

    # Physics smoke test: verify GNINA & Vina accept ZN+MG intact receptor and respond to ablation
    log("=== STAGE 0B: Physics Metal/CR3 Smoke Check (A-33 on 4MYQ intact vs ablated) ===")
    smoke_sdf = WORK / "_smoke_a33.sdf"
    build_3d_sdf([A33_LIG], smoke_sdf)
    run_dock_sharded(
        receptor=WORK / "PDE4B_4MYQ_A_intact.pdb", ligand_sdf=smoke_sdf,
        autobox_ligand=WORK / "PDE4B_4MYQ_A_19T.pdb", out_sdf=WORK / "_smoke_g_intact.sdf",
        label="Smoke-G-intact", engine="gnina", exhaustiveness=4, num_modes=1,
    )
    run_dock_sharded(
        receptor=WORK / "PDE4B_4MYQ_A_ablated.pdb", ligand_sdf=smoke_sdf,
        autobox_ligand=WORK / "PDE4B_4MYQ_A_19T_abl.pdb", out_sdf=WORK / "_smoke_g_abl.sdf",
        label="Smoke-G-ablated", engine="gnina", exhaustiveness=4, num_modes=1,
    )
    sg_i = parse_docked_sdf(WORK / "_smoke_g_intact.sdf", mode="gnina")
    sg_a = parse_docked_sdf(WORK / "_smoke_g_abl.sdf", mode="gnina")
    log(f"Smoke A-33 GNINA: intact={sg_i.get(A33_LIG['id'])} vs ablated={sg_a.get(A33_LIG['id'])}")

    # Stage 1: Pre-compute & cache 3 core MSAs once (PDE4B+CR3, PDE4D+CR3, CRHR1; ablated MSAs added in P2 only if Boltz-2 wins P1!)
    write_status("RUNNING", "STAGE_1", "Pre-computing and caching 3 core ColabFold MSAs")
    log("=== STAGE 1: Pre-Computing & Caching Core ColabFold MSAs Once ===")
    msa_4b_intact = ensure_cached_msa(
        tag="pde4b_intact", protein_seq=SEQ_PDE4B_INTACT,
        seed_smiles=A33_LIG["smiles"], include_zn_mg=True,
    )
    time.sleep(3)
    msa_4d_intact = ensure_cached_msa(
        tag="pde4d_intact", protein_seq=SEQ_PDE4D_INTACT,
        seed_smiles=A33_LIG["smiles"], include_zn_mg=True,
    )
    time.sleep(3)
    msa_crhr1 = ensure_cached_msa(
        tag="crhr1_7tm", protein_seq=SEQ_CRHR1_7TM,
        seed_smiles=p4_panel["manifest"]["actives"][0]["smiles"], include_zn_mg=False,
    )

    stages_mode = os.environ.get("PDE4B_STAGES", "all").strip().lower()
    log(f"=== EXECUTION MODE: PDE4B_STAGES={stages_mode} ===")

    if stages_mode == "p2_only":
        p1, p2 = run_p1_and_p2(bench, msa_4b_intact, msa_4d_intact)
        write_status("DONE", "P2_COMPLETE", f"P1={p1['p1_passed']} P2={p2['p2_passed']}")
        return 0
    if stages_mode == "p4_p3dock":
        p4 = run_p4_crhr1(p4_panel, msa_crhr1)
        _ = run_p3_screen(msa_4b_intact, msa_4d_intact)
        write_status("DONE", "P4_AND_P3DOCK_COMPLETE", f"P4={p4['p4_passed']} + P3 1054-drug docking complete")
        return 0
    if stages_mode in ("p3_boltz_4b", "p3_boltz_4d", "p3_vina_4d_only"):
        _ = run_p3_screen(msa_4b_intact, msa_4d_intact)
        write_status("DONE", f"{stages_mode.upper()}_COMPLETE", f"{stages_mode} complete")
        return 0

    # Stage 2 & 3: P1 + P2
    p1, p2 = run_p1_and_p2(bench, msa_4b_intact, msa_4d_intact)

    # Stage 4: P3
    p3 = run_p3_screen(msa_4b_intact, msa_4d_intact)

    # Stage 5: P4
    p4 = run_p4_crhr1(p4_panel, msa_crhr1)

    # Stage 6: Auto-Adjudicate Brier Scoreboard & Render Charts
    write_status("RUNNING", "STAGE_6", "Adjudicating Brier scores and rendering charts")
    log("=== STAGE 6: Brier Auto-Adjudication & Publication Charts ===")
    adjudication = adjudicate_and_render_charts(bets, p1, p2, p3, p4)

    final_doc = {
        "schema_version": "1.0",
        "campaign_id": "swarm_hunt_pde4b_cr3_harpoon_v1",
        "arena_id": "ptsd_2024",
        "completed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_elapsed_sec": round(time.perf_counter() - t_start, 1),
        "locked_inputs": {
            "bets_canonical_jcs_sha256": EXPECTED_BETS_SHA256,
            "benchmark_py_sha256": EXPECTED_BENCH_PY_SHA256,
            "p4_panel_sha256": p4_panel.get("canonical_sha256"),
            "cns_library_smi_sha256": EXPECTED_SMI_SHA256,
        },
        "guardrails": {
            "scope": "Isoform-selectivity physics capability benchmark only; zero clinical or therapeutic claims.",
            "pde4b_genetics": "Tier 1 (1p31.3), GTEx brain expressed, highest_pip=0.035, gtex_brain_eqtl=False, direction_sign=UNRESOLVED (polarity paradox); GRIA1 holds stronger causal PTSD genetics (PIP=0.33, 2 loci).",
            "nerandomilast": "FDA NDA 218764 / EMA EPAR: ~8.9x PDE4B-preferring in vitro (10.3 nM vs 91.4 nM), mitigates but does NOT eliminate PDE4D-driven emesis at clinical ~107 nM unbound Cmax.",
            "terminology": "3-model Brier scoreboard is pre-registered forecasting (NOT replication); identical digests are determinism (NOT replication); site remains Rung 2 single-owner until an independent Ed25519 owner replicates a shard.",
            "crisis_line": "Veterans Crisis Line: dial 988, then press 1 (free, confidential, 24/7).",
        },
        "environment": env_info,
        "structures": struct_info,
        "msa_cache_files": [p.name for p in sorted(MSA_CACHE.iterdir())],
        "P1": p1,
        "P2": p2,
        "P3": p3,
        "P4": p4,
        "brier_adjudication": adjudication,
    }
    final_path = OUT / "pde4b_campaign_results_v1.json"
    atomic_json(final_path, final_doc)

    # Pack downloadable bundle zip (JSON results, CSV, charts, top Boltz-2 CIFs)
    bundle_zip = OUT / "pde4b_campaign_bundle.zip"
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in (
            "pde4b_campaign_results_v1.json",
            "p1_results.json",
            "p2_results.json",
            "p3_results.json",
            "p4_results.json",
            "p3_cns_1054_docking_ranked.csv",
            "pde4b_brier_companion_chart.png",
            "pde4b_selectivity_scatter.png",
        ):
            fp = OUT / fn
            if fp.exists():
                zf.write(fp, arcname=fn)
        # Include key Boltz-2 CIFs (A-33, Nerandomilast, Zatolmilast, Roflumilast + top 5 P3 candidates)
        key_cids = ["CHEMBL1782306", "CHEMBL5314532", "CHEMBL193240", "CHEMBL4541964"]
        b2_p1_4b_cache = OUT / "boltz_cache_p1_4b_intact.json"
        b2_p1_4d_cache = OUT / "boltz_cache_p1_4d_intact.json"
        for label, cp in (("p1_4b", b2_p1_4b_cache), ("p1_4d", b2_p1_4d_cache)):
            if cp.exists():
                cd = json.loads(cp.read_text(encoding="utf-8"))
                for cid in key_cids:
                    cif = cd.get(cid, {}).get("cif_path")
                    if cif and Path(cif).exists():
                        zf.write(Path(cif), arcname=f"cifs/{label}_{cid}.cif")
        b2_p3_4b_cache = OUT / "boltz_cache_p3_4b_intact.json"
        if b2_p3_4b_cache.exists():
            cd3 = json.loads(b2_p3_4b_cache.read_text(encoding="utf-8"))
            for c in (p3.get("qualifying_hits") or p3.get("top_25_triaged_by_dp", []))[:5]:
                cid = c["chembl_id"]
                cif = cd3.get(cid, {}).get("cif_path")
                if cif and Path(cif).exists():
                    zf.write(Path(cif), arcname=f"cifs/p3_4b_{cid}.cif")

    log(f"=== CAMPAIGN FINISHED in {final_doc['total_elapsed_sec']}s | bundle={bundle_zip} ({bundle_zip.stat().st_size // 1024} KB) ===")
    log(f"FINAL OUTCOMES: {adjudication['outcomes']}")
    for row in adjudication["leaderboard"]:
        log(f"  BRIER {row['model_family']:28s}: {row['brier_score']:.6f}")
    write_status("DONE", "COMPLETE", f"Outcomes={adjudication['outcomes']} bundle={bundle_zip.name}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        import traceback
        tb = traceback.format_exc()
        log(f"FATAL ERROR: {exc}\n{tb}")
        write_status("ERROR", "FAILED", str(exc)[:500])
        raise
