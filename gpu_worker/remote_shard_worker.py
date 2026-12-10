"""Remote Google Colab CUDA GPU Blinded-Shard Worker (E2E Verification).

Receives ONLY a public blinded GPU shard JSON (opaque SHxx_L001.. ligands + receptor_spec,
ZERO control/decoy labels or broker secrets), runs real GNINA v1.3.3 CUDA GPU docking,
and outputs CNNaffinity / CNNscore / Vina scores keyed strictly by opaque_id.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WORK = Path("/content/shard_work")
OUT = Path("/content/shard_out")
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

GNINA_ENV: dict[str, str] = dict(os.environ)
SDF_TAG_RE = re.compile(r"^>\s+<([^>]+)>")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC] {msg}", flush=True)


def write_status(state: str, detail: str = "", extra: dict[str, Any] | None = None) -> None:
    payload: dict[str, Any] = {"state": state, "detail": detail, "updated_at_utc": utc_now()}
    if extra:
        payload.update(extra)
    (OUT / "status.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_cmd(cmd: list[str], *, env: dict[str, str] | None = None, timeout: int = 600) -> subprocess.CompletedProcess:
    log(f"$ {' '.join(cmd)}")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        log(f"STDOUT tail:\n{proc.stdout[-1500:]}")
        log(f"STDERR tail:\n{proc.stderr[-1500:]}")
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc


def download_file(url: str, dest: Path, *, timeout: int = 300) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "swarm-hunt-colab-shard-e2e/0.1"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as fh:
        shutil.copyfileobj(resp, fh, length=2 * 1024 * 1024)
    tmp.replace(dest)
    return dest


def check_live_funnel(base_url: str) -> dict[str, Any]:
    out: dict[str, Any] = {"base_url": base_url}
    for key, path in (("health", "/api/v1/health"), ("gpu_schema", "/api/v1/schema/GPU_SHARD")):
        url = base_url.rstrip("/") + path
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "swarm-hunt-colab-e2e/0.1"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                out[key] = {
                    "http_status": resp.status,
                    "ok": data.get("ok"),
                    "arena_id": data.get("arena_id"),
                    "scoring_metric": data.get("scoring_metric"),
                    "verified_submissions": data.get("verified_submissions"),
                }
        except Exception as exc:
            out[key] = {"error": str(exc)}
    log(f"Live Funnel HTTPS check from Colab: {json.dumps(out)}")
    return out


def setup_gnina_and_rdkit() -> dict[str, Any]:
    global GNINA_ENV
    write_status("SETUP", "Checking GPU and installing RDKit + CUDA 12 libs + GNINA v1.3.3")
    gpu_info = run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]).stdout.strip()
    log(f"GPU: {gpu_info}")

    if subprocess.run([sys.executable, "-c", "import rdkit"], capture_output=True).returncode != 0:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "--prefer-binary", "rdkit"], timeout=240)

    cu12_dir = Path("/content/cu12_libs")
    cu12_dir.mkdir(parents=True, exist_ok=True)
    if not list(cu12_dir.glob("nvidia/cuda_runtime/lib/libcudart.so.12*")):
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
    ld_dirs = [str(d) for d in sorted(cu12_dir.glob("nvidia/*/lib")) if d.is_dir()]
    ld_dirs.extend(str(d) for d in sorted(Path("/usr/local").glob("cuda-12*/lib64")) if d.is_dir())
    if os.environ.get("LD_LIBRARY_PATH"):
        ld_dirs.append(os.environ["LD_LIBRARY_PATH"])
    GNINA_ENV = dict(os.environ)
    GNINA_ENV["LD_LIBRARY_PATH"] = ":".join(ld_dirs)

    gnina_bin = Path("/usr/local/bin/gnina")
    gnina_ver = ""
    candidates = [
        ("v1.3.3", "https://github.com/gnina/gnina/releases/download/v1.3.3/gnina.cuda12.8.static"),
        ("v1.3.2-cu128", "https://github.com/gnina/gnina/releases/download/v1.3.2/gnina.1.3.2.cuda12.8"),
        ("v1.3.2", "https://github.com/gnina/gnina/releases/download/v1.3.2/gnina.1.3.2"),
    ]
    for tag, url in candidates:
        tmp_bin = WORK / f"gnina_{tag}"
        try:
            log(f"Downloading GNINA {tag}...")
            download_file(url, tmp_bin, timeout=240)
            tmp_bin.chmod(0o755)
            shutil.copy2(tmp_bin, gnina_bin)
            gnina_bin.chmod(0o755)
            res = subprocess.run([str(gnina_bin), "--version"], env=GNINA_ENV, capture_output=True, text=True, timeout=30)
            if res.returncode == 0:
                gnina_ver = f"{(res.stdout + ' ' + res.stderr).strip().splitlines()[0]} ({tag})"
                log(f"GNINA ready: {gnina_ver}")
                break
            log(f"GNINA {tag} --version rc={res.returncode}: {res.stderr[:250]}")
        except Exception as exc:
            log(f"GNINA {tag} failed: {exc}")
    if not gnina_ver:
        raise RuntimeError("Could not initialize GNINA CUDA binary on Colab")

    rdkit_ver = run_cmd([sys.executable, "-c", "import rdkit; print(rdkit.__version__)"]).stdout.strip()
    return {"gpu": gpu_info, "gnina_version": gnina_ver, "rdkit_version": rdkit_ver}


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
    i = 0
    n = len(lines)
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
    i_x = idx.get("_atom_site.Cartn_x", 10)
    i_y = idx.get("_atom_site.Cartn_y", 11)
    i_z = idx.get("_atom_site.Cartn_z", 12)
    i_occ = idx.get("_atom_site.occupancy")
    i_bfac = idx.get("_atom_site.B_iso_or_equiv")
    i_mod = idx.get("_atom_site.pdbx_PDB_model_num")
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


def _prep_one(item: tuple[str, str]) -> tuple[str, str | None]:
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


def parse_gnina_sdf(sdf_path: Path) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    details: dict[str, dict[str, float]] = {}
    for rec in sdf_path.read_text(encoding="utf-8", errors="replace").split("$$$$"):
        lines = [ln.strip() for ln in rec.splitlines() if ln.strip()]
        if not lines:
            continue
        title = lines[0]
        props: dict[str, float] = {}
        for idx, ln in enumerate(lines):
            m = SDF_TAG_RE.match(ln)
            if m and idx + 1 < len(lines):
                tag = m.group(1).strip()
                if tag in ("CNNaffinity", "CNNscore", "minimizedAffinity"):
                    try:
                        props[tag] = float(lines[idx + 1])
                    except ValueError:
                        pass
        if not props:
            continue
        prev = details.get(title)
        rank_key = props.get("CNNaffinity", props.get("CNNscore", -props.get("minimizedAffinity", 0.0) / 12.0))
        prev_key = prev.get("cnn_affinity", prev.get("cnn_score", float("-inf"))) if prev else float("-inf")
        if prev is None or rank_key > prev_key:
            details[title] = {
                k: round(v, 4)
                for k, v in (
                    ("cnn_affinity", props.get("CNNaffinity")),
                    ("cnn_score", props.get("CNNscore")),
                    ("vina_affinity_kcal", props.get("minimizedAffinity")),
                )
                if v is not None
            }
    scores = {
        t: round(float(d.get("cnn_affinity", d.get("cnn_score", 0.0))), 4)
        for t, d in details.items()
    }
    return scores, details


def main() -> None:
    t_start = time.perf_counter()
    try:
        shard = json.loads((WORK / "blinded_shard.json").read_text(encoding="utf-8"))
        base_url = str(shard.get("_funnel_base_url") or "https://desktop-63cv2q0.tailec5389.ts.net:8443")
        funnel_check = check_live_funnel(base_url)
        env_info = setup_gnina_and_rdkit()

        rspec = shard["receptor_spec"]
        pdb_id = str(rspec["preferred_pdb_id"]).upper()
        chain_id = str(rspec["preferred_chain"])
        lig_res = str(rspec["autobox_ligand_resname"])
        autobox_add = int(rspec.get("autobox_add_angstrom", 4))

        write_status("PREP_RECEPTOR", f"Downloading RCSB {pdb_id}.cif and building 3D blinded SDF")
        cif_path = download_file(f"https://files.rcsb.org/download/{pdb_id}.cif", WORK / f"{pdb_id}.cif")
        rec_pdb = WORK / f"{pdb_id}_{chain_id}_rec.pdb"
        lig_pdb = WORK / f"{pdb_id}_{lig_res}_box.pdb"
        ext_info = extract_from_mmcif(cif_path, chain_id=chain_id, ligand_resname=lig_res, receptor_out=rec_pdb, ligand_out=lig_pdb)
        log(f"Extracted {pdb_id} chain {chain_id} + {lig_res}: {ext_info}")

        blinded = shard["blinded_ligands"]
        lig_sdf = WORK / "blinded_ligands_3d.sdf"
        t_prep = time.perf_counter()
        ok_cnt = 0
        failed_ids: list[str] = []
        with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
            with lig_sdf.open("w", encoding="utf-8") as fh:
                for oid, blk in pool.map(_prep_one, [(x["opaque_id"], x["smiles"]) for x in blinded]):
                    if blk:
                        fh.write(blk)
                        ok_cnt += 1
                    else:
                        failed_ids.append(oid)
        log(f"3D ETKDGv3+MMFF94s prepped {ok_cnt}/{len(blinded)} blinded ligands in {time.perf_counter() - t_prep:.1f}s (failed={failed_ids})")

        write_status("DOCKING", f"Running GNINA v1.3.3 CUDA GPU docking on {ok_cnt} blinded ligands")
        out_sdf = OUT / "gnina_out.sdf"
        t_dock = time.perf_counter()
        cmd = [
            "/usr/local/bin/gnina",
            "--receptor", str(rec_pdb),
            "--ligand", str(lig_sdf),
            "--autobox_ligand", str(lig_pdb),
            "--autobox_add", str(autobox_add),
            "--exhaustiveness", "4",
            "--num_modes", "3",
            "--cnn_scoring", "rescore",
            "--seed", "42",
            "--out", str(out_sdf),
        ]
        run_cmd(cmd, env=GNINA_ENV, timeout=900)
        dock_s = round(time.perf_counter() - t_dock, 2)
        scores, details = parse_gnina_sdf(out_sdf)
        top_ranked = [k for k, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:10]]
        log(f"GNINA GPU docking completed in {dock_s}s: scored {len(scores)}/{len(blinded)} ligands; top5={top_ranked[:5]}")

        result = {
            "shard_id": shard["shard_id"],
            "gene": shard["gene"],
            "uniprot": shard["uniprot"],
            "library_sha256": shard["library_sha256"],
            "scoring_metric": "CNNaffinity",
            "completed_at_utc": utc_now(),
            "total_runtime_s": round(time.perf_counter() - t_start, 2),
            "dock_runtime_s": dock_s,
            "environment": env_info,
            "funnel_check": funnel_check,
            "receptor_extraction": {**ext_info, "pdb_id": pdb_id, "chain_id": chain_id, "autobox_ligand": lig_res},
            "prepped_count": ok_cnt,
            "failed_prep_ids": failed_ids,
            "scored_count": len(scores),
            "out_sdf_sha256": hashlib.sha256(out_sdf.read_bytes()).hexdigest(),
            "ligand_scores": scores,
            "ligand_details": details,
            "top_ranked_opaque_ids": top_ranked[:5],
            "promoted_hits": [],
        }
        (OUT / "shard_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        write_status("DONE", f"Docked {len(scores)}/{len(blinded)} blinded ligands in {dock_s}s", {"scored_count": len(scores)})
    except Exception as exc:
        log(f"FATAL: {exc}")
        write_status("FAILED", str(exc))
        raise


if __name__ == "__main__":
    main()
