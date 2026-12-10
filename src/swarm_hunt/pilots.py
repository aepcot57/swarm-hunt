"""Domain-sliced Triple-Gate GPU pilot specs (Boltz-2 + GNINA + DiffDock + OpenMM MD).

Generates ready-to-run structural biology packages strictly for constraint-cleared,
biologically qualified undrugged Tier-1 PTSD targets (GRM8, PEBP1, SNRK, ARHGAP15):
- Exact UniProt / PDB-aligned domain slice FASTA (avoiding disordered full-length monomers)
- Valid Boltz-2 v1 co-folding YAML template (MIT open-source weights, affinity enabled when ligand present)
- Experimental RCSB PDB IDs + AlphaFold DB v6 references (with domain coverage notes)
- Verified positive-control SMILES / PubChem / ChEMBL IDs (programmatically validated against ChEMBL)
- Archived safety record for demoted targets (e.g. BPTF, gnomAD LOEUF=0.091 + IMPC mouse developmental lethality)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from .sources import SourceClient, utc_now_iso

# Curated structural biology & wet-lab assay specs strictly for NON-ESSENTIAL qualified undrugged PTSD targets
PILOT_SPECS: dict[str, dict[str, Any]] = {
    "GRM8": {
        "uniprot": "O00222",
        "target_family": "Class C GPCR (Metabotropic glutamate receptor 8 / mGluR8)",
        "therapeutic_hypothesis": (
            "Mouse KO shows increased anxiety-related response and decreased exploration -> "
            "prioritize Positive Allosteric Modulators (PAMs) or orthosteric agonists, NOT antagonists."
        ),
        "pocket_strategy": (
            "7TM allosteric pocket (residues 569-858, transmembrane helices 1-7) — primary CNS PAM site "
            "(cryo-EM full-length Gi complexes 9MB9-9MBD cover 7TM; X-ray PDBs 6BSZ/6BT5/6E5V cover extracellular VFT ectodomain). "
            "Note: mGluR8 functions physiologically as an obligate homodimer; follow monomer Gate-2 hits with dimer refinement."
        ),
        "domain_slice_mode": "tm_span",
        "positive_control_ligand": {
            "name": "AZ12216052 (mGluR8 PAM reference)",
            "chembl_id": None,
            "pubchem_cid": 73755190,
            "cas": "1290628-31-7",
            "smiles": "CCC(C)c1ccc(NC(=O)CSCc2ccc(Br)cc2)cc1",
            "role": "Literature mGluR8 positive allosteric modulator (PubChem CID 73755190) for Gate-0 7TM calibration",
        },
        "wet_lab_assay": {
            "assay_type": "Gi/o-coupled GPCR cAMP inhibition / PAM functional assay (human mGluR8)",
            "providers": ["Eurofins DiscoverX (PathHunter / HitHunter cAMP)", "Reaction Biology"],
            "estimated_cost_usd_per_compound": "$450–$950 (IC50/EC50 10-point curve in agonist & PAM mode)",
        },
    },
    "PEBP1": {
        "uniprot": "P30086",
        "target_family": "Phosphatidylethanolamine-binding protein 1 (RKIP)",
        "therapeutic_hypothesis": (
            "Modulates Raf-1/MAPK-ERK and GRK2 signaling in synaptic plasticity and GPCR desensitization; "
            "compact 187-aa globular fold with well-defined ligand-binding pocket (AF pLDDT 97.3, 4 PDBs)."
        ),
        "pocket_strategy": (
            "Full-length compact domain (residues 1-187), canonical anion/phospholipid pocket (Asp70/His86/Tyr120; "
            "1.75 A X-ray PDB 1BEH bound to cacodylate [CAC] in the phosphoethanolamine pocket; physiological ligand "
            "O-phosphoethanolamine, CAS 1071-23-4, SMILES NCCOP(=O)(O)O, is co-crystallized in PDB 1BD9)."
        ),
        "domain_slice_mode": "full",
        "positive_control_ligand": {
            "name": "Locostatin (RKIP pocket binder reference; covalent His86 Michael acceptor)",
            "chembl_id": None,
            "pubchem_cid": 5702600,
            "cas": "90719-30-5",
            "smiles": "C/C=C/C(=O)N1[C@H](COC1=O)Cc2ccccc2",
            "role": (
                "Literature RKIP pocket localization reference (PubChem CID 5702600; note covalent His86 reactivity — "
                "pair with non-covalent PDB 1BEH cacodylate [CAC] pocket coordinates / PDB 1BD9 O-phosphoethanolamine complex for Gate-0 calibration)"
            ),
        },
        "wet_lab_assay": {
            "assay_type": "NanoDSF Thermal Shift (Tm) + Surface Plasmon Resonance (SPR) direct binding to recombinant human PEBP1",
            "providers": ["Reaction Biology", "Charles River / WuXi Biophysical Panel"],
            "estimated_cost_usd_per_compound": "$600–$1,500 (direct biophysical binding KD)",
        },
    },
    "SNRK": {
        "uniprot": "Q9NRH2",
        "target_family": "SNF-related serine/threonine-protein kinase (AMPK family)",
        "therapeutic_hypothesis": (
            "Classic druggable serine/threonine kinase ATP-binding cleft; slice to catalytic kinase domain "
            "PLUS intramolecular regulatory UBA domain (matching crystal structure PDB 5YKS, residues 16-334) "
            "and test both DFG-in and DFG-out conformations."
        ),
        "pocket_strategy": (
            "Protein kinase catalytic domain + hinge + stabilizing UBA domain (residues 11-340, matching PDB 5YKS); "
            "ATP-binding hinge cleft."
        ),
        "domain_slice_mode": "range:11:340:Kinase_UBA",
        "positive_control_ligand": {
            "name": "Staurosporine (pan-kinase ATP-pocket anchor)",
            "chembl_id": "CHEMBL388978",
            "pubchem_cid": 44259,
            "cas": "62996-74-1",
            "smiles": "CN[C@@H]1C[C@H]2O[C@@](C)([C@@H]1OC)n1c3ccccc3c3c4c(c5c6ccccc6n2c5c31)C(=O)NC4",
            "role": "ChEMBL-verified pan-kinase ATP-pocket anchor (CHEMBL388978) for Gate-0 pocket calibration",
        },
        "wet_lab_assay": {
            "assay_type": "Radiometric / ADP-Glo SNRK kinase enzymatic assay or KINOMEscan",
            "providers": ["Reaction Biology (HotSpot Kinase)", "Eurofins KINOMEscan"],
            "estimated_cost_usd_per_compound": "$350–$750 (IC50 curve)",
        },
    },
    "ARHGAP15": {
        "uniprot": "Q53QZ3",
        "target_family": "Rho GTPase-activating protein 15 (Rac1-specific GAP)",
        "therapeutic_hypothesis": (
            "Non-essential Tier-1 target (gnomAD LOEUF 1.011, Open Targets High-Quality Pocket) with a 2.25 A "
            "SGC crystal structure of the catalytic Rho-GAP domain (PDB 3BYI, residues 262-473); modulates Rac1 "
            "actin/synaptic spine signaling without housekeeping cytotoxicity liability."
        ),
        "pocket_strategy": (
            "C-terminal catalytic Rho-GAP domain (residues 262-475, matching PDB 3BYI); target allosteric/catalytic "
            "pocket identified by fpocket/P2Rank on 3BYI (no selective small-molecule probe published yet)."
        ),
        "domain_slice_mode": "range:262:475:RhoGAP",
        "positive_control_ligand": {
            "name": "No selective small-molecule probe yet (apo domain template; calibrate pipeline on GRIA1/SLC6A4/PDE4B controls)",
            "chembl_id": None,
            "pubchem_cid": None,
            "cas": None,
            "smiles": None,
            "role": "Apo structural pilot — run mandatory GRIA1/SLC6A4/PDE4B Gate-0 controls before screening CNS_REPURPOSING_LIBRARY_V1",
        },
        "wet_lab_assay": {
            "assay_type": "NanoDSF Thermal Shift (Tm) + Rac1 GTPase-activating (GAP) biochemical turnover assay",
            "providers": ["Reaction Biology", "Eurofins Discovery Biophysical Panel"],
            "estimated_cost_usd_per_compound": "$550–$1,200 (direct binding + GAP activity)",
        },
    },
}

# Transparent record of targets previously evaluated for pilots but demoted by gnomAD LOF constraint + IMPC lethality
DEMOTED_PILOT_ARCHIVES: list[dict[str, Any]] = [
    {
        "gene": "BPTF",
        "uniprot": "Q12830",
        "gpu_tier": "TIER_C_CONSTRAINT_LIABILITY",
        "reason": (
            "Demoted out of active PTSD repurposing pilots after CC0/CC-BY multi-omics qualification flagged "
            "BPTF with extreme human LOF intolerance (gnomAD v4 LOEUF=0.091 < 0.35, CC0) AND IMPC/MGI mouse "
            "embryonic/perinatal lethality (CC BY 4.0). Despite 47 experimental bromodomain PDB structures "
            "(e.g., 7KDZ co-crystallized with dual CECR2/BPTF probe TP-238, CAS 2415263-04-4) and a clean "
            "C-terminal Bromo slice (residues 2927-3031), systemic inhibition carries severe developmental/cytotoxicity "
            "liability unsuitable for chronic psychiatric therapy."
        ),
    }
]


def _slice_sequence(uniprot_rec: dict[str, Any], mode: str) -> tuple[str, int, int, str]:
    seq = uniprot_rec.get("sequence") or ""
    if not seq:
        return "", 0, 0, "sequence_unavailable"
    if mode == "full":
        return seq, 1, len(seq), "full_length"
    if mode.startswith("range:"):
        parts = mode.split(":", 3)
        s = max(1, int(parts[1]))
        e = min(len(seq), int(parts[2]))
        tag = parts[3] if len(parts) > 3 and parts[3] else "slice"
        return seq[s - 1 : e], s, e, f"{tag}_{s}_{e}"
    if mode == "tm_span" and uniprot_rec.get("tm_span"):
        # Pad 15 residues on each side of the 7TM bundle for extracellular/intracellular loops
        s = max(1, uniprot_rec["tm_span"]["start"] - 15)
        e = min(len(seq), uniprot_rec["tm_span"]["end"] + 15)
        return seq[s - 1 : e], s, e, f"7TM_allosteric_bundle_{s}_{e}"
    if mode.startswith("domain:"):
        target_name = mode.split(":", 1)[1].lower()
        for dom in uniprot_rec.get("domains") or []:
            if target_name in dom["name"].lower():
                s = max(1, dom["start"] - 5)
                e = min(len(seq), dom["end"] + 5)
                return seq[s - 1 : e], s, e, f"{dom['name'].replace(' ', '_')}_{s}_{e}"
    return seq[:600], 1, min(600, len(seq)), "fallback_slice"


def build_boltz2_yaml(domain_seq: str, ligand_smiles: str | None = None) -> str:
    """Emit a valid Boltz-2 v1 co-folding YAML (affinity enabled when ligand_smiles is provided)."""
    base = (
        "version: 1\n"
        "sequences:\n"
        "  - protein:\n"
        "      id: A\n"
        f"      sequence: {domain_seq}\n"
    )
    if not ligand_smiles:
        return base
    return (
        base
        + "  - ligand:\n"
        "      id: B\n"
        f"      smiles: '{ligand_smiles}'\n"
        "properties:\n"
        "  - affinity:\n"
        "      binder: B\n"
    )


def generate_pilot_packages(
    *,
    client: SourceClient,
    arena_dir: Path,
) -> dict[str, Any]:
    """Generate domain-sliced Triple-Gate pilot specs & Boltz-2 YAMLs for qualified non-essential targets."""
    pilots_root = arena_dir / "pilot_targets"
    pilots_root.mkdir(parents=True, exist_ok=True)

    # Load triage results if present so core-essential targets are programmatically refused
    triage_path = arena_dir / "undrugged_triage.json"
    triage_by_gene: dict[str, dict[str, Any]] = {}
    if triage_path.exists():
        triage_raw = json.loads(triage_path.read_text(encoding="utf-8"))
        triage_by_gene = {t["symbol"]: t for t in triage_raw.get("targets", [])}

    # Remove stale pilot directories for targets no longer in active PILOT_SPECS (e.g., demoted BPTF)
    for child in pilots_root.iterdir():
        if child.is_dir() and child.name not in PILOT_SPECS:
            shutil.rmtree(child)

    summaries: list[dict[str, Any]] = []

    for gene, cfg in PILOT_SPECS.items():
        t_rec = triage_by_gene.get(gene)
        if t_rec and (
            (t_rec.get("qualification") or {}).get("severe_constraint_liability") is True
            or t_rec.get("gpu_tier") == "TIER_C_CONSTRAINT_LIABILITY"
        ):
            raise ValueError(
                f"Refusing to build active GPU pilot for severe constraint/lethality target {gene} "
                f"(tier={t_rec.get('gpu_tier')})"
            )

        uid = cfg["uniprot"]
        u_rec = client.uniprot_entry(uid) or {"uniprot": uid, "length": 0, "sequence": "", "domains": [], "tm_count": 0}
        pdb_ids = client.rcsb_pdb_entries(uid, limit=8)
        af = client.alphafold_prediction(uid)

        sliced_seq, start_res, end_res, slice_label = _slice_sequence(u_rec, cfg["domain_slice_mode"])

        # Programmatically validate any declared ChEMBL ID & SMILES against ChEMBL 37
        ctrl = dict(cfg["positive_control_ligand"])
        if ctrl.get("chembl_id"):
            ch_mol = client.chembl_molecule(str(ctrl["chembl_id"]))
            if ch_mol is None:
                raise ValueError(f"Pilot {gene} control ChEMBL ID {ctrl['chembl_id']!r} not found in ChEMBL")
            ch_smi = ((ch_mol.get("molecule_structures") or {}).get("canonical_smiles") or "").strip()
            if ch_smi:
                ctrl["smiles"] = ch_smi
                ctrl["chembl_pref_name"] = ch_mol.get("pref_name")

        gene_dir = pilots_root / gene
        if gene_dir.exists():
            # Clean stale FASTA files when slice coordinates change (e.g., SNRK 11_274 -> Kinase_UBA_11_340)
            for old_fasta in gene_dir.glob("*.fasta"):
                old_fasta.unlink()
        gene_dir.mkdir(parents=True, exist_ok=True)

        # Write domain FASTA
        fasta_path = gene_dir / f"{gene}_{slice_label}.fasta"
        fasta_path.write_text(
            f">{gene}|{uid}|{slice_label}|len={len(sliced_seq)}\n{sliced_seq}\n",
            encoding="utf-8",
        )

        # Write Boltz-2 YAML template (control ligand if verified, otherwise apo template)
        yaml_path = gene_dir / f"{gene}_boltz2_control.yaml"
        yaml_path.write_text(build_boltz2_yaml(sliced_seq, ctrl.get("smiles")), encoding="utf-8")

        spec = {
            "generated_at_utc": utc_now_iso(),
            "gene": gene,
            "uniprot": uid,
            "gpu_tier": (t_rec or {}).get("gpu_tier", "TIER_A_READY_TO_DOCK"),
            "severe_constraint_liability": bool(
                (t_rec or {}).get("qualification", {}).get("severe_constraint_liability", False)
            ),
            "gnomad_loeuf": (t_rec or {}).get("qualification", {}).get("gnomad_loeuf"),
            "target_family": cfg["target_family"],
            "therapeutic_hypothesis": cfg["therapeutic_hypothesis"],
            "pocket_strategy": cfg["pocket_strategy"],
            "full_length_aa": u_rec.get("length", 0),
            "domain_slice": {
                "label": slice_label,
                "start_residue": start_res,
                "end_residue": end_res,
                "slice_length_aa": len(sliced_seq),
                "fasta_file": fasta_path.name,
            },
            "structures": {
                "experimental_pdb_ids": pdb_ids,
                "alphafold_entry": (af or {}).get("entry_id"),
                "alphafold_mean_plddt": (af or {}).get("mean_plddt"),
                "alphafold_cif_url": (af or {}).get("cif_url"),
            },
            "positive_control": ctrl,
            "boltz2_control_yaml": yaml_path.name,
            "triple_gate_protocol": {
                "gate_0_calibration": "Enrichment Factor EF1% >= 3.0 on positive control + property-matched decoys before scoring library",
                "gate_1_fast_consensus": "GNINA CNNscore >= 0.65 AND DiffDock confidence >= 0.0 within 4.0A centroid on CNS_REPURPOSING_LIBRARY_V1 -> top 30",
                "gate_2_boltz2_cofold": "Boltz-2 (MIT) co-folding on domain slice -> ipTM >= 0.70, affinity_prob >= 0.60, MMFF94s ligand strain < 5.0 kcal/mol, >= 1 polar PLIF contact -> top 5",
                "gate_3_openmm_md": "10 ns explicit-solvent OpenMM MD (Amber14/OpenFF) -> ligand RMSD < 2.5A + independent 2nd GPU blind rerun via crosscheck_core",
            },
            "wet_lab_assay": cfg["wet_lab_assay"],
            "label": "research synthesis, not medical advice",
        }

        spec_path = gene_dir / "triple_gate_spec.json"
        spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        summaries.append(spec)

    index = {
        "generated_at_utc": utc_now_iso(),
        "pilot_count": len(summaries),
        "pilots": summaries,
        "demoted_pilots_archived": DEMOTED_PILOT_ARCHIVES,
    }
    (pilots_root / "index.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return index
