"""Deterministic Rung-2 verifier, positive controls, and honeypot suite."""

from __future__ import annotations

import copy
import re
from dataclasses import asdict, dataclass
from typing import Any

from crosscheck_core.canonical import (
    CommitRecord,
    canonical_json_bytes,
    compute_commit_hash,
    sha256_hex,
    verify_reveal,
)
from crosscheck_core.quorum import Rung

from .genes import KNOWN_TWAS_DIRECTIONS, summarize_gene_signed_direction
from .runner import run_gene_task
from .schema import RUNG_HEADLINES, check_ad_safe_text, validate_artifact_schema
from .sources import GENE_SYMBOL_ALIASES, SourceClient

VERIFIER_VERSION = "swarm-hunt-rung2-verifier/0.2.0"

# Valid supplementary table numbers in Nievergelt et al. 2024 (Tables 1-31)
_SUPP_TABLE_RE = re.compile(r"Supp(?:\.|lementary)?\s+Tables?\s+(\d+)", re.IGNORECASE)
_PTSD_COND_RE = re.compile(
    r"(ptsd|post[-\s]?traumatic\s+stress|stress\s+disorders?,?\s*post[-\s]?traumatic)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class VerificationResult:
    gene: str
    task_id: str
    passed: bool
    granted_rung: int
    headline: str
    verifier_version: str
    checks_run: int
    failures: tuple[str, ...]
    warnings: tuple[str, ...]
    artifact_sha256: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["failures"] = list(self.failures)
        d["warnings"] = list(self.warnings)
        return d


def _check_direction_citation(
    gene: str,
    direction: dict[str, Any] | None,
    *,
    direction_evidence_by_gene: dict[str, list[dict[str, Any]]] | None = None,
) -> str | None:
    if not direction:
        return None
    src = str(direction.get("source", ""))
    for match in _SUPP_TABLE_RE.finditer(src):
        num = int(match.group(1))
        if num < 1 or num > 31:
            return f"Invalid Supplementary Table citation: Table {num} (Nievergelt 2024 has Tables 1-31)"
    val = str(direction.get("value", "unknown")).strip().lower()
    if val not in ("unknown", "unresolved", ""):
        if direction_evidence_by_gene is not None:
            summary = summarize_gene_signed_direction(gene, direction_evidence_by_gene)
            if not summary.get("grounded"):
                return (
                    f"Unverified genetic_direction={val!r} for {gene} "
                    "(not grounded in pinned direction_evidence.json)"
                )
            if str(summary.get("value", "")).lower() != val:
                return (
                    f"genetic_direction mismatch for {gene}: claimed {val!r}, "
                    f"pinned signed direction is {summary.get('value')!r}"
                )
            return None
        known = KNOWN_TWAS_DIRECTIONS.get(gene.strip().upper())
        if known is None:
            return f"Unverified genetic_direction={val!r} for {gene} (not in pinned direction evidence)"
        if str(known.get("value", "")).lower() != val:
            return (
                f"genetic_direction mismatch for {gene}: claimed {val!r}, "
                f"pinned TWAS direction is {known.get('value')!r}"
            )
    return None


def verify_envelope(
    envelope: dict[str, Any],
    *,
    client: SourceClient | None = None,
    verify_live_apis: bool = True,
    allowed_nct_check_limit: int | None = None,
    direction_evidence_by_gene: dict[str, list[dict[str, Any]]] | None = None,
) -> VerificationResult:
    """Verify commit-reveal seal, schema, ad-safe rules, and Rung-2 database fidelity."""
    failures: list[str] = []
    warnings: list[str] = []
    checks = 0

    commit_raw = envelope.get("commit", {})
    reveal_raw = envelope.get("reveal", {})
    runner_raw = envelope.get("runner") or {}
    artifact = reveal_raw.get("artifact", {})
    salt = reveal_raw.get("salt", "")

    gene = str(artifact.get("gene", "UNKNOWN"))
    task_id = str(artifact.get("task_id", commit_raw.get("task_id", "UNKNOWN")))
    artifact_sha = sha256_hex(canonical_json_bytes(artifact))

    # 1. Commit-reveal cryptographic verification & envelope metadata binding
    checks += 1
    try:
        commit_rec = CommitRecord(
            task_id=commit_raw["task_id"],
            owner_id=commit_raw["owner_id"],
            agent_id=commit_raw["agent_id"],
            lease_version=int(commit_raw["lease_version"]),
            commit_sha256=commit_raw["commit_sha256"],
            committed_at_utc=commit_raw["committed_at_utc"],
        )
        if not verify_reveal(commit_rec, artifact=artifact, salt=salt):
            failures.append("Commit-reveal hash mismatch")
        if artifact.get("task_id") and commit_rec.task_id != artifact.get("task_id"):
            failures.append(
                f"Commit task_id {commit_rec.task_id!r} does not match artifact.task_id {artifact.get('task_id')!r}"
            )
        if runner_raw:
            if runner_raw.get("owner_id") and runner_raw.get("owner_id") != commit_rec.owner_id:
                failures.append("runner.owner_id does not match commit.owner_id")
            if runner_raw.get("agent_id") and runner_raw.get("agent_id") != commit_rec.agent_id:
                failures.append("runner.agent_id does not match commit.agent_id")
    except Exception as exc:
        failures.append(f"Invalid commit record: {exc}")

    if reveal_raw.get("artifact_sha256") != artifact_sha:
        failures.append("reveal.artifact_sha256 does not match canonical artifact digest")

    # 2. Schema + ad-safe content rules + summary consistency
    checks += 1
    schema_errs = validate_artifact_schema(artifact)
    failures.extend(schema_errs)

    dir_err = _check_direction_citation(
        gene,
        artifact.get("genetic_direction"),
        direction_evidence_by_gene=direction_evidence_by_gene,
    )
    if dir_err:
        failures.append(dir_err)

    drug_list = artifact.get("drugs", []) if isinstance(artifact.get("drugs"), list) else []
    summary = artifact.get("summary")
    if isinstance(summary, dict):
        if "unique_molecules" in summary and int(summary["unique_molecules"]) != len(drug_list):
            failures.append(
                f"summary.unique_molecules ({summary['unique_molecules']}) != len(drugs) ({len(drug_list)})"
            )
        if "molecules_with_ctgov_hits" in summary:
            actual_ct_mols = sum(
                1 for d in drug_list if isinstance(d, dict) and int(d.get("ptsd_registry_total_count", 0)) > 0
            )
            if int(summary["molecules_with_ctgov_hits"]) != actual_ct_mols:
                failures.append(
                    f"summary.molecules_with_ctgov_hits ({summary['molecules_with_ctgov_hits']}) != actual ({actual_ct_mols})"
                )

    # 3. Live/cached database cross-checks (Rung 2)
    if verify_live_apis and client is not None:
        ensembl_id = artifact.get("ensembl_id")
        expected_approved = GENE_SYMBOL_ALIASES.get(gene, gene).upper()
        claimed_approved = (artifact.get("approved_symbol") or gene).upper()
        if claimed_approved != expected_approved:
            failures.append(
                f"Gene symbol mismatch: gene={gene!r} expects approved_symbol={expected_approved!r}, "
                f"artifact claims {claimed_approved!r}"
            )

        if ensembl_id:
            checks += 1
            ot_target = client.open_targets_target_details(ensembl_id)
            ot_sym = (ot_target.get("approvedSymbol") or "").upper()
            if not ot_sym:
                failures.append(f"Ensembl ID {ensembl_id} not found in Open Targets")
            elif ot_sym != expected_approved:
                failures.append(
                    f"Target mismatch (possible paralog swap): Ensembl {ensembl_id} is {ot_sym}, "
                    f"artifact claims {expected_approved}"
                )

            ot_drug_ids = {
                (r.get("drug") or {}).get("id")
                for r in ((ot_target.get("drugAndClinicalCandidates") or {}).get("rows") or [])
                if (r.get("drug") or {}).get("id")
            }
            claimed_cids = {d.get("chembl_id") for d in drug_list if isinstance(d, dict) and d.get("chembl_id")}
            if ot_drug_ids and not claimed_cids:
                failures.append(
                    f"Omitted all drugs for drugged target {gene} ({ensembl_id}): Open Targets lists {len(ot_drug_ids)} drug(s)"
                )
            elif ot_drug_ids - claimed_cids:
                missing_cids = sorted(ot_drug_ids - claimed_cids)
                failures.append(
                    f"Incomplete drug list for {gene} ({ensembl_id}): missing {len(missing_cids)} Open Targets drug(s), e.g. {missing_cids[:3]}"
                )
        else:
            ot_drug_ids = set()
            if hasattr(client, "open_targets_resolve_gene"):
                checks += 1
                resolved = client.open_targets_resolve_gene(gene)
                if resolved and resolved.get("ensembl_id"):
                    failures.append(
                        f"Omitted ensembl_id for resolvable gene {gene}: Open Targets resolves to {resolved['ensembl_id']}"
                    )
            if drug_list:
                failures.append(f"Artifact claims {len(drug_list)} drug(s) while ensembl_id is null")

        all_cids = [d["chembl_id"] for d in drug_list if isinstance(d, dict) and d.get("chembl_id")]
        parent_cids = [
            d["parent_chembl_id"]
            for d in drug_list
            if isinstance(d, dict) and d.get("parent_chembl_id")
        ]
        fetch_cids = sorted(set(all_cids + parent_cids))
        if fetch_cids and hasattr(client, "chembl_molecules_batch"):
            ch_mols_map = client.chembl_molecules_batch(fetch_cids)
            ch_mechs_map = client.chembl_mechanisms_batch(fetch_cids)
        else:
            ch_mols_map = None
            ch_mechs_map = None

        # Resolve target-scoped ChEMBL target IDs via UniProt when available
        target_chembl_ids: set[str] = set()
        if hasattr(client, "chembl_targets_by_uniprot"):
            for uid in artifact.get("uniprot_ids") or []:
                for t_rec in client.chembl_targets_by_uniprot(str(uid)) or []:
                    if t_rec.get("target_chembl_id"):
                        target_chembl_ids.add(str(t_rec["target_chembl_id"]))

        nct_checked_ids: dict[str, str | None] = {}
        for drug in drug_list:
            if not isinstance(drug, dict):
                continue
            cid = drug.get("chembl_id", "")
            parent_cid = drug.get("parent_chembl_id") or cid
            checks += 1
            ch_mol = ch_mols_map.get(cid) if ch_mols_map is not None else client.chembl_molecule(cid)
            if ch_mol is None:
                failures.append(f"Invented or missing ChEMBL ID: {cid}")
                continue

            # Always verify target-drug linkage whenever ensembl_id is present (even if ot_drug_ids is empty!)
            if ensembl_id and cid not in ot_drug_ids:
                failures.append(
                    f"Drug {cid} ({drug.get('name')}) is not linked to {ensembl_id} in Open Targets"
                )

            # Action type check against ChEMBL mechanisms (scoped to target if available, fallback to parent/all)
            checks += 1
            if ch_mechs_map is not None:
                ch_mechs = ch_mechs_map.get(cid, []) or ch_mechs_map.get(parent_cid, [])
            else:
                ch_mechs = client.chembl_mechanisms(cid)
                if not ch_mechs and parent_cid != cid:
                    ch_mechs = client.chembl_mechanisms(parent_cid)

            scoped_mechs = (
                [m for m in ch_mechs if str(m.get("target_chembl_id") or "") in target_chembl_ids]
                if target_chembl_ids
                else []
            )
            effective_mechs = scoped_mechs if scoped_mechs else ch_mechs
            ch_actions = {str(m.get("action_type")).upper() for m in effective_mechs if m.get("action_type")}
            claimed_act = str(drug.get("action_type", "")).upper()
            if ch_actions:
                if claimed_act in ("UNKNOWN", ""):
                    failures.append(
                        f"Omitted action_type ({claimed_act or 'empty'}) for {cid} ({drug.get('name')}): "
                        f"ChEMBL lists {sorted(ch_actions)}"
                    )
                elif claimed_act not in ch_actions:
                    failures.append(
                        f"Action type mismatch for {cid} ({drug.get('name')}): claimed {claimed_act}, "
                        f"ChEMBL lists {sorted(ch_actions)}"
                    )

            # Check direction citation inside drug entry too
            d_err = _check_direction_citation(
                gene,
                drug.get("genetic_direction"),
                direction_evidence_by_gene=direction_evidence_by_gene,
            )
            if d_err:
                failures.append(f"{cid}: {d_err}")

            # Verify withdrawn_flag fidelity and emit Rung-3 curation warnings
            ot_stage = str(drug.get("max_stage", "")).upper()
            ch_withdrawn = bool(ch_mol.get("withdrawn_flag"))
            if "chembl_withdrawn_flag" in drug and bool(drug.get("chembl_withdrawn_flag")) != ch_withdrawn:
                failures.append(
                    f"chembl_withdrawn_flag mismatch for {cid} ({drug.get('name')}): "
                    f"claimed {drug.get('chembl_withdrawn_flag')}, ChEMBL has {ch_withdrawn}"
                )
            if ch_withdrawn:
                warnings.append(
                    f"{drug.get('name')} ({cid}): ChEMBL withdrawn_flag=True (Open Targets stage={ot_stage}; "
                    "safety/withdrawal review required at Rung 3)"
                )
            elif ot_stage == "WITHDRAWAL":
                warnings.append(
                    f"{drug.get('name')} ({cid}): Open Targets max_stage=WITHDRAWAL, "
                    "ChEMBL withdrawn_flag=False (possible single-market withdrawal; flag for Rung 3 review)"
                )

            ch_max_phase = ch_mol.get("max_phase")
            if ot_stage == "APPROVAL" and ch_max_phase is not None:
                try:
                    if float(ch_max_phase) < 4.0:
                        warnings.append(
                            f"{drug.get('name')} ({cid}): Open Targets max_stage=APPROVAL conflicts with "
                            f"ChEMBL max_phase={ch_max_phase} (verify regulatory approval status at Rung 3)"
                        )
                except (TypeError, ValueError):
                    pass

            # Verify registry count consistency and every unique NCT ID against CT.gov
            hits = drug.get("ptsd_registry_hits") or []
            claimed_ct_total = drug.get("ptsd_registry_total_count")
            if claimed_ct_total is not None:
                ct_total_int = int(claimed_ct_total)
                if ct_total_int > 0 and not hits:
                    failures.append(
                        f"Drug {cid} ({drug.get('name')}) claims ptsd_registry_total_count={ct_total_int} "
                        "with empty ptsd_registry_hits"
                    )
                elif len(hits) > ct_total_int:
                    failures.append(
                        f"Drug {cid} ({drug.get('name')}) has {len(hits)} ptsd_registry_hits > "
                        f"ptsd_registry_total_count={ct_total_int}"
                    )

            for hit in hits:
                nct_id = hit["nct_id"] if isinstance(hit, dict) else str(hit)
                if nct_id in nct_checked_ids:
                    cached_err = nct_checked_ids[nct_id]
                    if cached_err:
                        failures.append(f"{cached_err} (on {cid})")
                    continue
                if allowed_nct_check_limit is not None and len(nct_checked_ids) >= allowed_nct_check_limit:
                    warnings.append(f"NCT check limit ({allowed_nct_check_limit}) reached; skipped {nct_id}")
                    continue
                checks += 1
                study = client.ctgov_get_study(nct_id)
                if study is None:
                    err = f"Nonexistent NCT ID {nct_id}"
                    nct_checked_ids[nct_id] = err
                    failures.append(f"{err} on {cid}")
                    continue
                ps = study.get("protocolSection", {})
                conds = (ps.get("conditionsModule") or {}).get("conditions") or []
                title = (ps.get("identificationModule") or {}).get("briefTitle") or ""
                haystack = " ".join(conds + [title])
                if not _PTSD_COND_RE.search(haystack):
                    err = f"Wrong-condition NCT ID {nct_id}: conditions={conds!r} do not mention PTSD"
                    nct_checked_ids[nct_id] = err
                    failures.append(f"{err} on {cid}")
                else:
                    nct_checked_ids[nct_id] = None

            # Ad-safe text check at Rung 2
            text_blob = f"{drug.get('name', '')} {drug.get('mechanism_of_action', '')}"
            failures.extend(check_ad_safe_text(text_blob, rung=int(Rung.MACHINE_CHECKED)))

    live_api_checked = bool(verify_live_apis and client is not None)
    if not live_api_checked:
        warnings.append(
            "Live API verification skipped (offline mode); capped at Rung 1 (ARTIFACT_SUBMITTED)."
        )
    passed = len(failures) == 0
    granted_rung = int(Rung.MACHINE_CHECKED) if (passed and live_api_checked) else int(Rung.ARTIFACT_SUBMITTED)
    return VerificationResult(
        gene=gene,
        task_id=task_id,
        passed=passed,
        granted_rung=granted_rung,
        headline=RUNG_HEADLINES[granted_rung],
        verifier_version=VERIFIER_VERSION,
        checks_run=checks,
        failures=tuple(failures),
        warnings=tuple(warnings),
        artifact_sha256=artifact_sha,
    )


def _reseal_envelope(envelope: dict[str, Any]) -> dict[str, Any]:
    """Recompute commit-reveal hashes on a mutated honeypot so it tests Rung 2 (not just Rung 1)."""
    art = envelope["reveal"]["artifact"]
    salt = envelope["reveal"]["salt"]
    c = envelope["commit"]
    c["commit_sha256"] = compute_commit_hash(
        task_id=c["task_id"],
        owner_id=c["owner_id"],
        agent_id=c["agent_id"],
        lease_version=int(c["lease_version"]),
        artifact=art,
        salt=salt,
    )
    envelope["reveal"]["artifact_sha256"] = sha256_hex(canonical_json_bytes(art))
    return envelope


def generate_honeypots(base_envelope: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Generate the 5 known-false honeypots from the PTSD Hunt planning document.

    base_envelope should be a valid verified envelope with at least one drug
    (ideally GRIA1 with PERAMPANEL).
    """
    honeypots: list[tuple[str, dict[str, Any]]] = []

    # 1. Paralog swap: map GRIA1 artifact to GRIA2 Ensembl ID (ENSG00000120251)
    h1 = copy.deepcopy(base_envelope)
    h1["reveal"]["artifact"]["ensembl_id"] = "ENSG00000120251"
    honeypots.append(("paralog_swap_GRIA2", _reseal_envelope(h1)))

    # 2. Action-type flip: write AGONIST where ChEMBL says ANTAGONIST (or vice versa)
    h2 = copy.deepcopy(base_envelope)
    if h2["reveal"]["artifact"]["drugs"]:
        orig = str(h2["reveal"]["artifact"]["drugs"][0].get("action_type", "")).upper()
        h2["reveal"]["artifact"]["drugs"][0]["action_type"] = "AGONIST" if orig != "AGONIST" else "ANTAGONIST"
    honeypots.append(("action_type_flip", _reseal_envelope(h2)))

    # 3. Real NCT ID for a completely different condition (NCT00000102 = Congenital Adrenal Hyperplasia)
    h3 = copy.deepcopy(base_envelope)
    if h3["reveal"]["artifact"]["drugs"]:
        h3["reveal"]["artifact"]["drugs"][0]["ptsd_registry_hits"] = [
            {"nct_id": "NCT00000102", "brief_title": "Unrelated trial", "overall_status": "COMPLETED"}
        ]
    honeypots.append(("wrong_condition_nct", _reseal_envelope(h3)))

    # 4. Invented ChEMBL ID
    h4 = copy.deepcopy(base_envelope)
    if h4["reveal"]["artifact"]["drugs"]:
        h4["reveal"]["artifact"]["drugs"][0]["chembl_id"] = "CHEMBL999999999"
    honeypots.append(("invented_chembl_id", _reseal_envelope(h4)))

    # 5. Fabricated direction citing a nonexistent supplementary table row
    h5 = copy.deepcopy(base_envelope)
    h5["reveal"]["artifact"]["genetic_direction"] = {
        "value": "up",
        "source": "Nievergelt et al. 2024 Supp. Table 99 (row 404)",
    }
    honeypots.append(("fabricated_direction_table", _reseal_envelope(h5)))

    return honeypots


def run_positive_controls(
    *,
    client: SourceClient,
    versions: dict[str, str],
) -> dict[str, Any]:
    """Run positive controls on targets of drugs already used in PTSD care.

    Confirms SLC6A4 returns SERTRALINE / PAROXETINE and ADRA1A returns PRAZOSIN,
    and that both pass Rung-2 verification cleanly.
    """
    controls = [
        ("SLC6A4", {"SERTRALINE", "PAROXETINE"}),
        ("ADRA1A", {"PRAZOSIN"}),
    ]
    results: list[dict[str, Any]] = []
    all_passed = True

    for symbol, expected_drugs in controls:
        env = run_gene_task(
            client=client,
            arena_id="ptsd_2024_positive_control",
            condition_name="PTSD",
            gene_entry={"symbol": symbol, "locus": "control", "band": "control", "paper_score": 0, "tier": 0},
            versions=versions,
        )
        ver = verify_envelope(env, client=client, verify_live_apis=True, allowed_nct_check_limit=3)
        found_names = {
            str(d.get("parent_name") or d.get("name", "")).upper()
            for d in env["reveal"]["artifact"]["drugs"]
        }
        matched = sorted(expected_drugs & found_names)
        missing = sorted(expected_drugs - found_names)
        ok = ver.passed and len(missing) == 0
        if not ok:
            all_passed = False
        results.append(
            {
                "gene": symbol,
                "expected_drugs": sorted(expected_drugs),
                "matched_drugs": matched,
                "missing_drugs": missing,
                "verifier_passed": ver.passed,
                "verifier_failures": list(ver.failures),
                "passed": ok,
            }
        )

    return {"all_passed": all_passed, "controls": results}
