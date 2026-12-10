"""Rate-limited, cached API clients for open biomedical data sources.

Sources & licenses:
- Open Targets Platform API v4 (CC0 1.0 for OT-produced data; third-party data retains owner terms)
- ChEMBL REST API (CC BY-SA 3.0)
- ClinicalTrials.gov API v2 (US Government Public Domain; derived/modified summaries, dated snapshot)
- openFDA Drug Labels & FAERS (CC0 1.0; not for clinical decisions; FAERS does not establish causation)
- Europe PMC REST API Open Access subset (filtered strictly to CC0 / CC BY / CC BY-SA; NC/ND excluded)
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

OPEN_TARGETS_URL = "https://api.platform.opentargets.org/api/v4/graphql"
CHEMBL_BASE_URL = "https://www.ebi.ac.uk/chembl/api/data"
CTGOV_BASE_URL = "https://clinicaltrials.gov/api/v2/studies"
EUROPEPMC_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EUROPEPMC_REST_BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest"
NCBI_PMC_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
OPENFDA_LABEL_URL = "https://api.fda.gov/drug/label.json"
OPENFDA_FAERS_URL = "https://api.fda.gov/drug/event.json"
B3DB_TSV_URL = "https://raw.githubusercontent.com/theochem/B3DB/main/B3DB/B3DB_classification.tsv"
ALPHAFOLD_API_URL = "https://alphafold.ebi.ac.uk/api/prediction"
RCSB_SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
USER_AGENT = "swarm-hunt/0.1.0 (open research synthesis; not medical advice)"

# Official HGNC-verified symbol aliases for legacy symbols in Nievergelt et al. (2024)
GENE_SYMBOL_ALIASES: dict[str, str] = {
    "C10orf11": "LRMDA",
    "HIST1H1B": "H1-5",
    "HIST1H2AL": "H2AC16",
    "HIST1H2BN": "H2BC15",
    "HIST1H3I": "H3C11",
    "HIST1H4L": "H4C13",
    "C6orf100": "LINC01556",
}


def is_house_owner(owner_id: str | None) -> bool:
    """Canonical House-owner predicate unified across runner, tribunal, calibration, and GPU workers."""
    oid = (owner_id or "").strip().lower()
    return oid == "swarm-hunt-house" or oid.startswith("house:")


def is_sa_compatible_epmc_license(license_str: str | None) -> bool:
    """Allow ONLY CC0, CC BY, and CC BY-SA Europe PMC articles into CC BY-SA 4.0 outputs.

    Hard-rejects CC BY-NC, CC BY-ND, CC BY-NC-SA, CC BY-NC-ND, empty, or unknown licenses.
    """
    raw = (license_str or "").strip().lower()
    if not raw:
        return False
    norm = re.sub(r"[\s_\-]+", " ", raw).strip()
    # Explicitly reject non-commercial or no-derivatives clauses
    if re.search(r"\bnc\b|noncommercial|non commercial|\bnd\b|noderiv", norm):
        return False
    if norm in ("cc0", "cc0 1.0", "cc zero", "public domain", "pd", "cc by", "cc by sa"):
        return True
    if re.match(r"^cc by(?:\s+sa)?(?:\s+[0-9.]+)?$", norm):
        return True
    return False


def extract_license_from_jats_xml(raw_xml: str) -> str | None:
    """Extract normalized Creative Commons / Public Domain license from PMC JATS XML `<license>` block."""
    if not raw_xml:
        return None
    m_block = re.search(r"<license\b[^>]*>.*?</license>", raw_xml, re.IGNORECASE | re.DOTALL)
    snippet = m_block.group(0) if m_block else raw_xml[:12000]
    low = snippet.lower()
    # Check most restrictive clauses first so NC/ND can NEVER be misclassified as CC BY
    if "creativecommons.org/licenses/by-nc-nd" in low or "cc-by-nc-nd" in low or "cc by-nc-nd" in low:
        return "cc by-nc-nd"
    if "creativecommons.org/licenses/by-nc-sa" in low or "cc-by-nc-sa" in low or "cc by-nc-sa" in low:
        return "cc by-nc-sa"
    if "creativecommons.org/licenses/by-nc" in low or "cc-by-nc" in low or "cc by-nc" in low or "noncommercial" in low:
        return "cc by-nc"
    if "creativecommons.org/licenses/by-nd" in low or "cc-by-nd" in low or "cc by-nd" in low or "noderiv" in low:
        return "cc by-nd"
    if "creativecommons.org/publicdomain/zero" in low or "cc0" in low or "public domain" in low:
        return "cc0"
    if "creativecommons.org/licenses/by-sa" in low or "cc-by-sa" in low or "cc by-sa" in low:
        return "cc by-sa"
    if "creativecommons.org/licenses/by/" in low or "cc-by" in low or "cc by" in low:
        return "cc by"
    m_type = re.search(r'license-type=["\']([^"\']+)["\']', snippet, re.IGNORECASE)
    if m_type:
        return m_type.group(1).strip().lower()
    return None


class SourceClient:
    """Polite, rate-limited HTTP JSON client with optional local disk caching."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        *,
        use_cache: bool = True,
        min_interval_s: float = 0.12,
    ) -> None:
        self.cache_dir = cache_dir
        self.use_cache = use_cache and cache_dir is not None
        self.min_interval_s = min_interval_s
        self._last_req: dict[str, float] = {}
        self._lock = threading.Lock()
        self._response_hashes: dict[str, dict[str, str]] = {}
        self._b3db_sha256: str | None = None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def b3db_sha256(self) -> str | None:
        return self._b3db_sha256

    def get_upstream_hash_summary(self) -> dict[str, Any]:
        """Return content-addressed SHA-256 summary of upstream HTTP responses recorded by this client."""
        with self._lock:
            items = dict(self._response_hashes)
        by_ns: dict[str, list[str]] = {}
        for rec in items.values():
            by_ns.setdefault(rec["namespace"], []).append(rec["sha256"])
        ns_digests: dict[str, dict[str, Any]] = {}
        for ns, hashes in sorted(by_ns.items()):
            joined = "\n".join(sorted(hashes)).encode("utf-8")
            ns_digests[ns] = {
                "responses_hashed": len(hashes),
                "aggregate_sha256": hashlib.sha256(joined).hexdigest(),
            }
        return {
            "total_responses_hashed": len(items),
            "b3db_tsv_sha256": self._b3db_sha256,
            "by_namespace": ns_digests,
        }

    def _cache_path(self, namespace: str, key: str) -> Path | None:
        if not self.use_cache or self.cache_dir is None:
            return None
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        ns_dir = self.cache_dir / namespace
        ns_dir.mkdir(parents=True, exist_ok=True)
        return ns_dir / f"{digest}.json"

    def _throttle(self, host: str) -> None:
        with self._lock:
            now = time.monotonic()
            prev = self._last_req.get(host, 0.0)
            delta = now - prev
            wait = self.min_interval_s - delta
            if wait > 0:
                self._last_req[host] = prev + self.min_interval_s
            else:
                self._last_req[host] = now
        if wait > 0:
            time.sleep(wait)

    def _fetch_json(
        self,
        *,
        namespace: str,
        url: str,
        method: str = "GET",
        body_obj: dict[str, Any] | None = None,
        timeout: int = 35,
        retries: int = 3,
    ) -> Any:
        cache_key = f"{method}:{url}:{json.dumps(body_obj, sort_keys=True) if body_obj else ''}"
        key_digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:24]
        cpath = self._cache_path(namespace, cache_key)
        if cpath is not None and cpath.exists():
            raw_bytes = cpath.read_bytes()
            with self._lock:
                self._response_hashes[f"{namespace}:{key_digest}"] = {
                    "namespace": namespace,
                    "url": url[:200],
                    "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                }
            return json.loads(raw_bytes.decode("utf-8"))

        host = urllib.parse.urlparse(url).netloc
        data = json.dumps(body_obj).encode("utf-8") if body_obj is not None else None
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"

        last_err: Exception | None = None
        for attempt in range(retries):
            self._throttle(host)
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw_bytes = resp.read()
                    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
                    parsed = json.loads(raw_bytes.decode("utf-8"))
                    if cpath is not None:
                        cpath.write_bytes(raw_bytes)
                    with self._lock:
                        self._response_hashes[f"{namespace}:{key_digest}"] = {
                            "namespace": namespace,
                            "url": url[:200],
                            "sha256": raw_sha,
                        }
                    return parsed
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
                last_err = exc
                if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 404):
                    raise
                time.sleep(0.5 * (2**attempt))
        assert last_err is not None
        raise last_err

    # ------------------------------------------------------------------
    # Open Targets Platform API v4
    # ------------------------------------------------------------------
    def open_targets_version(self) -> str:
        res = self._fetch_json(
            namespace="opentargets",
            url=OPEN_TARGETS_URL,
            method="POST",
            body_obj={"query": "{ meta { dataVersion { year month iteration } } }"},
        )
        dv = res["data"]["meta"]["dataVersion"]
        ver = f"{dv['year']}.{dv['month']}"
        if dv.get("iteration"):
            ver = f"{ver}.{dv['iteration']}"
        return ver

    def open_targets_resolve_gene(self, symbol: str) -> dict[str, Any] | None:
        """Resolve a gene symbol (or HGNC alias) to its Open Targets Ensembl ID."""
        candidates = [symbol]
        if symbol in GENE_SYMBOL_ALIASES:
            candidates.append(GENE_SYMBOL_ALIASES[symbol])

        for query_sym in candidates:
            q = (
                "query SearchTarget($q: String!) { "
                'search(queryString: $q, entityNames: ["target"], page: {index: 0, size: 10}) { '
                "hits { id name entity object { ... on Target { id approvedSymbol approvedName biotype } } } "
                "} }"
            )
            res = self._fetch_json(
                namespace="opentargets",
                url=OPEN_TARGETS_URL,
                method="POST",
                body_obj={"query": q, "variables": {"q": query_sym}},
            )
            hits = res.get("data", {}).get("search", {}).get("hits", [])
            for h in hits:
                obj = h.get("object") or {}
                if (obj.get("approvedSymbol") or "").upper() == query_sym.upper():
                    return {
                        "ensembl_id": obj["id"],
                        "approved_symbol": obj["approvedSymbol"],
                        "approved_name": obj.get("approvedName", ""),
                        "biotype": obj.get("biotype", ""),
                        "matched_via_alias": query_sym if query_sym != symbol else None,
                    }
        return None

    def open_targets_target_details(self, ensembl_id: str) -> dict[str, Any]:
        """Fetch target protein IDs, tractability, chemical probes, and drug/clinical candidates."""
        q = """
        query TargetBundle($id: String!) {
          target(ensemblId: $id) {
            id
            approvedSymbol
            approvedName
            biotype
            proteinIds { id source }
            tractability { label modality value }
            chemicalProbes { id isHighQuality mechanismOfAction }
            drugAndClinicalCandidates {
              count
              rows {
                id
                maxClinicalStage
                drug {
                  id
                  name
                  drugType
                  maximumClinicalStage
                  parentMolecule { id name }
                  drugWarnings { warningType toxicityClass country year description }
                  mechanismsOfAction {
                    rows {
                      actionType
                      mechanismOfAction
                      targets { id approvedSymbol }
                      references { source ids urls }
                    }
                  }
                }
              }
            }
          }
        }
        """
        res = self._fetch_json(
            namespace="opentargets",
            url=OPEN_TARGETS_URL,
            method="POST",
            body_obj={"query": q, "variables": {"id": ensembl_id}},
        )
        return res.get("data", {}).get("target") or {}

    # ------------------------------------------------------------------
    # ChEMBL REST API
    # ------------------------------------------------------------------
    def chembl_status(self) -> dict[str, Any]:
        return self._fetch_json(
            namespace="chembl",
            url=f"{CHEMBL_BASE_URL}/status.json",
        )

    def chembl_molecule(self, chembl_id: str) -> dict[str, Any] | None:
        try:
            return self._fetch_json(
                namespace="chembl",
                url=f"{CHEMBL_BASE_URL}/molecule/{urllib.parse.quote(chembl_id)}.json",
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise

    def chembl_mechanisms(self, molecule_chembl_id: str) -> list[dict[str, Any]]:
        url = (
            f"{CHEMBL_BASE_URL}/mechanism.json?"
            f"molecule_chembl_id={urllib.parse.quote(molecule_chembl_id)}&limit=100"
        )
        res = self._fetch_json(namespace="chembl", url=url)
        return res.get("mechanisms", [])

    def chembl_molecules_batch(self, chembl_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Batch-fetch ChEMBL molecule records in chunks of 40."""
        out: dict[str, dict[str, Any]] = {}
        unique_ids = sorted(set(chembl_ids))
        for i in range(0, len(unique_ids), 40):
            chunk = unique_ids[i : i + 40]
            joined = ",".join(chunk)
            url = f"{CHEMBL_BASE_URL}/molecule.json?molecule_chembl_id__in={urllib.parse.quote(joined)}&limit=100"
            res = self._fetch_json(namespace="chembl", url=url, timeout=20, retries=2)
            for mol in res.get("molecules", []):
                cid = mol.get("molecule_chembl_id")
                if cid:
                    out[cid] = mol
        return out

    def chembl_mechanisms_batch(self, chembl_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        """Batch-fetch ChEMBL mechanism records in chunks of 40 with full pagination."""
        out: dict[str, list[dict[str, Any]]] = {cid: [] for cid in chembl_ids}
        unique_ids = sorted(set(chembl_ids))
        for i in range(0, len(unique_ids), 40):
            chunk = unique_ids[i : i + 40]
            joined = ",".join(chunk)
            offset = 0
            limit = 500
            while True:
                url = (
                    f"{CHEMBL_BASE_URL}/mechanism.json?"
                    f"molecule_chembl_id__in={urllib.parse.quote(joined)}&limit={limit}&offset={offset}"
                )
                res = self._fetch_json(namespace="chembl", url=url, timeout=20, retries=2)
                mechs = res.get("mechanisms") or []
                for mech in mechs:
                    cid = mech.get("molecule_chembl_id")
                    if cid:
                        out.setdefault(cid, []).append(mech)
                page_meta = res.get("page_meta") or {}
                if not page_meta.get("next") or not mechs:
                    break
                offset += limit
        return out

    def chembl_targets_by_uniprot(self, uniprot_id: str) -> list[dict[str, Any]]:
        url = (
            f"{CHEMBL_BASE_URL}/target.json?"
            f"target_components__accession={urllib.parse.quote(uniprot_id)}&limit=20"
        )
        res = self._fetch_json(namespace="chembl", url=url)
        return res.get("targets", [])

    # ------------------------------------------------------------------
    # ClinicalTrials.gov API v2
    # ------------------------------------------------------------------
    def ctgov_search(
        self,
        *,
        condition: str,
        intervention: str,
        page_size: int = 25,
        max_studies: int = 50,
    ) -> dict[str, Any]:
        studies_out: list[dict[str, Any]] = []
        total_count = 0
        page_token: str | None = None
        intr_lower = intervention.strip().lower()

        while len(studies_out) < max_studies:
            q_params: dict[str, str] = {
                "query.cond": condition,
                "query.intr": intervention,
                "fields": "NCTId,BriefTitle,OverallStatus,Phase,StartDate,ArmsInterventionsModule",
                "countTotal": "true",
                "pageSize": str(min(page_size, max_studies - len(studies_out))),
            }
            if page_token:
                q_params["pageToken"] = page_token
            url = f"{CTGOV_BASE_URL}?{urllib.parse.urlencode(q_params)}"
            res = self._fetch_json(namespace="ctgov_v2", url=url)
            if total_count == 0:
                total_count = int(res.get("totalCount", 0))
            batch = res.get("studies") or []
            for study in batch:
                ps = study.get("protocolSection", {})
                ident = ps.get("identificationModule", {})
                status_mod = ps.get("statusModule", {})
                design = ps.get("designModule", {})
                arm_mod = ps.get("armsInterventionsModule") or {}
                raw_intrs = arm_mod.get("interventions") or []
                intr_labels = [
                    f"{i.get('type', 'OTHER')}:{i.get('name', '')}".strip(":")
                    for i in raw_intrs
                    if i.get("name")
                ]
                drug_intr_match = any(
                    (i.get("type") or "").upper() in ("DRUG", "BIOLOGICAL", "COMBINATION_PRODUCT", "DIETARY_SUPPLEMENT")
                    and intr_lower in str(i.get("name") or "").lower()
                    for i in raw_intrs
                )
                studies_out.append(
                    {
                        "nct_id": ident.get("nctId", ""),
                        "brief_title": ident.get("briefTitle", ""),
                        "overall_status": status_mod.get("overallStatus", ""),
                        "phases": design.get("phases", []),
                        "start_date": (status_mod.get("startDateStruct") or {}).get("date", ""),
                        "interventions": intr_labels[:8],
                        "is_drug_intervention_match": drug_intr_match,
                    }
                )
            page_token = res.get("nextPageToken")
            if not page_token or not batch:
                break

        return {
            "total_count": max(total_count, len(studies_out)),
            "studies": studies_out,
        }

    def ctgov_get_study(self, nct_id: str) -> dict[str, Any] | None:
        params = urllib.parse.urlencode(
            {"fields": "NCTId,BriefTitle,OverallStatus,ConditionsModule,ArmsInterventionsModule"}
        )
        url = f"{CTGOV_BASE_URL}/{urllib.parse.quote(nct_id)}?{params}"
        try:
            return self._fetch_json(namespace="ctgov", url=url)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise

    # ------------------------------------------------------------------
    # Europe PMC Open Access subset (SA-compatible CC0 / CC BY / CC BY-SA ONLY)
    # ------------------------------------------------------------------
    def _ncbi_pmc_fetch_article(self, pmcid: str) -> dict[str, Any]:
        """Fetch PMC JATS XML from NCBI EFetch, verify exact <license>, and cache under SA-checked namespace."""
        pid = pmcid.strip().upper()
        if not pid.startswith("PMC"):
            return {"found": False, "identifier": pid, "license": None, "source_kind": "none", "text": ""}
        cache_file = self._cache_path("ncbi_pmc_sa_v1", pid)
        if cache_file is not None and cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))
        url = f"{NCBI_PMC_EFETCH_URL}?" + urllib.parse.urlencode({"db": "pmc", "id": pid, "retmode": "xml"})
        try:
            self._throttle("eutils.ncbi.nlm.nih.gov")
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw_bytes = resp.read()
            raw_xml = raw_bytes.decode("utf-8", errors="replace")
            raw_sha = hashlib.sha256(raw_bytes).hexdigest()
            with self._lock:
                self._response_hashes[f"ncbi_pmc_sa_v1:{pid}"] = {
                    "namespace": "ncbi_pmc_sa_v1",
                    "url": url[:200],
                    "sha256": raw_sha,
                }
            lic = extract_license_from_jats_xml(raw_xml)
            m_title = re.search(r"<article-title[^>]*>(.*?)</article-title>", raw_xml, re.IGNORECASE | re.DOTALL)
            title = strip_xml_tags(m_title.group(1)) if m_title else ""
            if not is_sa_compatible_epmc_license(lic):
                out = {
                    "found": False,
                    "identifier": pid,
                    "pmcid": pid,
                    "title": title,
                    "license": lic,
                    "license_rejected": True,
                    "raw_xml_sha256": raw_sha,
                    "source_kind": "license_incompatible",
                    "text": "",
                }
            else:
                plain = strip_xml_tags(raw_xml)
                out = {
                    "found": bool(plain),
                    "identifier": pid,
                    "pmcid": pid,
                    "title": title,
                    "license": lic,
                    "license_rejected": False,
                    "raw_xml_sha256": raw_sha,
                    "source_kind": "ncbi_pmc_jats_xml",
                    "text": plain,
                }
            if cache_file is not None:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
            return out
        except Exception:
            return {"found": False, "identifier": pid, "license": None, "source_kind": "error", "text": ""}

    def europepmc_oa_search(self, *, condition_term: str, drug_name: str, page_size: int = 5) -> dict[str, Any]:
        # Fast exact-subset check: if cached unfiltered OA query had 0 hits, SA-compatible subset also has 0 hits
        legacy_q = f'TITLE_ABS:"{condition_term}" AND TITLE_ABS:"{drug_name}" AND OPEN_ACCESS:Y'
        legacy_url = f"{EUROPEPMC_URL}?" + urllib.parse.urlencode(
            {"query": legacy_q, "format": "json", "resultType": "lite", "pageSize": str(page_size)}
        )
        legacy_cpath = self._cache_path("europepmc_v2", f"GET:{legacy_url}:")
        legacy_cached: dict[str, Any] | None = None
        if legacy_cpath is not None and legacy_cpath.exists():
            legacy_cached = json.loads(legacy_cpath.read_text(encoding="utf-8"))
            if int(legacy_cached.get("hitCount", 0)) == 0:
                return {
                    "hit_count": 0,
                    "sample_hits": [],
                    "excluded_non_sa_count": 0,
                    "license_filter": "SA_COMPATIBLE_ONLY (CC0, CC BY, CC BY-SA)",
                    "status": "ok",
                }

        query = (
            f'TITLE_ABS:"{condition_term}" AND TITLE_ABS:"{drug_name}" AND OPEN_ACCESS:Y '
            f'AND (LICENSE:"cc by" OR LICENSE:"cc0" OR LICENSE:"cc by-sa")'
        )
        params = urllib.parse.urlencode(
            {
                "query": query,
                "format": "json",
                "resultType": "core",
                "pageSize": str(max(page_size, 5)),
            }
        )
        url = f"{EUROPEPMC_URL}?{params}"
        try:
            res = self._fetch_json(namespace="europepmc_sa_v3", url=url, timeout=8, retries=1)
        except Exception:
            # Resilient fallback: if EBI search times out and we have cached PMCIDs, verify EVERY PMCID's exact
            # JATS <license> via NCBI PMC EFetch and hard-drop any non-SA article (never pass unverified OA hits!)
            if legacy_cached is not None:
                verified_hits: list[dict[str, Any]] = []
                excluded_nc = 0
                for item in (legacy_cached.get("resultList") or {}).get("result", []):
                    pmcid = str(item.get("pmcid") or "").strip().upper()
                    if not pmcid.startswith("PMC"):
                        excluded_nc += 1
                        continue
                    ncbi = self._ncbi_pmc_fetch_article(pmcid)
                    if ncbi.get("found") and is_sa_compatible_epmc_license(ncbi.get("license")):
                        verified_hits.append(
                            {
                                "pmid": item.get("pmid"),
                                "pmcid": pmcid,
                                "title": item.get("title", "") or ncbi.get("title", ""),
                                "pub_year": item.get("pubYear"),
                                "journal": item.get("journalTitle", ""),
                                "license": ncbi.get("license"),
                                "license_verified_via": "ncbi_pmc_jats_xml",
                            }
                        )
                        if len(verified_hits) >= page_size:
                            break
                    else:
                        excluded_nc += 1
                return {
                    "hit_count": len(verified_hits),
                    "sample_hits": verified_hits,
                    "excluded_non_sa_count": excluded_nc,
                    "license_filter": "SA_COMPATIBLE_ONLY (CC0, CC BY, CC BY-SA; NCBI PMC JATS verified)",
                    "status": "ok_ncbi_fallback",
                }
            return {
                "hit_count": None,
                "sample_hits": [],
                "status": "timeout_or_error",
                "license_filter": "SA_COMPATIBLE_ONLY",
            }
        hits = []
        excluded_nc = 0
        for item in (res.get("resultList") or {}).get("result", []):
            lic = item.get("license")
            if not is_sa_compatible_epmc_license(lic):
                excluded_nc += 1
                continue
            hits.append(
                {
                    "pmid": item.get("pmid"),
                    "pmcid": item.get("pmcid"),
                    "title": item.get("title", ""),
                    "pub_year": item.get("pubYear"),
                    "journal": item.get("journalTitle", ""),
                    "license": lic,
                }
            )
            if len(hits) >= page_size:
                break
        return {
            "hit_count": int(res.get("hitCount", 0)),
            "sample_hits": hits,
            "excluded_non_sa_count": excluded_nc,
            "license_filter": "SA_COMPATIBLE_ONLY (CC0, CC BY, CC BY-SA)",
            "status": "ok",
        }

    # ------------------------------------------------------------------
    # openFDA Drug Label API (CC0 1.0) — Boxed Warning & DEA Schedule
    # ------------------------------------------------------------------
    def openfda_drug_label(self, drug_name: str) -> dict[str, Any]:
        """Look up FDA boxed warning and DEA controlled-substance schedule from openFDA."""
        clean = drug_name.strip().upper().replace('"', "")
        if not clean:
            return {"found": False, "has_boxed_warning": None, "dea_schedule": "unlisted_in_fda_label"}

        queries = [
            f'openfda.generic_name.exact:"{clean}"',
            f'openfda.substance_name.exact:"{clean}"',
            f'openfda.generic_name:"{clean}"',
        ]
        best_rec: dict[str, Any] | None = None
        match_kind = "none"
        had_non_404_error = False

        for raw_q in queries:
            url = f"{OPENFDA_LABEL_URL}?search={urllib.parse.quote(raw_q)}&limit=10"
            try:
                res = self._fetch_json(namespace="openfda_v2", url=url, timeout=12, retries=2)
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    continue
                had_non_404_error = True
                continue
            except Exception:
                had_non_404_error = True
                continue
            results = res.get("results") or []
            cand, kind = select_best_openfda_label(results, clean)
            if cand is not None and kind == "single_agent":
                best_rec, match_kind = cand, kind
                break
            if cand is not None and best_rec is None:
                best_rec, match_kind = cand, kind

        if best_rec is None:
            return {
                "found": False,
                "has_boxed_warning": None,
                "dea_schedule": "lookup_error" if had_non_404_error else "unlisted_in_fda_label",
                "match_kind": "none",
            }

        bw_list = best_rec.get("boxed_warning") or []
        has_bw = len(bw_list) > 0
        bw_excerpt = (str(bw_list[0])[:180].strip() + "…") if has_bw else ""
        if match_kind == "combination_only" and bw_excerpt:
            bw_excerpt = f"[Combo-product FDA label only] {bw_excerpt}"

        schedule = parse_openfda_dea_schedule(best_rec)

        return {
            "found": True,
            "has_boxed_warning": has_bw,
            "boxed_warning_excerpt": bw_excerpt,
            "dea_schedule": schedule,
            "effective_time": best_rec.get("effective_time", ""),
            "match_kind": match_kind,
            "matched_generic_name": ((best_rec.get("openfda") or {}).get("generic_name") or [""])[0],
        }

    # ------------------------------------------------------------------
    # B3DB Blood-Brain Barrier dataset (CC0 1.0)
    # ------------------------------------------------------------------
    def _ensure_b3db_loaded(self) -> None:
        if hasattr(self, "_b3db_cache") and hasattr(self, "_b3db_smiles_cache"):
            return
        tsv_path = (self.cache_dir / "B3DB_classification.tsv") if self.cache_dir else None
        if tsv_path is not None and tsv_path.exists():
            raw_bytes = tsv_path.read_bytes()
            raw_text = raw_bytes.decode("utf-8", errors="replace")
        else:
            req = urllib.request.Request(B3DB_TSV_URL, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw_bytes = resp.read()
            raw_text = raw_bytes.decode("utf-8", errors="replace")
            if tsv_path is not None:
                tsv_path.parent.mkdir(parents=True, exist_ok=True)
                tsv_path.write_bytes(raw_bytes)
        self._b3db_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        by_name, by_smiles = parse_b3db_tsv(raw_text)
        self._b3db_cache = by_name  # type: ignore[attr-defined]
        self._b3db_smiles_cache = by_smiles  # type: ignore[attr-defined]

    def load_b3db_index(self) -> dict[str, dict[str, Any]]:
        """Download and cache B3DB_classification.tsv (CC0 1.0) indexed by lowercase compound name."""
        self._ensure_b3db_loaded()
        return self._b3db_cache  # type: ignore[attr-defined]

    def lookup_b3db(self, *, name: str = "", smiles: str | None = None) -> dict[str, Any]:
        """Look up B3DB BBB+/BBB- & logBB preferring exact SMILES match then compound name."""
        self._ensure_b3db_loaded()
        by_smiles: dict[str, dict[str, Any]] = self._b3db_smiles_cache  # type: ignore[attr-defined]
        by_name: dict[str, dict[str, Any]] = self._b3db_cache  # type: ignore[attr-defined]
        if smiles:
            hit = by_smiles.get(smiles.strip())
            if hit:
                return hit
        if name:
            hit = by_name.get(name.strip().lower())
            if hit:
                return hit
        return {}

    # ------------------------------------------------------------------
    # AlphaFold DB v6 & RCSB PDB Structure Lookup (CC BY 4.0 / CC0)
    # ------------------------------------------------------------------
    def alphafold_prediction(self, uniprot_id: str) -> dict[str, Any] | None:
        url = f"{ALPHAFOLD_API_URL}/{urllib.parse.quote(uniprot_id)}"
        try:
            res = self._fetch_json(namespace="alphafold", url=url, timeout=15, retries=2)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            return None
        except Exception:
            return None
        if not isinstance(res, list) or not res:
            return None
        # Prefer exact canonical UniProt accession over isoform/fragment predictions
        rec = res[0]
        for cand in res:
            if (cand.get("uniprotAccession") or "").upper() == uniprot_id.upper():
                rec = cand
                break
        returned_up = str(rec.get("uniprotAccession") or uniprot_id)
        entry_id = str(rec.get("entryId") or "")
        is_isoform = returned_up.upper() != uniprot_id.upper() or (
            "-F1" in entry_id and f"AF-{uniprot_id}-F1".upper() != entry_id.upper()
        )
        return {
            "entry_id": entry_id,
            "uniprot": returned_up,
            "requested_uniprot": uniprot_id,
            "is_isoform_or_fragment": is_isoform,
            "length": rec.get("sequenceEnd"),
            "mean_plddt": rec.get("globalMetricValue"),
            "frac_very_high": rec.get("fractionPlddtVeryHigh"),
            "frac_confident": rec.get("fractionPlddtConfident"),
            "frac_low": rec.get("fractionPlddtLow"),
            "frac_very_low": rec.get("fractionPlddtVeryLow"),
            "cif_url": rec.get("cifUrl", ""),
            "pdb_url": rec.get("pdbUrl", ""),
        }

    def rcsb_pdb_count(self, uniprot_id: str) -> int:
        body = {
            "query": {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
                    "operator": "exact_match",
                    "value": uniprot_id,
                },
            },
            "return_type": "entry",
            "request_options": {"return_counts": True},
        }
        try:
            res = self._fetch_json(
                namespace="rcsb",
                url=RCSB_SEARCH_URL,
                method="POST",
                body_obj=body,
                timeout=15,
                retries=2,
            )
            return int(res.get("total_count", 0))
        except Exception:
            return 0

    def rcsb_pdb_entries(self, uniprot_id: str, limit: int = 8) -> list[str]:
        """Return top experimental RCSB PDB entry IDs for a UniProt accession."""
        body = {
            "query": {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
                    "operator": "exact_match",
                    "value": uniprot_id,
                },
            },
            "return_type": "entry",
            "request_options": {"paginate": {"start": 0, "rows": limit}},
        }
        try:
            res = self._fetch_json(
                namespace="rcsb_ids",
                url=RCSB_SEARCH_URL,
                method="POST",
                body_obj=body,
                timeout=15,
                retries=2,
            )
            return [r["identifier"] for r in (res.get("result_set") or []) if r.get("identifier")]
        except Exception:
            return []

    # ------------------------------------------------------------------
    # Open Targets Target Qualification (gnomAD Constraint, Brain Expr, Paralogs, Mouse KO)
    # ------------------------------------------------------------------
    def open_targets_qualification(self, ensembl_id: str) -> dict[str, Any]:
        """Fetch targetClass, gnomAD constraint, adult GTEx brain TPM, paralogs, and mousePhenotypes.

        Broad DepMap is intentionally omitted (Option 2 licence decision, 2026-12-09) so all board
        outputs remain cleanly CC BY-SA 4.0 without Non-Commercial restrictions.
        """
        q = """
        query TargetQual($id: String!) {
          target(ensemblId: $id) {
            id
            approvedSymbol
            targetClass { label level }
            geneticConstraint { constraintType oeUpper oe score }
            prioritisation { items { key value } }
            safetyLiabilities { event biosamples { tissueLabel } }
            pathways { pathwayId pathway topLevelTerm }
            homologues {
              homologyType
              targetGeneId
              targetGeneSymbol
              speciesId
              queryPercentageIdentity
              targetPercentageIdentity
            }
            baselineExpression(page: {index: 0, size: 2000}) {
              count
              rows {
                datasourceId
                unit
                median
                tissueBiosampleFromSource
              }
            }
            mousePhenotypes {
              modelPhenotypeLabel
              modelPhenotypeClasses { label }
            }
          }
        }
        """
        res = self._fetch_json(
            namespace="opentargets_qual_v3",
            url=OPEN_TARGETS_URL,
            method="POST",
            body_obj={"query": q, "variables": {"id": ensembl_id}},
        )
        return res.get("data", {}).get("target") or {}

    # ------------------------------------------------------------------
    # openFDA FAERS Psychiatric & Cardiac Safety Signals (CC0)
    # ------------------------------------------------------------------
    def openfda_faers_reactions(self, drug_name: str, *, limit: int = 25) -> dict[str, Any]:
        """Query openFDA FAERS top MedDRA adverse reactions split into exact psychiatric vs cardiac PTs.

        Queries BOTH `patient.drug.openfda.generic_name` and `patient.drug.medicinalproduct` so
        drugs reported across either/both fields (including withdrawn drugs without active SPL labels
        such as BEPRIDIL) are captured without under-counting. When both fields have rows, prefers
        openFDA's native deduplicated OR-union query and falls back to summing per-PT counts labeled
        `summed_upper_bound`.
        """
        clean = re.sub(r"[^A-Za-z0-9 \-]", "", (drug_name or "").strip()).upper()
        if not clean:
            return {
                "queried": False,
                "found": False,
                "matched_fields": [],
                "count_mode": "none",
                "top_reactions": [],
                "psychiatric_signals": [],
                "cardiac_signals": [],
            }

        field_generic = "patient.drug.openfda.generic_name"
        field_mp = "patient.drug.medicinalproduct"
        search_fields = (
            ("openfda_faers_v2", field_generic, f'{field_generic}:"{clean}"'),
            ("openfda_faers_mp_v2", field_mp, f'{field_mp}:"{clean}"'),
        )
        fetch_limit = max(int(limit), 50)
        rows_by_field: dict[str, list[dict[str, Any]]] = {}
        matched_fields: list[str] = []
        last_err: str | None = None

        def _query_expr(ns: str, expr: str) -> list[dict[str, Any]]:
            nonlocal last_err
            url = (
                f"{OPENFDA_FAERS_URL}?"
                + urllib.parse.urlencode(
                    {
                        "search": expr,
                        "count": "patient.reaction.reactionmeddrapt.exact",
                        "limit": str(fetch_limit),
                    }
                )
            )
            try:
                res = self._fetch_json(namespace=ns, url=url, timeout=15, retries=2)
                return [
                    {"term": str(r.get("term", "")).strip().upper(), "count": int(r.get("count", 0))}
                    for r in (res.get("results") or [])
                    if str(r.get("term", "")).strip()
                ]
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    last_err = f"HTTP {exc.code}"
                return []
            except Exception as exc:
                last_err = str(exc)
                return []

        for ns, field_name, search_expr in search_fields:
            cand = _query_expr(ns, search_expr)
            if cand:
                rows_by_field[field_name] = cand
                matched_fields.append(field_name)

        if not matched_fields:
            out: dict[str, Any] = {
                "queried": True,
                "found": False,
                "drug_query": clean,
                "matched_fields": [],
                "count_mode": "none",
                "top_reactions": [],
                "psychiatric_signals": [],
                "cardiac_signals": [],
            }
            if last_err:
                out["error"] = last_err
            return out

        count_mode = "single_field"
        if len(matched_fields) == 1:
            rows = rows_by_field[matched_fields[0]]
        else:
            union_expr = f'{field_generic}:"{clean}" OR {field_mp}:"{clean}"'
            union_rows = _query_expr("openfda_faers_union_v2", union_expr)
            # Guard: only accept deduplicated union if every single-field count is <= union count
            # (or term didn't appear in union); otherwise fall back to upper-bound sum across both fields.
            union_map = {r["term"]: r["count"] for r in union_rows}
            single_max: dict[str, int] = {}
            for flist in rows_by_field.values():
                for r in flist:
                    single_max[r["term"]] = max(single_max.get(r["term"], 0), r["count"])
            union_valid = bool(union_rows) and all(
                union_map.get(t, cnt) >= cnt for t, cnt in single_max.items() if t in union_map
            )
            if union_valid:
                merged_map = dict(union_map)
                for t, cnt in single_max.items():
                    if t not in merged_map:
                        merged_map[t] = cnt
                rows = [
                    {"term": t, "count": c}
                    for t, c in sorted(merged_map.items(), key=lambda kv: (-kv[1], kv[0]))
                ]
                count_mode = "deduplicated_union"
            else:
                summed: dict[str, int] = {}
                for flist in rows_by_field.values():
                    for r in flist:
                        summed[r["term"]] = summed.get(r["term"], 0) + r["count"]
                rows = [
                    {"term": t, "count": c}
                    for t, c in sorted(summed.items(), key=lambda kv: (-kv[1], kv[0]))
                ]
                count_mode = "summed_upper_bound"

        psych_hits, cardiac_hits = classify_faers_reactions(rows)
        return {
            "queried": True,
            "found": True,
            "drug_query": clean,
            "matched_fields": matched_fields,
            "count_mode": count_mode,
            "top_reactions": rows[: max(int(limit), 100)],
            "psychiatric_signals": psych_hits,
            "cardiac_signals": cardiac_hits,
        }

    def openfda_faers_pt_count(self, drug_name: str, reaction_pt: str) -> dict[str, Any]:
        """Query exact deduplicated openFDA FAERS report count for a single MedDRA PT.

        Used as a fallback for high-volume drugs (e.g. PREGABALIN) where real psychiatric or
        cardiac signals (>= 10 reports, e.g. TACHYCARDIA = 2,282) rank outside openFDA's
        top-100 `count=` bucket.
        """
        clean_drug = re.sub(r"[^A-Za-z0-9 \-]", "", (drug_name or "").strip()).upper()
        clean_pt = re.sub(r"[^A-Za-z0-9 \-/(),']", "", (reaction_pt or "").strip()).upper()
        if not clean_drug or not clean_pt:
            return {"queried": False, "found": False, "count": 0, "drug_query": clean_drug, "term": clean_pt}
        expr = (
            f'(patient.drug.openfda.generic_name:"{clean_drug}" '
            f'OR patient.drug.medicinalproduct:"{clean_drug}") '
            f'AND patient.reaction.reactionmeddrapt.exact:"{clean_pt}"'
        )
        url = f"{OPENFDA_FAERS_URL}?" + urllib.parse.urlencode({"search": expr, "limit": "1"})
        try:
            res = self._fetch_json(namespace="openfda_faers_pt_v1", url=url, timeout=15, retries=2)
            total = int(((res.get("meta") or {}).get("results") or {}).get("total", 0))
            return {
                "queried": True,
                "found": total > 0,
                "count": total,
                "drug_query": clean_drug,
                "term": clean_pt,
            }
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return {"queried": True, "found": False, "count": 0, "drug_query": clean_drug, "term": clean_pt}
            return {
                "queried": False,
                "found": False,
                "count": 0,
                "drug_query": clean_drug,
                "term": clean_pt,
                "error": f"HTTP {exc.code}",
            }
        except Exception as exc:
            return {
                "queried": False,
                "found": False,
                "count": 0,
                "drug_query": clean_drug,
                "term": clean_pt,
                "error": str(exc),
            }

    def openfda_faers_ddi_pair_count(
        self,
        drug_a: str,
        drug_b: str,
        reaction_pt: str | None = None,
    ) -> dict[str, Any]:
        """Query openFDA FAERS two-drug co-administration report count (optional MedDRA PT).

        Closes the single-drug-only FAERS DDI verification gap (Charter v3.1 Section 5).
        Always attaches an explicit spontaneous-report disproportionality caveat:
        FAERS counts have no exposed denominator and suffer indication/notoriety confounding.
        """
        clean_a = re.sub(r"[^A-Za-z0-9 \-]", "", (drug_a or "").strip()).upper()
        clean_b = re.sub(r"[^A-Za-z0-9 \-]", "", (drug_b or "").strip()).upper()
        clean_pt = re.sub(r"[^A-Za-z0-9 \-/(),']", "", (reaction_pt or "").strip()).upper() if reaction_pt else ""
        caveat = (
            "Spontaneous-report FAERS co-administration count only (no denominator, indication "
            "confounding, notoriety/Weber bias; hypothesis flag — does NOT establish causation or DDI incidence)."
        )
        if not clean_a or not clean_b:
            return {
                "queried": False,
                "found": False,
                "count": 0,
                "drug_a": clean_a,
                "drug_b": clean_b,
                "term": clean_pt or None,
                "caveat": caveat,
            }
        expr = (
            f'(patient.drug.openfda.generic_name:"{clean_a}" OR patient.drug.medicinalproduct:"{clean_a}") '
            f'AND (patient.drug.openfda.generic_name:"{clean_b}" OR patient.drug.medicinalproduct:"{clean_b}")'
        )
        if clean_pt:
            expr += f' AND patient.reaction.reactionmeddrapt.exact:"{clean_pt}"'
        url = f"{OPENFDA_FAERS_URL}?" + urllib.parse.urlencode({"search": expr, "limit": "1"})
        try:
            res = self._fetch_json(namespace="openfda_faers_ddi_v1", url=url, timeout=15, retries=2)
            total = int(((res.get("meta") or {}).get("results") or {}).get("total", 0))
            return {
                "queried": True,
                "found": total > 0,
                "count": total,
                "drug_a": clean_a,
                "drug_b": clean_b,
                "term": clean_pt or None,
                "caveat": caveat,
            }
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return {
                    "queried": True,
                    "found": False,
                    "count": 0,
                    "drug_a": clean_a,
                    "drug_b": clean_b,
                    "term": clean_pt or None,
                    "caveat": caveat,
                }
            return {
                "queried": False,
                "found": False,
                "count": 0,
                "drug_a": clean_a,
                "drug_b": clean_b,
                "term": clean_pt or None,
                "caveat": caveat,
                "error": f"HTTP {exc.code}",
            }
        except Exception as exc:
            return {
                "queried": False,
                "found": False,
                "count": 0,
                "drug_a": clean_a,
                "drug_b": clean_b,
                "term": clean_pt or None,
                "caveat": caveat,
                "error": str(exc),
            }

    # ------------------------------------------------------------------
    # ClinicalTrials.gov Full Study (including resultsSection for quote verification)
    # ------------------------------------------------------------------
    def ctgov_study_full(self, nct_id: str) -> dict[str, Any] | None:
        """Fetch full CT.gov v2 study JSON including protocolSection and resultsSection."""
        clean = (nct_id or "").strip().upper()
        if not re.match(r"^NCT\d{8}$", clean):
            return None
        url = f"{CTGOV_BASE_URL}/{clean}"
        try:
            return self._fetch_json(namespace="ctgov_full_v1", url=url, timeout=18, retries=2)
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Europe PMC Full-Text XML / Abstract Fetcher (SA-compatible licenses ONLY)
    # ------------------------------------------------------------------
    def europepmc_article_text(self, identifier: str) -> dict[str, Any]:
        """Fetch SA-compatible (CC0/CC BY/CC BY-SA) full-text XML or abstract text from Europe PMC."""
        ident = (identifier or "").strip().upper()
        if not ident:
            return {"found": False, "source_kind": "none", "text": "", "license": None}

        # 1) Always verify per-article license first (Europe PMC core, falling back to NCBI PMC JATS XML)
        query = f"PMCID:{ident}" if ident.startswith("PMC") else f"EXT_ID:{ident}"
        meta_url = f"{EUROPEPMC_URL}?query={urllib.parse.quote(query)}&format=json&resultType=core&pageSize=1"
        try:
            res = self._fetch_json(namespace="epmc_core_v2", url=meta_url, timeout=8, retries=1)
        except Exception:
            if ident.startswith("PMC"):
                return self._ncbi_pmc_fetch_article(ident)
            return {"found": False, "identifier": ident, "source_kind": "error", "text": "", "license": None}
        items = (res.get("resultList") or {}).get("result") or []
        if not items:
            return {"found": False, "identifier": ident, "source_kind": "none", "text": "", "license": None}
        it = items[0]
        lic = it.get("license")
        if not is_sa_compatible_epmc_license(lic):
            return {
                "found": False,
                "identifier": ident,
                "pmid": it.get("pmid"),
                "pmcid": it.get("pmcid"),
                "title": it.get("title", ""),
                "license": lic,
                "license_rejected": True,
                "source_kind": "license_incompatible",
                "text": "",
            }

        # 2) Try open-access JATS fullTextXML for SA-compatible PMCIDs
        pmcid = str(it.get("pmcid") or (ident if ident.startswith("PMC") else "")).strip().upper()
        if pmcid.startswith("PMC"):
            cache_file = self._cache_path("epmc_fullxml_sa_v2", pmcid)
            if cache_file is not None and cache_file.exists():
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                if cached.get("found") and is_sa_compatible_epmc_license(cached.get("license")):
                    return cached
            url = f"{EUROPEPMC_REST_BASE}/{urllib.parse.quote(pmcid)}/fullTextXML"
            try:
                self._throttle("www.ebi.ac.uk")
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    raw_bytes = resp.read()
                raw_xml = raw_bytes.decode("utf-8", errors="replace")
                plain = strip_xml_tags(raw_xml)
                out = {
                    "found": bool(plain),
                    "identifier": ident,
                    "pmid": it.get("pmid"),
                    "pmcid": pmcid,
                    "title": it.get("title", ""),
                    "license": lic,
                    "raw_xml_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                    "source_kind": "full_text_xml",
                    "text": plain,
                }
                if cache_file is not None:
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    cache_file.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
                return out
            except Exception:
                pass

        # 3) Fallback: SA-compatible title + abstract from core metadata
        parts = [str(it.get("title") or ""), strip_xml_tags(str(it.get("abstractText") or ""))]
        combined = " ".join(p for p in parts if p).strip()
        return {
            "found": bool(combined),
            "identifier": ident,
            "pmid": it.get("pmid"),
            "pmcid": it.get("pmcid"),
            "title": it.get("title", ""),
            "license": lic,
            "source_kind": "title_and_abstract",
            "text": combined,
        }

    # ------------------------------------------------------------------
    # UniProt REST API (CC BY 4.0) — Domain & Transmembrane Boundaries + Sequence
    # ------------------------------------------------------------------
    def uniprot_entry(self, uniprot_id: str) -> dict[str, Any] | None:
        url = f"https://rest.uniprot.org/uniprotkb/{urllib.parse.quote(uniprot_id)}.json"
        try:
            res = self._fetch_json(namespace="uniprot", url=url, timeout=20, retries=2)
        except Exception:
            return None
        seq = (res.get("sequence") or {}).get("value") or ""
        domains = []
        tm_regions = []
        for feat in res.get("features") or []:
            ftype = feat.get("type")
            loc = feat.get("location") or {}
            start = (loc.get("start") or {}).get("value")
            end = (loc.get("end") or {}).get("value")
            if ftype == "Domain" and start and end:
                domains.append(
                    {
                        "name": feat.get("description", "Domain"),
                        "start": int(start),
                        "end": int(end),
                    }
                )
            elif ftype == "Transmembrane" and start and end:
                tm_regions.append({"start": int(start), "end": int(end)})
        return {
            "uniprot": uniprot_id,
            "length": len(seq),
            "sequence": seq,
            "domains": domains,
            "tm_count": len(tm_regions),
            "tm_span": (
                {"start": min(t["start"] for t in tm_regions), "end": max(t["end"] for t in tm_regions)}
                if tm_regions
                else None
            ),
        }

    # ------------------------------------------------------------------
    # ChEMBL Small-Molecule Clinical / Approved Library Pager
    # ------------------------------------------------------------------
    def chembl_clinical_small_molecules(self, *, min_phase: int = 3, max_records: int = 4000) -> list[dict[str, Any]]:
        """Fetch approved / Phase-3 small molecules with precomputed physicochemical descriptors."""
        molecules: list[dict[str, Any]] = []
        limit = 100
        offset = 0
        fields = (
            "molecule_chembl_id,pref_name,max_phase,withdrawn_flag,oral,black_box_warning,"
            "molecule_structures,molecule_properties,molecule_hierarchy,atc_classifications"
        )
        while len(molecules) < max_records:
            url = (
                f"{CHEMBL_BASE_URL}/molecule.json?"
                f"max_phase__gte={min_phase}&molecule_type=Small%20molecule"
                f"&withdrawn_flag=false&molecule_properties__mw_freebase__lte=550"
                f"&only={fields}&limit={limit}&offset={offset}"
            )
            res = self._fetch_json(namespace="chembl_lib_v3", url=url, timeout=30, retries=3)
            batch = res.get("molecules") or []
            if not batch:
                break
            molecules.extend(batch)
            page_meta = res.get("page_meta") or {}
            if not page_meta.get("next"):
                break
            offset += limit
        return molecules[:max_records]


_SALT_MODIFIER_WORDS: frozenset[str] = frozenset(
    {
        "HYDROCHLORIDE",
        "HCL",
        "HYDROBROMIDE",
        "HBR",
        "CITRATE",
        "ACETATE",
        "MALEATE",
        "MESYLATE",
        "TARTRATE",
        "SUCCINATE",
        "HEMIHYDRATE",
        "ANHYDROUS",
        "SULFATE",
        "SODIUM",
        "POTASSIUM",
        "CALCIUM",
        "FUMARATE",
        "SESQUIFUMARATE",
        "BITARTRATE",
        "VALERATE",
        "CYPIONATE",
        "PHOSPHATE",
        "DIPHOSPHATE",
        "ORAL",
        "EXTENDED-RELEASE",
        "DELAYED-RELEASE",
        "SOLUTION",
        "TABLET",
        "TABLETS",
        "CAPSULE",
        "CAPSULES",
        "CREAM",
        "INJECTION",
    }
)

_DEA_NEGATION_RE = re.compile(
    r"\b(?:is|are|was|were)\s+not\s+(?:a\s+)?(?:federal\s+)?(?:controlled|scheduled)\b"
    r"|\bnot\s+(?:a\s+)?(?:controlled|scheduled)\s+(?:substance|drug)\b"
    r"|\bnon[-\s]?controlled\b",
    re.IGNORECASE,
)
_DEA_PENDING_RE = re.compile(r"\bschedule\s+to\s+be\s+determined\b", re.IGNORECASE)
_DEA_SCHEDULE_RE = re.compile(r"(?<!not\s)(?<!not\sa\s)\bSchedule\s+(I{1,3}|IV|V)\b", re.IGNORECASE)

_B3DB_GROUP_RANK: dict[str, int] = {"A": 0, "B": 1, "C": 2, "D": 3}

# Exact MedDRA Preferred Term (PT) allowlists (ZERO substring matching).
# Strictly disjoint: cardiac arrhythmias never leak into psychiatric_signals, and non-psychiatric
# terms containing 'DEPRESSION' (e.g. RESPIRATORY DEPRESSION, ELECTROCARDIOGRAM ST SEGMENT DEPRESSION)
# never match PSYCHIATRIC_FAERS_PTS.
PSYCHIATRIC_FAERS_PTS: frozenset[str] = frozenset(
    {
        "AGGRESSION",
        "AGITATION",
        "ANGER",
        "ANXIETY",
        "COMPLETED SUICIDE",
        "CONFUSIONAL STATE",
        "DELIRIUM",
        "DELUSION",
        "DEPRESSED MOOD",
        "DEPRESSION",
        "DEPRESSIVE SYMPTOM",
        "DISSOCIATION",
        "EMOTIONAL DISTRESS",
        "HALLUCINATION",
        "HALLUCINATION, AUDITORY",
        "HALLUCINATION, VISUAL",
        "HOMICIDAL IDEATION",
        "HOSTILITY",
        "HYPOMANIA",
        "IMPULSIVE BEHAVIOUR",
        "INSOMNIA",
        "INTENTIONAL SELF-INJURY",
        "IRRITABILITY",
        "MAJOR DEPRESSION",
        "MANIA",
        "MOOD ALTERED",
        "MOOD SWINGS",
        "NERVOUSNESS",
        "NIGHTMARE",
        "PANIC ATTACK",
        "PARANOIA",
        "POST-TRAUMATIC STRESS DISORDER",
        "PSYCHOTIC DISORDER",
        "RESTLESSNESS",
        "SELF-INJURIOUS IDEATION",
        "SLEEP DISORDER",
        "SOMNOLENCE",
        "SUICIDAL BEHAVIOUR",
        "SUICIDAL IDEATION",
        "SUICIDE ATTEMPT",
        "THINKING ABNORMAL",
    }
)

CARDIAC_FAERS_PTS: frozenset[str] = frozenset(
    {
        "ARRHYTHMIA",
        "ATRIAL FIBRILLATION",
        "ATRIOVENTRICULAR BLOCK",
        "ATRIOVENTRICULAR BLOCK COMPLETE",
        "BRADYCARDIA",
        "CARDIAC ARREST",
        "CARDIAC FAILURE",
        "CARDIO-RESPIRATORY ARREST",
        "ELECTROCARDIOGRAM QT PROLONGED",
        "LONG QT SYNDROME",
        "MYOCARDIAL INFARCTION",
        "PALPITATIONS",
        "SUDDEN CARDIAC DEATH",
        "SUDDEN DEATH",
        "SYNCOPE",
        "TACHYCARDIA",
        "TORSADE DE POINTES",
        "VENTRICULAR ARRHYTHMIA",
        "VENTRICULAR EXTRASYSTOLES",
        "VENTRICULAR FIBRILLATION",
        "VENTRICULAR TACHYCARDIA",
    }
)

assert PSYCHIATRIC_FAERS_PTS.isdisjoint(CARDIAC_FAERS_PTS)


def classify_faers_reactions(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition FAERS MedDRA PT rows into exact-match (psychiatric_signals, cardiac_signals)."""
    psych_hits: list[dict[str, Any]] = []
    cardiac_hits: list[dict[str, Any]] = []
    for r in rows or []:
        term = str(r.get("term") or "").strip().upper()
        if not term:
            continue
        if term in PSYCHIATRIC_FAERS_PTS:
            psych_hits.append({"term": term, "count": int(r.get("count", 0))})
        elif term in CARDIAC_FAERS_PTS:
            cardiac_hits.append({"term": term, "count": int(r.get("count", 0))})
    return psych_hits, cardiac_hits


def assess_lof_constraint_lethality(
    qual_raw: dict[str, Any] | None,
    *,
    loeuf_threshold: float = 0.35,
) -> dict[str, Any]:
    """Evaluate CC0 gnomAD v4 LOF constraint (LOEUF) + CC BY 4.0 IMPC mouse developmental lethality."""
    loeuf: float | None = None
    lethality = False
    if isinstance(qual_raw, dict):
        for gc in qual_raw.get("geneticConstraint") or []:
            if isinstance(gc, dict) and gc.get("constraintType") == "lof" and gc.get("oeUpper") is not None:
                try:
                    loeuf = round(float(gc["oeUpper"]), 3)
                except (TypeError, ValueError):
                    loeuf = None
                break
        for mp in qual_raw.get("mousePhenotypes") or []:
            if not isinstance(mp, dict):
                continue
            lbl = str(mp.get("modelPhenotypeLabel") or "").lower()
            classes = " ".join(
                str(c.get("label") or "").lower()
                for c in (mp.get("modelPhenotypeClasses") or [])
                if isinstance(c, dict)
            )
            if ("lethality" in lbl or "mortality" in classes) and (
                "embryonic" in lbl or "preweaning" in lbl or "perinatal" in lbl
            ):
                lethality = True
                break
    severe = bool(lethality and loeuf is not None and loeuf < loeuf_threshold)
    return {
        "gnomad_loeuf": loeuf,
        "mouse_lethality_flag": lethality,
        "severe_constraint_liability": severe,
    }

_PTSD_CIRCUIT_BRAIN_KEYWORDS: tuple[str, ...] = (
    "amygdala",
    "hippocampus",
    "anterior cingulate",
    "frontal cortex",
    "cortex",
    "hypothalamus",
)


def extract_chembl_research_codes(ch_mol: dict[str, Any] | None, *, exclude_name: str = "", limit: int = 2) -> list[str]:
    """Extract clean clinical research codes (e.g. GSK561679, BMS-562086) from a ChEMBL molecule record."""
    if not ch_mol:
        return []
    excl = re.sub(r"[^A-Z0-9]", "", (exclude_name or "").upper())
    seen_norm: set[str] = {excl} if excl else set()
    codes: list[str] = []
    for syn in ch_mol.get("molecule_synonyms") or []:
        stype = str(syn.get("syn_type") or "").upper()
        if stype != "RESEARCH_CODE":
            continue
        raw = str(syn.get("molecule_synonym") or "").strip()
        if not raw or len(raw) < 5 or len(raw) > 20 or "," in raw or " " in raw:
            continue
        # Must look like a structured alphanumeric code (letters + digits, e.g. GSK561679, BMS-562086)
        if not (re.search(r"[A-Za-z]", raw) and re.search(r"\d", raw)):
            continue
        norm = re.sub(r"[^A-Z0-9]", "", raw.upper())
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        codes.append(raw)
    # Prefer compact unhyphenated codes first (CT.gov often indexes GSK561679)
    codes.sort(key=lambda c: ("-" in c, len(c), c))
    return codes[:limit]


def extract_ctgov_primary_results(study: dict[str, Any] | None) -> dict[str, Any]:
    """Extract structured primary outcome measure title, p-values, and quote candidates from CT.gov resultsSection."""
    if not study or not study.get("hasResults"):
        return {
            "has_results": False,
            "primary_measure_title": "",
            "primary_measure_description": "",
            "p_values": [],
            "statistical_summary": "",
            "inferred_outcome": "no_results_posted",
            "quote_candidates": [],
        }
    rs = study.get("resultsSection") or {}
    measures = (rs.get("outcomeMeasuresModule") or {}).get("outcomeMeasures") or []
    primary = next((m for m in measures if str(m.get("type") or "").upper() == "PRIMARY"), None)
    if primary is None and measures:
        primary = measures[0]

    title = str((primary or {}).get("title") or "").strip()
    desc = str((primary or {}).get("description") or "").strip()
    analyses = (primary or {}).get("analyses") or []
    p_vals_raw: list[str] = []
    p_vals_num: list[float] = []
    stat_bits: list[str] = []
    for an in analyses[:4]:
        pv = str(an.get("pValue") or "").strip()
        if pv:
            p_vals_raw.append(pv)
            m = re.search(r"([0-9]*\.?[0-9]+(?:[eE][+-]?\d+)?)", pv)
            if m:
                try:
                    p_vals_num.append(float(m.group(1)))
                except ValueError:
                    pass
        meth = str(an.get("statisticalMethod") or "").strip()
        if pv or meth:
            stat_bits.append(f"{meth}: p={pv}" if (meth and pv) else (meth or f"p={pv}"))

    # Conservative programmatic outcome classification:
    # If all reported primary p-values are >= 0.05 (clearly non-significant), flag 'null';
    # otherwise defer directional clinical efficacy judgment to Rung-3 multi-AI/human review ('biomarker_only' / results posted).
    if p_vals_num and all(p >= 0.05 for p in p_vals_num):
        inferred = "null"
    else:
        inferred = "biomarker_only"

    candidates = [s for s in (desc, title) if len(re.sub(r"\s+", " ", s).strip()) >= 40]
    return {
        "has_results": True,
        "primary_measure_title": title,
        "primary_measure_description": desc,
        "p_values": p_vals_raw,
        "statistical_summary": "; ".join(stat_bits),
        "inferred_outcome": inferred,
        "quote_candidates": candidates,
    }


def strip_xml_tags(raw: str) -> str:
    """Strip XML/HTML tags and collapse whitespace cleanly."""
    if not raw:
        return ""
    no_tags = re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", no_tags).strip()


def normalize_quote_text(text: str) -> str:
    """Normalize punctuation/whitespace for deterministic verbatim quote checks."""
    s = (text or "").lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def summarize_adult_brain_expression(
    qual_data: dict[str, Any],
    supp4_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize adult human GTEx brain-region TPM & flag fetal-only developmental targets."""
    be = (qual_data or {}).get("baselineExpression") or {}
    rows = be.get("rows") or []
    brain_regions: list[dict[str, Any]] = []
    ptsd_circuit_regions: list[dict[str, Any]] = []

    for r in rows:
        if (r.get("datasourceId") or "").lower() != "gtex":
            continue
        tissue = str(r.get("tissueBiosampleFromSource") or "")
        t_low = tissue.lower()
        if "brain" not in t_low:
            continue
        med = r.get("median")
        try:
            tpm = round(float(med), 3) if med is not None else 0.0
        except (TypeError, ValueError):
            tpm = 0.0
        entry = {"tissue": tissue, "median_tpm": tpm, "unit": r.get("unit") or "TPM"}
        brain_regions.append(entry)
        if any(k in t_low for k in _PTSD_CIRCUIT_BRAIN_KEYWORDS):
            ptsd_circuit_regions.append(entry)

    brain_regions.sort(key=lambda x: (-x["median_tpm"], x["tissue"]))
    ptsd_circuit_regions.sort(key=lambda x: (-x["median_tpm"], x["tissue"]))

    max_brain_tpm = brain_regions[0]["median_tpm"] if brain_regions else None
    ptsd_circuit_max_tpm = ptsd_circuit_regions[0]["median_tpm"] if ptsd_circuit_regions else None

    supp = supp4_evidence or {}
    fetal_signal = bool(supp.get("fetal_cortex") or supp.get("neural_progenitor_cell"))
    adult_signal = bool(supp.get("adult_cortex") or supp.get("gtex_brain") or supp.get("psychencode"))

    if max_brain_tpm is None:
        status = "NO_GTEX_BRAIN_DATA"
    elif max_brain_tpm < 0.5 and fetal_signal:
        status = "FETAL_ONLY_RISK"
    elif (ptsd_circuit_max_tpm or 0.0) >= 1.0:
        status = "ADULT_PTSD_CIRCUIT_EXPRESSED"
    elif max_brain_tpm >= 0.5:
        status = "ADULT_BRAIN_EXPRESSED"
    else:
        status = "ADULT_BRAIN_LOW"

    return {
        "expression_status": status,
        "gtex_brain_region_count": len(brain_regions),
        "max_adult_brain_tpm": max_brain_tpm,
        "ptsd_circuit_max_tpm": ptsd_circuit_max_tpm,
        "top_brain_regions": brain_regions[:6],
        "ptsd_circuit_regions": ptsd_circuit_regions[:6],
        "fetal_cortex_or_npc_in_supp4": fetal_signal,
        "adult_cortex_or_gtex_in_supp4": adult_signal,
    }


def extract_human_paralogs(qual_data: dict[str, Any], *, limit: int = 8) -> dict[str, Any]:
    """Extract human (taxid 9606) paralogs & selectivity risk from Open Targets homologues."""
    seen: set[str] = set()
    paralogs: list[dict[str, Any]] = []
    for h in (qual_data or {}).get("homologues") or []:
        if str(h.get("speciesId")) != "9606":
            continue
        sym = str(h.get("targetGeneSymbol") or "").strip()
        gid = str(h.get("targetGeneId") or "").strip()
        if not sym or gid in seen:
            continue
        seen.add(gid)
        try:
            qid = round(float(h.get("queryPercentageIdentity") or 0.0), 1)
        except (TypeError, ValueError):
            qid = 0.0
        paralogs.append(
            {
                "symbol": sym,
                "ensembl_id": gid,
                "homology_type": str(h.get("homologyType") or "paralog"),
                "query_identity_pct": qid,
            }
        )
    paralogs.sort(key=lambda x: (-x["query_identity_pct"], x["symbol"]))
    top = paralogs[:limit]
    max_id = top[0]["query_identity_pct"] if top else 0.0
    if max_id >= 60.0:
        risk = "HIGH"
    elif max_id >= 40.0:
        risk = "MODERATE"
    elif top:
        risk = "LOW"
    else:
        risk = "NONE"
    return {
        "paralog_count": len(paralogs),
        "max_paralog_identity_pct": max_id,
        "selectivity_risk": risk,
        "top_paralogs": top,
    }


def _is_homeopathic_label(rec: dict[str, Any]) -> bool:
    of = rec.get("openfda") or {}
    ptypes = " ".join(str(x) for x in (of.get("product_type") or [])).upper()
    if "HOMEOPATHIC" in ptypes:
        return True
    gnames = [str(x).upper() for x in (of.get("generic_name") or [])]
    # Long comma-separated lists of botanicals/dilutions (e.g. >3 ingredients) are homeopathic/detox mixes
    if any(g.count(",") >= 3 for g in gnames):
        return True
    spl = " ".join(str(x) for x in (rec.get("spl_product_data_elements") or [])).upper()
    if "HPUS" in spl or "HOMEOPATHIC" in spl:
        return True
    return False


def _is_single_agent_match(generic_val: str, clean_name: str) -> bool:
    g = generic_val.strip().upper()
    if not g:
        return False
    if g == clean_name:
        return True
    if " AND " in g or "/" in g or ";" in g:
        return False
    if "," in g and "," not in clean_name:
        return False
    # Allow exact drug name + standard pharmaceutical salt/form suffix (e.g., "SERTRALINE HYDROCHLORIDE")
    if g.startswith(clean_name + " "):
        remainder = g[len(clean_name) :].strip().split()
        if remainder and all(tok in _SALT_MODIFIER_WORDS for tok in remainder):
            return True
    return False


def select_best_openfda_label(results: list[dict[str, Any]], clean_name: str) -> tuple[dict[str, Any] | None, str]:
    """Pick the best single-ingredient Rx FDA label, rejecting homeopathic products."""
    single_rx: list[dict[str, Any]] = []
    single_other: list[dict[str, Any]] = []
    combo_rx: list[dict[str, Any]] = []

    for rec in results:
        if _is_homeopathic_label(rec):
            continue
        of = rec.get("openfda") or {}
        ptypes = " ".join(str(x) for x in (of.get("product_type") or [])).upper()
        is_rx = "PRESCRIPTION" in ptypes
        gnames = [str(x) for x in (of.get("generic_name") or [])]
        snames = [str(x) for x in (of.get("substance_name") or [])]
        all_names = gnames + snames
        if any(_is_single_agent_match(nm, clean_name) for nm in all_names):
            # Also confirm substance_name does not list multiple distinct active ingredients
            if len(snames) <= 1 or all(_is_single_agent_match(s, clean_name) for s in snames):
                if is_rx:
                    single_rx.append(rec)
                else:
                    single_other.append(rec)
                continue
        if is_rx and any(clean_name in nm.upper() for nm in all_names):
            combo_rx.append(rec)

    if single_rx:
        # Prefer labels that have boxed_warning populated consistently or latest effective_time
        single_rx.sort(key=lambda r: (bool(r.get("boxed_warning")), str(r.get("effective_time", ""))), reverse=True)
        return single_rx[0], "single_agent"
    if single_other:
        single_other.sort(key=lambda r: str(r.get("effective_time", "")), reverse=True)
        return single_other[0], "single_agent"
    if combo_rx:
        combo_rx.sort(key=lambda r: str(r.get("effective_time", "")), reverse=True)
        return combo_rx[0], "combination_only"
    return None, "none"


def parse_openfda_dea_schedule(rec: dict[str, Any]) -> str:
    """Extract DEA schedule while honoring explicit FDA negations ('is not a controlled substance')."""
    cs_list = [str(x) for x in (rec.get("controlled_substance") or [])]
    dad_list = [str(x) for x in (rec.get("drug_abuse_and_dependence") or [])]
    cs_primary = " ".join(cs_list)
    cs_all = " ".join(cs_list + dad_list)

    if _DEA_PENDING_RE.search(cs_all):
        return "Schedule pending (FDA label)"
    # Check primary controlled_substance section for explicit negation before fallback
    if cs_primary and _DEA_NEGATION_RE.search(cs_primary) and not _DEA_SCHEDULE_RE.search(cs_primary):
        return "Non-scheduled (FDA label)"
    m = _DEA_SCHEDULE_RE.search(cs_all)
    if m:
        return f"Schedule {m.group(1).upper()} (FDA label)"
    if _DEA_NEGATION_RE.search(cs_all):
        return "Non-scheduled (FDA label)"
    if cs_list:
        return "Controlled (see FDA label)"
    return "Non-scheduled (FDA label)"


def _merge_b3db_entry(
    table: dict[str, dict[str, Any]],
    key: str,
    *,
    bbb_cls: str,
    log_bb: float | None,
    group_code: str,
) -> None:
    rank = _B3DB_GROUP_RANK.get(group_code, 4)
    cur = table.get(key)
    if cur is None:
        table[key] = {
            "bbb_class": bbb_cls,
            "log_bb": log_bb,
            "b3db_group": group_code or None,
            "bbb_conflict": False,
            "_rank": rank,
        }
        return

    cur_rank = cur["_rank"]
    if rank < cur_rank:
        # Higher-confidence B3DB group wins
        cur["bbb_class"] = bbb_cls
        cur["b3db_group"] = group_code or None
        cur["_rank"] = rank
        cur["bbb_conflict"] = False
        if log_bb is not None:
            cur["log_bb"] = log_bb
    elif rank == cur_rank:
        if cur["bbb_class"] != bbb_cls:
            cur["bbb_conflict"] = True
            # Prefer numeric logBB-backed classification when tied on group rank
            if cur["log_bb"] is None and log_bb is not None:
                cur["bbb_class"] = bbb_cls
                cur["log_bb"] = log_bb
        elif cur["log_bb"] is None and log_bb is not None:
            cur["log_bb"] = log_bb
    else:
        # Lower-confidence group never overrides class, and only fills missing log_bb if class agrees
        if cur["bbb_class"] == bbb_cls and cur["log_bb"] is None and log_bb is not None:
            cur["log_bb"] = log_bb


def parse_b3db_tsv(raw_text: str) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Parse B3DB_classification.tsv into (by_name, by_smiles) prioritizing group A>B>C>D and numeric logBB."""
    by_name: dict[str, dict[str, Any]] = {}
    by_smiles: dict[str, dict[str, Any]] = {}
    lines = raw_text.splitlines()
    if not lines:
        return by_name, by_smiles
    headers = [h.strip() for h in lines[0].split("\t")]
    idx_name = headers.index("compound_name") if "compound_name" in headers else 1
    idx_smiles = headers.index("SMILES") if "SMILES" in headers else 3
    idx_logbb = headers.index("logBB") if "logBB" in headers else 5
    idx_cls = headers.index("BBB+/BBB-") if "BBB+/BBB-" in headers else 6
    idx_group = headers.index("group") if "group" in headers else 10

    for line in lines[1:]:
        cols = line.split("\t")
        if len(cols) <= idx_cls:
            continue
        bbb_cls = cols[idx_cls].strip()
        if bbb_cls not in ("BBB+", "BBB-"):
            continue
        log_bb_raw = cols[idx_logbb].strip() if idx_logbb < len(cols) else ""
        try:
            log_bb = round(float(log_bb_raw), 2) if log_bb_raw else None
        except ValueError:
            log_bb = None
        group_code = cols[idx_group].strip().upper() if idx_group < len(cols) else ""

        cname = cols[idx_name].strip().lower() if idx_name < len(cols) else ""
        if cname:
            _merge_b3db_entry(by_name, cname, bbb_cls=bbb_cls, log_bb=log_bb, group_code=group_code)
        smi = cols[idx_smiles].strip() if idx_smiles < len(cols) else ""
        if smi:
            _merge_b3db_entry(by_smiles, smi, bbb_cls=bbb_cls, log_bb=log_bb, group_code=group_code)

    # Strip internal _rank keys
    for tbl in (by_name, by_smiles):
        for rec in tbl.values():
            rec.pop("_rank", None)
    return by_name, by_smiles


def utc_today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
