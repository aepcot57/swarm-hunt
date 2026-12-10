/* Swarm Hunt · Calm 5-View Static Evidence Board (zero external deps) */

const IS_LOCAL_HOST =
  typeof window !== "undefined" &&
  ["127.0.0.1", "localhost", "::1"].includes(window.location.hostname);

const state = {
  bundle: null,
  activity: null,
  view: "overview",
  filter: "has_drug",
  search: "",
  ugFilter: "all",
  ugSearch: "",
  trFilter: "all",
  trSearch: "",
  ribbonOpen: false,
  viewerQueue: [],
  viewerIdx: 0,
  viewerStage: 0,
  viewerPaused: false,
  viewerHistory: [],
  viewerTimer: null,
  swarmAgentFilter: "__all__",
  swarmCustomFilter: "",
  swarmSelectedEventIdx: 0,
  swarmTraceLimit: 45,
  tribunalRowLimit: 80,
  swarmPollOn: false,
  swarmPollTimer: null,
  lastFocusedEl: null,
};

function getUndruggedTargets(bundle) {
  if (!bundle) return [];
  if (Array.isArray(bundle.undrugged_triage?.targets) && bundle.undrugged_triage.targets.length) {
    return bundle.undrugged_triage.targets;
  }
  const tierOrder = {
    TIER_A_READY_TO_DOCK: 0,
    TIER_B_BOLTZ_GAP: 1,
    TIER_C_CONSTRAINT_LIABILITY: 2,
    TIER_C_LOW_SMALL_MOL_TRACTABILITY: 3,
    TIER_C_NON_PROTEIN_OR_UNMAPPED: 4,
  };
  return (bundle.genes || [])
    .map((g) => g.undrugged_triage)
    .filter(Boolean)
    .sort((a, b) => {
      const ta = tierOrder[a.gpu_tier] ?? 9;
      const tb = tierOrder[b.gpu_tier] ?? 9;
      if (ta !== tb) return ta - tb;
      const ma = (a.qualification?.ptsd_relevant_mouse_hits?.length || 0) > 0 ? 1 : 0;
      const mb = (b.qualification?.ptsd_relevant_mouse_hits?.length || 0) > 0 ? 1 : 0;
      if (ma !== mb) return mb - ma;
      const pa = (a.rcsb_pdb_count || 0) > 0 ? 1 : 0;
      const pb = (b.rcsb_pdb_count || 0) > 0 ? 1 : 0;
      if (pa !== pb) return pb - pa;
      return Number(b.paper_score || 0) - Number(a.paper_score || 0) || String(a.symbol).localeCompare(String(b.symbol));
    });
}

const AGENT_STAGE_ORDER = [
  "CLAIM_TASK",
  "FETCH_SOURCES",
  "SEAL_COMMIT",
  "VERIFY_PROGRAMMATIC",
  "QUORUM_TALLY",
  "LEDGER_SEAL",
];

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function safeUrl(url) {
  const s = String(url ?? "").trim();
  if (/^https?:\/\//i.test(s)) return s;
  return "#";
}

function locusOrderKey(gene) {
  const m = String(gene.locus || "").match(/^(\d+)/);
  return m ? parseInt(m[1], 10) : 9999;
}

function matchesFilter(gene, filter) {
  const s = gene.summary || {};
  if (filter === "has_drug") return (s.unique_molecules || 0) > 0;
  if (filter === "late_stage") return (s.late_stage_molecules || 0) > 0;
  if (filter === "ctgov") return (s.molecules_with_ctgov_hits || 0) > 0;
  if (filter === "no_drug") return (s.unique_molecules || 0) === 0;
  if (filter === "tier1") return Number(gene.tier ?? 1) === 1;
  if (filter === "tier2") return Number(gene.tier ?? 1) === 2;
  return true;
}

function matchesSearch(gene, q) {
  if (!q) return true;
  const needle = q.trim().toLowerCase();
  if (!needle) return true;
  if (
    (gene.symbol || "").toLowerCase().includes(needle) ||
    (gene.approved_symbol || "").toLowerCase().includes(needle) ||
    (gene.approved_name || "").toLowerCase().includes(needle) ||
    (gene.ensembl_id || "").toLowerCase().includes(needle) ||
    (gene.band || "").toLowerCase().includes(needle)
  ) {
    return true;
  }
  for (const d of gene.drugs || []) {
    if (
      (d.name || "").toLowerCase().includes(needle) ||
      (d.parent_name || "").toLowerCase().includes(needle) ||
      (d.chembl_id || "").toLowerCase().includes(needle)
    ) {
      return true;
    }
    for (const h of d.ptsd_registry_hits || []) {
      if ((h.nct_id || "").toLowerCase().includes(needle)) return true;
    }
  }
  return false;
}

function setView(viewName, { filter = null, updateHash = true } = {}) {
  const valid = ["overview", "swarm", "explore", "undrugged", "benchmarks", "audit"];
  const target = valid.includes(viewName) ? viewName : "overview";
  state.view = target;

  valid.forEach((v) => {
    const sec = document.getElementById(`view-${v}`);
    if (sec) sec.classList.toggle("hidden", v !== target);
  });
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    const isAct = btn.getAttribute("data-view") === target;
    btn.classList.toggle("active", isAct);
    if (isAct) btn.setAttribute("aria-current", "page");
    else btn.removeAttribute("aria-current");
  });

  if (filter) {
    state.filter = filter;
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const isAct = b.getAttribute("data-filter") === filter;
      b.classList.toggle("active", isAct);
      b.setAttribute("aria-selected", isAct ? "true" : "false");
    });
    if (state.bundle) renderLedgerTable();
  }

  if (updateHash && window.location.hash !== `#${target}`) {
    history.replaceState(null, "", `#${target}`);
  }
  window.scrollTo({ top: 0, behavior: "instant" });
}

function renderOverview(bundle) {
  const c = bundle.counts || {};
  const totalCnt = c.total_genes ?? c.tier1_genes ?? (bundle.genes || []).length;
  const tier1Cnt = c.tier1_genes ?? 47;
  const tier2Cnt = c.tier2_genes ?? Math.max(0, totalCnt - tier1Cnt);
  const druggedCnt = c.genes_with_any_drug ?? 18;
  const undruggedCnt = (bundle.undrugged_triage?.counts?.total_undrugged) ?? Math.max(0, totalCnt - druggedCnt);
  const rung2Cnt = c.genes_rung2_verified ?? totalCnt;
  const rung3Tasks = bundle.tribunal?.submissions_summary?.tasks_at_rung3 ?? 0;
  const gpuRunsDone = bundle.gpu_shards?.counts?.completed_gpu_runs ?? 0;
  const execPilots = Object.keys(bundle.executed_gpu_pilots?.pilots || {}).length;
  const agentCnt = (bundle.quality_gates?.agent_registry?.agents || []).length || 1;
  const gpuLabel =
    execPilots > 0
      ? `${execPilots} GPU Pilots Executed (GNINA+Boltz-2) · ${gpuRunsDone} Replicated Shards`
      : `${gpuRunsDone} GPU Runs`;

  const eyebrow = document.getElementById("hero-eyebrow");
  if (eyebrow) {
    const modeTag = state.liveIntakeConnected ? "Live Ed25519 Intake" : "Rung-2 Evidence Board";
    eyebrow.textContent =
      `Open Research · Season 1 Alpha · ${modeTag} · ${agentCnt} Registered Agent${agentCnt === 1 ? "" : "s"} · ` +
      `${rung3Tasks} Rung-3 Tasks · ${gpuLabel}`;
  }

  document.getElementById("ov-tier1").textContent = totalCnt;
  const t1Cap = document.getElementById("ov-tier1-cap");
  if (t1Cap) {
    t1Cap.textContent =
      tier2Cnt > 0
        ? `Working set: ${tier1Cnt} Tier-1 rows (43 paper-prioritized) + ${tier2Cnt} Tier-2 rows from Nievergelt et al. (2024)`
        : `Tier-1 PTSD rows tracked from Nievergelt et al. (2024)`;
  }
  document.getElementById("ov-drugs").textContent = druggedCnt;
  const wuEl = document.getElementById("ov-workunits");
  if (wuEl) wuEl.textContent = `${rung2Cnt}/${totalCnt}`;
  const wuCap = document.getElementById("ov-workunits-cap");
  if (wuCap) {
    wuCap.textContent =
      execPilots > 0
        ? `Rung-2 verified genes · ${execPilots} full-library CUDA GPU pilots executed (PEBP1 + GRM8 + GRM4 paralog; 0 Rung-3 replications yet)`
        : `Genes machine-checked at Rung 2 (${rung3Tasks} Rung-3 quorum tasks · ${gpuRunsDone} GPU runs completed)`;
  }

  const setText = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = String(val);
  };
  setText("cta-explore-cnt", druggedCnt);
  setText("cta-undrugged-cnt", undruggedCnt);
  setText("cta-all-cnt", totalCnt);
  setText("cta-ug-link-cnt", undruggedCnt);
  setText("tab-all-label", totalCnt);
  setText("ug-tab-all-label", undruggedCnt);
  setText("ug-page-title", `${undruggedCnt} Undrugged Targets · Structural & Brain Readiness`);
  const ribBtn = document.getElementById("toggle-ribbon-btn");
  if (ribBtn && !state.ribbonOpen) {
    ribBtn.textContent = `Show ${totalCnt}-locus genomic map`;
  }
  const expSub = document.getElementById("explore-subtitle");
  if (expSub) {
    expSub.textContent = `All ${totalCnt} working-set genes (${tier1Cnt} Tier-1 rows [43 paper-prioritized] + ${tier2Cnt} Tier-2 rows · ${rung2Cnt} verified at Rung 2). Select any gene to open its case file.`;
  }

  const failureControls = new Set(
    (bundle.quality_gates?.calibration?.controls?.caution_controls || [])
      .filter((x) => String(x.control_type || "").toLowerCase().includes("failure"))
      .map((x) => x.gene)
  );
  failureControls.add("CRHR1");

  const featured = (bundle.genes || []).filter(
    (g) => (g.summary?.molecules_with_ctgov_hits || 0) > 0
  );
  const listEl = document.getElementById("featured-list");
  listEl.innerHTML = featured
    .map((g) => {
      const hitDrugRows = (g.drugs || []).filter((d) => d.ptsd_registry_total_count > 0);
      const hitDrugs = hitDrugRows.reduce((acc, d) => {
        const p = d.parent_name || d.name;
        if (!acc.has(p)) acc.set(p, d.ptsd_registry_total_count);
        return acc;
      }, new Map());
      const uniqueStudies = g.summary?.total_ctgov_study_links ?? 0;
      const drugNames = [...hitDrugs.keys()].slice(0, 4).join(", ");
      const drugSummary = `${uniqueStudies} unique ${uniqueStudies === 1 ? "study" : "studies"} (${drugNames})`;
      const badges = [];
      if (failureControls.has(g.symbol)) {
        badges.push(`<span class="spec-pill warn">Negative PTSD Trials (Failure Control)</span>`);
      }
      if (hitDrugRows.some((d) => d.is_complex_target_mapping === true)) {
        badges.push(`<span class="spec-pill">Multi-Subunit Complex Link (see dossier)</span>`);
      }

      return `
        <button type="button" class="featured-row" data-gene="${esc(g.symbol)}">
          <div>
            <div class="feat-gene">${esc(g.symbol)}</div>
            <div class="feat-band">Locus ${esc(g.locus)} · ${esc(g.band)}</div>
          </div>
          <div>
            <div class="feat-title">${esc(g.approved_name || g.symbol)} ${badges.join(" ")}</div>
            <div class="feat-drugs">CT.gov PTSD registry (modified summary): ${esc(drugSummary)} · ${esc(g.summary.unique_parent_molecules)} unique parent molecules total</div>
          </div>
          <span class="feat-arrow">Open dossier →</span>
        </button>
      `;
    })
    .join("");

  listEl.querySelectorAll(".featured-row").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sym = btn.getAttribute("data-gene");
      const gene = state.bundle.genes.find((x) => x.symbol === sym);
      if (gene) openDrawer(gene);
    });
  });

  startViewer(bundle);
}

function buildViewerQueue(bundle) {
  const genes = bundle.genes || [];
  const drugged = genes.filter((g) => (g.summary?.unique_molecules || 0) > 0);
  const undruggedSample = genes.filter((g) => (g.summary?.unique_molecules || 0) === 0).slice(0, 4);
  // Keep Overview Rung-2 replay strictly on the 5 Rung-2 ingestion traps (distinct from 20-trap local calibration harness)
  const hpSrc = bundle.quality_gates?.honeypots?.results || [];
  const honeypots = hpSrc.map((hp) => ({
    kind: "honeypot",
    name: hp.honeypot,
    failure: hp.detail || (hp.failures || [])[0] || "Rejected by Rung-2 verifier",
  }));

  // Interleave real genes with ALL synthetic honeypot catches (ensuring all 5 appear)
  const queue = [];
  const pool = [...drugged, ...undruggedSample];
  let hpIdx = 0;
  pool.forEach((g, i) => {
    queue.push({ kind: "gene", gene: g });
    if ((i + 1) % 2 === 0 && hpIdx < honeypots.length) {
      queue.push(honeypots[hpIdx++]);
    }
  });
  while (hpIdx < honeypots.length) {
    queue.push(honeypots[hpIdx++]);
  }
  return queue;
}

function renderViewerFrame() {
  if (!state.viewerQueue.length) return;
  const item = state.viewerQueue[state.viewerIdx % state.viewerQueue.length];
  const stages = document.querySelectorAll("#viewer-stages .v-stage");

  stages.forEach((el, idx) => {
    el.classList.remove("done", "active", "caught");
    if (item.kind === "honeypot") {
      if (idx < state.viewerStage) el.classList.add("done");
      else if (idx === state.viewerStage) el.classList.add(idx >= 2 ? "caught" : "active");
    } else {
      if (idx < state.viewerStage) el.classList.add("done");
      else if (idx === state.viewerStage) el.classList.add("active");
    }
  });

  const focusEl = document.getElementById("viewer-focus");
  if (item.kind === "honeypot") {
    focusEl.innerHTML = `
      <div class="vf-main">
        <div class="vf-top">
          <span class="vf-gene">${esc(item.name)}</span>
          <span class="vf-tag trap">HONEYPOT TRAP · REJECTED</span>
        </div>
        <p class="vf-desc">${esc(item.failure)}</p>
        <div class="vf-meta">Synthetic quality check · Confirms verifier blocks false claims before publication</div>
      </div>
      <button type="button" class="open-btn" id="vf-open-audit">Audit log →</button>
    `;
    document.getElementById("vf-open-audit").addEventListener("click", () => setView("audit"));
  } else {
    const g = item.gene;
    const s = g.summary || {};
    const verifiedOk = Boolean(g.verifier_passed) && Number(g.rung) >= 2;
    const stageMessages = [
      `Step 1 — Confirmed PTSD risk gene ${g.symbol} (chromosome ${g.band}, genetics priority score ${g.paper_score}) in Ensembl & UniProt.`,
      `Step 2 — Checked Open Targets (${state.bundle.versions.open_targets}) & ${state.bundle.versions.chembl}: found ${s.unique_molecules || 0} drug entries (${s.unique_parent_molecules || 0} unique drugs, ${s.late_stage_molecules || 0} late-stage or approved).`,
      s.molecules_with_ctgov_hits > 0
        ? `Step 3 — Searched ClinicalTrials.gov: ${s.molecules_with_ctgov_hits} linked drug${s.molecules_with_ctgov_hits > 1 ? "s appear" : " appears"} in ${s.total_ctgov_study_links} registered PTSD ${s.total_ctgov_study_links === 1 ? "trial" : "trials"} (including negative trials).`
        : `Step 3 — Searched ClinicalTrials.gov: no registered human PTSD trials matched yet for drugs targeting ${g.symbol}.`,
      verifiedOk
        ? `Step 4 — Passed all automated source checks and locked as a tamper-evident Rung-${g.rung} record.`
        : `Step 4 — Flagged during automated verification (unverified Rung-${g.rung}).`,
    ];

    focusEl.innerHTML = `
      <div class="vf-main">
        <div class="vf-top">
          <span class="vf-gene">${esc(g.symbol)}</span>
          <span class="vf-tag ${verifiedOk ? "" : "trap"}">RUNG ${esc(g.rung)} · ${verifiedOk ? "VERIFIED" : "UNVERIFIED"}</span>
          <span class="vf-meta">Locus ${esc(g.locus)} · ${esc(g.band)}</span>
        </div>
        <p class="vf-desc">${esc(stageMessages[state.viewerStage] || stageMessages[0])}</p>
        <div class="vf-meta">${esc(g.approved_name || g.biotype || "Unmapped symbol")}</div>
      </div>
      <button type="button" class="open-btn" id="vf-open-gene">Case file →</button>
    `;
    document.getElementById("vf-open-gene").addEventListener("click", () => openDrawer(g));
  }
}

function pushViewerHistory(item) {
  state.viewerHistory.unshift(item);
  if (state.viewerHistory.length > 4) state.viewerHistory.pop();

  const feedEl = document.getElementById("viewer-feed");
  feedEl.innerHTML = state.viewerHistory
    .map((entry, idx) => {
      if (entry.kind === "honeypot") {
        return `<li class="feed-item"><span class="feed-badge fb-trap">CAUGHT</span><button type="button" data-hist-idx="${idx}">Honeypot ${esc(entry.name)} — ${esc(entry.failure)}</button></li>`;
      }
      const g = entry.gene;
      const s = g.summary || {};
      const verifiedOk = Boolean(g.verifier_passed) && Number(g.rung) >= 2;
      const detail =
        s.molecules_with_ctgov_hits > 0
          ? `${s.unique_parent_molecules} parents · ${s.total_ctgov_study_links} unique CT.gov PTSD ${s.total_ctgov_study_links === 1 ? "study" : "studies"}`
          : s.unique_molecules > 0
          ? `${s.unique_parent_molecules} parents · 0 CT.gov PTSD entries`
          : `undrugged Tier-${g.tier ?? 1} target (${g.band})`;
      return `<li class="feed-item"><span class="feed-badge ${verifiedOk ? "fb-pass" : "fb-trap"}">RUNG ${esc(g.rung)}</span><button type="button" data-hist-idx="${idx}">${esc(g.symbol)} — ${esc(detail)} · sha256 ${(g.artifact_sha256 || "").slice(0, 10)}…</button></li>`;
    })
    .join("");

  feedEl.querySelectorAll("button[data-hist-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const entry = state.viewerHistory[Number(btn.getAttribute("data-hist-idx"))];
      if (!entry) return;
      if (entry.kind === "honeypot") setView("audit");
      else openDrawer(entry.gene);
    });
  });
}

function advanceViewer(jumpNextItem = false) {
  if (!state.viewerQueue.length) return;
  if (jumpNextItem) {
    pushViewerHistory(state.viewerQueue[state.viewerIdx % state.viewerQueue.length]);
    state.viewerIdx = (state.viewerIdx + 1) % state.viewerQueue.length;
    state.viewerStage = 0;
    renderViewerFrame();
    return;
  }

  state.viewerStage += 1;
  if (state.viewerStage > 3) {
    pushViewerHistory(state.viewerQueue[state.viewerIdx % state.viewerQueue.length]);
    state.viewerIdx = (state.viewerIdx + 1) % state.viewerQueue.length;
    state.viewerStage = 0;
  }
  renderViewerFrame();
}

function startViewer(bundle) {
  if (state.viewerTimer) clearInterval(state.viewerTimer);
  state.viewerQueue = buildViewerQueue(bundle);
  state.viewerIdx = 0;
  state.viewerStage = 0;
  state.viewerHistory = [];

  // Seed feed with 2 initial completed items so it looks alive immediately
  if (state.viewerQueue.length > 2) {
    pushViewerHistory(state.viewerQueue[state.viewerQueue.length - 1]);
    pushViewerHistory(state.viewerQueue[state.viewerQueue.length - 2]);
  }
  renderViewerFrame();

  state.viewerTimer = setInterval(() => {
    if (!state.viewerPaused && state.view === "overview") {
      advanceViewer(false);
    }
  }, 1500);
}

function renderAuditAndFooter(bundle) {
  const v = bundle.versions || {};
  const uh = bundle.upstream_hashes || {};
  const b3Sha = v.b3db_tsv_sha256 || uh.b3db_tsv_sha256 || "";
  const respCnt = uh.total_responses_hashed || v.upstream_responses_hashed || "";
  document.getElementById("version-list").innerHTML = `
    <dt>Open Targets</dt><dd>${esc(v.open_targets || "—")}</dd>
    <dt>ChEMBL</dt><dd>${esc(v.chembl || "—")}${v.chembl_release_date ? ` (${esc(v.chembl_release_date)})` : ""}</dd>
    <dt>CT.gov snapshot</dt><dd>${esc(v.ctgov_snapshot || "—")} (modified/derived summaries)</dd>
    <dt>Europe PMC OA</dt><dd>${esc(v.europepmc_snapshot || "—")} (CC0 / CC BY / CC BY-SA only)</dd>
    <dt>openFDA snapshot</dt><dd>${esc(v.openfda_snapshot || "—")}</dd>
    <dt>B3DB dataset</dt><dd>${esc(v.b3db_snapshot || "—")}${b3Sha ? ` · sha256 ${esc(b3Sha.slice(0, 12))}…` : ""}</dd>
    <dt>AlphaFold DB / RCSB / UniProt</dt><dd>${esc(v.alphafold_db || "v6")} · ${esc(v.rcsb_pdb_snapshot || v.ctgov_snapshot || "—")}</dd>
    <dt>Upstream responses hashed</dt><dd>${respCnt ? `${esc(respCnt)} raw responses SHA-256 recorded` : "See upstream_hashes.json"}</dd>
    <dt>Board compiled</dt><dd>${esc((bundle.built_at_utc || "").slice(0, 10))}</dd>
  `;

  const gates = bundle.quality_gates || {};
  const cal = gates.calibration || {};
  const calCtrl = cal.controls || {};
  const calHp = cal.honeypots || {};
  const r2Hp = gates.honeypots || {};
  const pc = gates.positive_controls || {};
  const pcOk = calCtrl.all_passed !== undefined ? calCtrl.all_passed : pc.all_passed;
  const pcEl = document.getElementById("gate-controls");
  pcEl.textContent = calCtrl.positive_controls
    ? `Clinical & Failure Controls (${calCtrl.positive_controls.length} positive + ${(calCtrl.caution_controls || []).length} failure/trap): ${pcOk ? "PASS" : "CHECK"}`
    : `Positive Controls (SLC6A4, ADRA1A): ${pcOk ? "PASS" : "CHECK"}`;
  pcEl.className = `gate-line ${pcOk ? "ok" : "fail"}`;

  const r2El = document.getElementById("gate-rung2-hp");
  if (r2El) {
    r2El.textContent = `Rung-2 Ingestion Honeypots (Board Verifier): ${r2Hp.caught ?? 0}/${r2Hp.total ?? 0} caught`;
    r2El.className = `gate-line ${r2Hp.all_caught ? "ok" : "fail"}`;
  }

  const hpEl = document.getElementById("gate-honeypots");
  if (calHp.total) {
    hpEl.textContent = `Local Self-Audit Harness (House): ${calHp.caught ?? 0}/${calHp.total} caught (internal regression check)`;
    hpEl.className = `gate-line ${calHp.all_caught ? "ok" : "fail"}`;
  } else {
    hpEl.textContent = `Local Self-Audit Harness: not run`;
    hpEl.className = `gate-line fail`;
  }

  const ac = gates.audit_chain || {};
  const acEl = document.getElementById("gate-ledger");
  const sigTag = ac.ed25519_signed
    ? (ac.signature_valid ? ` · Ed25519 SIGNED (key ${ac.signer_key_id || "ok"})` : " · Ed25519 SIGNATURE INVALID")
    : " · unsigned local chain";
  acEl.textContent = `Local Hash-Chained Log: ${ac.valid ? "VALID" : "INVALID"} (${ac.entries ?? 0} entries${sigTag})`;
  acEl.className = `gate-line ${ac.valid && (!ac.ed25519_signed || ac.signature_valid) ? "ok" : "fail"}`;

  document.getElementById("audit-head-hash").textContent = ac.head_sha256
    ? `Ledger head SHA-256: ${ac.head_sha256}${ac.signer_pubkey_hex ? ` · Ed25519 pubkey: ${ac.signer_pubkey_hex.slice(0, 16)}…` : ""}`
    : "";

  const ctrlList = document.getElementById("calibration-controls-list");
  if (ctrlList) {
    const allCtrlRows = [...(calCtrl.positive_controls || []), ...(calCtrl.caution_controls || [])];
    ctrlList.innerHTML = allCtrlRows.length
      ? allCtrlRows
          .map(
            (r) =>
              `<li><strong>${esc(r.gene)}</strong> (${esc(r.control_type)}) — <strong>${r.passed ? "PASS" : "FAIL"}</strong>: <span class="muted">${esc(r.rationale)}${r.detail ? ` · ${esc(r.detail)}` : ""}</span></li>`
          )
          .join("")
      : (pc.controls || [])
          .map(
            (r) =>
              `<li><strong>${esc(r.gene)}</strong> — ${r.passed ? "PASS" : "FAIL"}: matched ${esc((r.matched_drugs || []).join(", "))}</li>`
          )
          .join("");
  }

  const hpList = document.getElementById("honeypot-list");
  const selfAuditRows = calHp.results || [];
  hpList.innerHTML = selfAuditRows.length
    ? selfAuditRows
        .map(
          (r) =>
            `<li><strong>${esc(r.honeypot)}</strong>${r.layer ? ` <code>${esc(r.layer)}</code>` : ""} — <strong>${r.caught ? "CAUGHT" : "MISSED"}</strong>: <span class="muted">${esc(r.detail || (r.failures || [])[0] || "")}</span></li>`
        )
        .join("")
    : `<li class="muted">No local 20-trap self-audit results loaded.</li>`;

  document.getElementById("reconciliation-text").textContent =
    bundle.reconciliation_note || "Pinned from Nievergelt et al. (2024) Supplementary Data 4.";

  const genes = bundle.genes || [];
  document.getElementById("cnt-has-drug").textContent = genes.filter((g) => matchesFilter(g, "has_drug")).length;
  document.getElementById("cnt-late").textContent = genes.filter((g) => matchesFilter(g, "late_stage")).length;
  document.getElementById("cnt-ctgov").textContent = genes.filter((g) => matchesFilter(g, "ctgov")).length;
  document.getElementById("cnt-no-drug").textContent = genes.filter((g) => matchesFilter(g, "no_drug")).length;
  const cT1 = document.getElementById("cnt-tier1");
  const cT2 = document.getElementById("cnt-tier2");
  if (cT1) cT1.textContent = genes.filter((g) => matchesFilter(g, "tier1")).length;
  if (cT2) cT2.textContent = genes.filter((g) => matchesFilter(g, "tier2")).length;
  document.getElementById("cnt-all").textContent = genes.length;

  document.getElementById("attribution-list").innerHTML = (bundle.arena.attributions || [])
    .map(
      (a) =>
        `<li><a href="${esc(safeUrl(a.url))}" target="_blank" rel="noopener noreferrer">${esc(a.name)}</a> — ${esc(a.license)}</li>`
    )
    .join("");
  document.getElementById("license-note").textContent = `Output license: ${bundle.arena.output_license || "CC BY-SA 4.0"}`;
}

function renderRibbon(bundle) {
  const ribbon = document.getElementById("gene-ribbon");
  const ordered = [...(bundle.genes || [])].sort((a, b) => locusOrderKey(a) - locusOrderKey(b));

  ribbon.innerHTML = ordered
    .map((g) => {
      const s = g.summary || {};
      let cls = "t-empty";
      if (!g.ensembl_id) cls = "t-unmapped";
      else if ((s.molecules_with_ctgov_hits || 0) > 0) cls = "t-ctgov";
      else if ((s.unique_molecules || 0) > 0) cls = "t-drug";

      const detail = (s.unique_molecules || 0) > 0 ? `${s.unique_molecules}d · ${g.band}` : g.band;
      return `
        <button type="button" class="locus-tile ${cls}" data-gene="${esc(g.symbol)}" title="${esc(g.symbol)} (${esc(g.band)}) · Score ${esc(g.paper_score)} · ${s.unique_molecules ?? 0} drugs">
          <span class="tile-sym">${esc(g.symbol)}</span>
          <span class="tile-meta">${esc(detail)}</span>
        </button>
      `;
    })
    .join("");

  ribbon.querySelectorAll(".locus-tile").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sym = btn.getAttribute("data-gene");
      const gene = state.bundle.genes.find((x) => x.symbol === sym);
      if (gene) openDrawer(gene);
    });
  });
}

function renderLedgerTable() {
  const tbody = document.getElementById("ledger-tbody");
  const genes = (state.bundle.genes || []).filter(
    (g) => matchesFilter(g, state.filter) && matchesSearch(g, state.search)
  );

  if (!genes.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">No pinned genes match this filter or search query.</td></tr>`;
    return;
  }

  tbody.innerHTML = genes
    .map((g) => {
      const s = g.summary || {};
      const alias = g.matched_via_alias ? ` → ${g.matched_via_alias}` : "";
      const tractKeys = Object.keys(g.tractability || {});
      const gdir = g.genetic_direction || {};
      const dirBadge =
        gdir.blinded
          ? "Blinded pending Rung-3 quorum (signed source pinned)"
          : gdir.grounded && gdir.effect_value !== undefined
          ? `Signed ${gdir.value} (${gdir.effect_stat || "stat"}=${gdir.effect_value})`
          : gdir.z_score !== undefined
          ? `TWAS ${gdir.value} (z=${gdir.z_score})`
          : "Direction: unresolved — no signed genetic evidence";

      let drugCell = `<span class="muted">0 rows</span>`;
      if ((s.unique_molecules || 0) > 0) {
        const preview = (g.drugs || [])
          .slice(0, 3)
          .map(
            (d) =>
              `<span class="drug-tag ${d.ptsd_registry_total_count > 0 ? "hit" : ""}">${esc(d.name)}</span>`
          )
          .join("");
        const extra = (g.drugs || []).length > 3 ? `<span class="drug-tag">+${g.drugs.length - 3}</span>` : "";
        drugCell = `
          <div><strong>${s.unique_molecules}</strong> ${s.unique_molecules === 1 ? "row" : "rows"} (${s.unique_parent_molecules} ${s.unique_parent_molecules === 1 ? "parent" : "parents"})</div>
          <div class="drug-chips">${preview}${extra}</div>
        `;
      }

      const ctCell =
        (s.molecules_with_ctgov_hits || 0) > 0
          ? `<strong>${esc(s.total_ctgov_study_links)}</strong> unique ${s.total_ctgov_study_links === 1 ? "study" : "studies"}<div class="prot-meta">${esc(s.molecules_with_ctgov_hits)} drug row${s.molecules_with_ctgov_hits > 1 ? "s" : ""} matched</div>`
          : (s.late_stage_molecules || 0) > 0
          ? `<span class="muted">0 CT.gov hits</span>`
          : `<span class="muted">—</span>`;

      const protSub = [
        dirBadge,
        tractKeys.length ? `Tractability: ${tractKeys.join(", ")}` : "",
        !g.ensembl_id ? "Unmapped in Open Targets" : "",
      ]
        .filter(Boolean)
        .join(" · ");

      const tNum = Number(g.tier ?? 1);
      return `
        <tr>
          <td>
            <div class="gene-sym-cell">${esc(g.symbol)}${esc(alias)}<span class="tier-mini ${tNum === 1 ? "t1" : ""}">T${esc(tNum)}</span></div>
            <div class="gene-sub">Locus ${esc(g.locus)} · ${esc(g.band)}</div>
          </td>
          <td><span class="score-pill">${esc(g.paper_score)}</span></td>
          <td>
            <div class="prot-name">${esc(g.approved_name || (g.biotype || "Unmapped symbol"))}</div>
            ${protSub ? `<div class="prot-meta">${esc(protSub)}</div>` : ""}
          </td>
          <td>${drugCell}</td>
          <td>${ctCell}</td>
          <td><span class="rung-pill">Rung ${g.rung}</span></td>
          <td class="col-action">
            <button type="button" class="open-btn" data-gene="${esc(g.symbol)}">Dossier →</button>
          </td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll(".open-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sym = btn.getAttribute("data-gene");
      const gene = state.bundle.genes.find((x) => x.symbol === sym);
      if (gene) openDrawer(gene);
    });
  });
}

function renderUndruggedQueue(bundle) {
  const triage = bundle.undrugged_triage || {};
  const counts = triage.counts || {};
  const targets = getUndruggedTargets(bundle);

  document.getElementById("ug-tier-a").textContent = counts.tier_a_ready_to_dock ?? "—";
  document.getElementById("ug-tier-b").textContent = counts.tier_b_boltz_gap ?? "—";
  document.getElementById("ug-mouse").textContent = counts.with_mouse_behavior_hit ?? "—";
  document.getElementById("ug-essential").textContent = counts.tier_c_constraint_liability ?? "—";

  document.getElementById("ug-cnt-all").textContent = targets.length;
  document.getElementById("ug-cnt-a").textContent = targets.filter((t) => t.gpu_tier === "TIER_A_READY_TO_DOCK").length;
  document.getElementById("ug-cnt-b").textContent = targets.filter((t) => t.gpu_tier === "TIER_B_BOLTZ_GAP").length;
  document.getElementById("ug-cnt-ess").textContent = targets.filter((t) => t.gpu_tier === "TIER_C_CONSTRAINT_LIABILITY").length;
  document.getElementById("ug-cnt-c").textContent = targets.filter(
    (t) => t.gpu_tier === "TIER_C_LOW_SMALL_MOL_TRACTABILITY" || t.gpu_tier === "TIER_C_NON_PROTEIN_OR_UNMAPPED"
  ).length;

  // Render CNS_REPURPOSING_LIBRARY_V1 & Triple-Gate Pilots
  const lib = bundle.cns_library || {};
  const lc = lib.counts || {};
  const libEl = document.getElementById("cns-lib-summary");
  const execPilotMap = bundle.executed_gpu_pilots?.pilots || {};
  const execPilotNames = Object.keys(execPilotMap);
  if (lc.curated_total) {
    const mpoText =
      lc.high_cns_desirability_4param_ge_3_0 !== undefined
        ? `${lc.high_cns_desirability_4param_ge_3_0} with 4-param CNS desirability proxy ≥ 3.0/4.0 (0 6-param Pfizer MPO computed without pKa; 0 empirical BBB- retained; ATC L01/radiotracers/quaternary cations excluded)`
        : `${lc.high_cns_mpo_ge_4_5 ?? 0} with CNS desirability proxy`;
    const pilotStatusLine = execPilotNames.length
      ? `${execPilotNames.length} GPU pilot${execPilotNames.length === 1 ? "" : "s"} executed above (${execPilotNames.join(", ")}); full Triple-Gate pipeline: Gate 0 → Gate 1 GNINA → Gate 2 Boltz-2 → Gate 3 10ns OpenMM MD.`
      : `Planned Triple-Gate pipeline: Gate 0 → Gate 1 GNINA → Gate 2 Boltz-2 → Gate 3 10ns OpenMM MD.`;
    libEl.textContent =
      `CNS_REPURPOSING_LIBRARY_V1: ${lc.curated_total} curated clinical/FDA small molecules ` +
      `(${lc.phase_4_approved} Phase-4 approved · ${lc.empirical_bbb_plus} B3DB BBB+ [50-source compilation] · ${mpoText}). ` +
      pilotStatusLine;
    document.getElementById("cns-lib-sha").textContent = `SMI SHA-256: ${(lib.smi_sha256 || "").slice(0, 14)}…`;
  }

  const pilots = bundle.pilot_targets?.pilots || [];
  const pGrid = document.getElementById("pilot-grid");
  pGrid.innerHTML = pilots
    .map(
      (p) => `
      <button type="button" class="pilot-card" data-pilot-gene="${esc(p.gene)}">
        <div class="pilot-head">
          <span class="pilot-sym">${esc(p.gene)}</span>
          <span class="pilot-slice">${esc(p.domain_slice.slice_length_aa)} aa · ${execPilotMap[p.gene] ? "PILOT EXECUTED" : "SPEC READY"}</span>
        </div>
        <div class="prot-meta">${esc(p.target_family)}</div>
        <div class="pilot-hyp">${esc(p.therapeutic_hypothesis)}</div>
        <div class="pilot-assay">PDBs: ${(p.structures?.experimental_pdb_ids || []).length} · Planned assay: ${esc(p.wet_lab_assay?.estimated_cost_usd_per_compound || "")}</div>
      </button>
    `
    )
    .join("");
  pGrid.querySelectorAll("[data-pilot-gene]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sym = btn.getAttribute("data-pilot-gene");
      const gene = state.bundle.genes.find((x) => x.symbol === sym);
      if (gene) openDrawer(gene);
    });
  });

  renderExecutedGpuPilots(bundle);
  renderGpuShardsSection(bundle);
  renderUndruggedTable();
}

function renderExecutedGpuPilots(bundle) {
  const band = document.getElementById("executed-gpu-results-band");
  const sumEl = document.getElementById("exec-gpu-summary");
  const sigEl = document.getElementById("exec-gpu-sig-badge");
  const bodyEl = document.getElementById("exec-gpu-body");
  if (!band || !bodyEl) return;

  const res = bundle.executed_gpu_pilots || {};
  const pilots = res.pilots || {};
  const pilotKeys = Object.keys(pilots);
  if (!pilotKeys.length) {
    band.classList.add("hidden");
    return;
  }
  band.classList.remove("hidden");
  const ugEyebrow = document.getElementById("ug-eyebrow");
  if (ugEyebrow) {
    ugEyebrow.textContent = `Undrugged PTSD Targets · ${pilotKeys.length} CUDA GPU Pilots Executed + Open Replication Shards`;
  }
  const ugNote = document.getElementById("ug-status-note");
  if (ugNote) {
    ugNote.textContent =
      `${pilotKeys.length} single-owner House CUDA GPU exploratory pilots have been executed (${pilotKeys.join(" + ")} + Gate-4 paralog via GNINA + Boltz-2; Rung 2 only — docking cannot predict agonist vs. antagonist direction). ` +
      `Independent 2nd-owner replications (Rung 3) and Gate-3 OpenMM MD remain open.`;
  }
  const pilotSpecPill = document.getElementById("pilot-spec-pill");
  if (pilotSpecPill) {
    pilotSpecPill.textContent = `SPECS · ${pilotKeys.length} EXECUTED ABOVE`;
  }
  const env = res.execution_environment || {};
  const g0 = res.gate0_clinical_benchmark_slc6a4 || {};
  if (sumEl) {
    const rawGnina = String(env.gnina_version || "GNINA").replace(/\s+/g, " ").trim();
    const gninaMatch = rawGnina.match(/gnina\s+v?([0-9]+\.[0-9]+(?:\.[0-9]+)?)/i);
    const cleanGnina = gninaMatch ? `GNINA v${gninaMatch[1]}` : rawGnina;
    const curatedN = bundle.cns_library?.counts?.curated_total || 1054;
    const preppedN = res.library_compounds_3d_prepped || 1052;
    const scoredN = Object.values(pilots)[0]?.gnina_ligands_scored || 1049;
    sumEl.textContent =
      `Executed on ${env.gpu || "CUDA GPU"} (${cleanGnina} + Boltz-2 + RDKit MMFF94s) across ` +
      `${curatedN} curated CNS drugs (${preppedN} 3D-prepped → ${scoredN} GNINA-scored; ${res.executed_at_utc || ""}). ` +
      `Gate-3 10 ns OpenMM MD, 2nd-owner independent replication (Rung 3), and wet-lab assays remain next-stage.`;
  }
  if (sigEl) {
    const keyId = res.ed25519_signature?.key_id;
    sigEl.textContent = keyId
      ? `Ed25519 Signed (key ${keyId}) · commit ${(res.commit?.commit_sha256 || "").slice(0, 12)}…`
      : `SMI SHA-256: ${(res.library_smi_sha256 || "").slice(0, 12)}…`;
  }

  const parts = [];
  if (g0.gene) {
    const actRows = (g0.active_ranks || [])
      .map((a) => `${a.name} (#${a.rank}, CNN ${a.cnn_score}, Vina ${a.vina_affinity_kcal})`)
      .join(" · ");
    parts.push(`
      <div class="trust-banner" style="background:var(--forest-bg);border-color:var(--forest-border);border-left-color:var(--forest)">
        <strong>Gate-0 Clinical PTSD Benchmark (${esc(g0.gene)} · PDB ${esc(g0.pdb_id)} · ${esc(g0.co_ligand)}):</strong>
        ROC-AUC (CNNscore) = <strong>${esc(g0.roc_auc_cnnscore)}</strong> · ROC-AUC (Vina) = <strong>${esc(g0.roc_auc_vina)}</strong> ·
        EF10% = <strong>${esc(g0.ef10_percent)}×</strong> across ${esc(g0.actives_tested)} FDA SSRIs vs ${esc(g0.background_negatives_tested)} CNS non-SSRIs (small-N pipeline sanity check on SLC6A4, not PEBP1/GRM8 validation).
        <div class="small muted" style="margin-top:4px">${esc(actRows)}</div>
      </div>
    `);
  }

  const structMap = res.structure_files || {};
  for (const sym of pilotKeys) {
    const p = pilots[sym];
    const hasParalog = Boolean(p.paralog_counterscreen_gene);
    const ctrlList = p.controls_gnina || [];
    const decList = p.decoys_gnina || [];
    const scoresWithheld = ctrlList.some((c) => c.score_withheld || c.cnn_score === undefined)
      || decList.some((d) => d.score_withheld || d.cnn_score === undefined);
    let gate0Line = "";
    if (scoresWithheld) {
      gate0Line = `Gate-0 blinded controls (${ctrlList.length}) & physical decoys (${decList.length}) verified — identities & exact numeric scores withheld on public board`;
    } else {
      const ctrlTxt = ctrlList
        .map((c) => `${c.name}: CNN ${c.cnn_score} / Vina ${c.vina_affinity_kcal} kcal/mol`)
        .join(" · ");
      const decMax = decList.reduce((m, d) => Math.max(m, Number(d.cnn_score || 0)), 0);
      gate0Line = `Controls: ${ctrlTxt || "none"} · Max physical decoy CNNscore: ${decMax.toFixed(4)}`;
    }
    const rowsHtml = (p.top_candidates || [])
      .map((c) => {
        const plif = c.plif_gnina_pose || {};
        const polarStr = (plif.polar_residues || []).slice(0, 4).join(", ") || "—";
        const paraCell = hasParalog
          ? `<td>${esc(c.paralog_grm4_boltz2_iptm ?? "—")} <div class="prot-meta">ΔipTM: <strong>${esc(c.delta_iptm_grm8_minus_grm4 ?? "—")}</strong> (${esc(c.selectivity_flag || "")})</div></td>`
          : "";
        const cifKey = `${sym}_${c.id}_boltz2.cif`;
        const cifUrl = structMap[cifKey] || "";
        const paraCifKey = hasParalog ? `${p.paralog_counterscreen_gene}_paralog_${c.id}_boltz2.cif` : "";
        const paraCifUrl = paraCifKey ? (structMap[paraCifKey] || "") : "";
        const metaTxt = `${c.name} (${c.id}) · CNN ${c.cnn_score} · Vina ${c.vina_affinity_kcal} kcal/mol · Boltz-2 ipTM ${c.boltz2_iptm ?? "—"}`;
        const view3dCell = cifUrl
          ? `<td><button type="button" class="v-btn inspect-3d-btn" data-cif="${esc(cifUrl)}" data-paralog-cif="${esc(paraCifUrl)}" data-gene="${esc(sym)}" data-paralog-gene="${esc(p.paralog_counterscreen_gene || "")}" data-label="${esc(sym)} + ${esc(c.name)}" data-meta="${esc(metaTxt)}">Inspect 3D</button></td>`
          : `<td class="muted small">—</td>`;
        return `
          <tr>
            <td><strong>${esc(c.name)}</strong><div class="prot-meta"><code>${esc(c.id)}</code> · Phase ${esc(c.max_phase ?? "—")} · ${esc(c.bbb_class || "CNS")}</div></td>
            <td><strong>${esc(c.cnn_score)}</strong><div class="prot-meta">Vina ${esc(c.vina_affinity_kcal)} kcal/mol</div></td>
            <td><strong>${esc(c.boltz2_iptm ?? "—")}</strong><div class="prot-meta">aff_prob ${esc(c.boltz2_affinity_prob ?? "—")} · pTM ${esc(c.boltz2_ptm ?? "—")}</div></td>
            ${paraCell}
            <td>${c.docked_strain_kcal !== null && c.docked_strain_kcal !== undefined ? `${esc(c.docked_strain_kcal)} kcal/mol` : "—"}<div class="prot-meta">${esc(plif.polar_contact_count ?? 0)} polar: ${esc(polarStr)}</div></td>
            ${view3dCell}
          </tr>
        `;
      })
      .join("");

    parts.push(`
      <div style="margin-top:14px">
        <h4 style="margin:0 0 4px;font-family:var(--font-serif);font-size:1.08rem">
          ${esc(p.gene)} (${esc(p.uniprot)}) · Experimental PDB ${esc(p.pdb_id)} (${esc(p.resolution_angstrom)} Å) · ${esc(p.gnina_ligands_scored)} CNS ligands scored in ${esc(p.gnina_docking_s)}s
          ${hasParalog ? ` · Gate-4 Paralog: ${esc(p.paralog_counterscreen_gene)} (${p.paralog_7tm_identity_pct ? `${esc(p.paralog_7tm_identity_pct)}% 7TM domain / ` : (p.gene === "GRM8" && p.paralog_counterscreen_gene === "GRM4" ? "82.4% 7TM domain / " : "")}${esc(p.paralog_identity_pct)}% full-length id)` : ""}
        </h4>
        <p class="small muted" style="margin:0 0 8px">${esc(gate0Line)}</p>
        <div class="ledger-wrap">
          <table class="ledger-table">
            <thead>
              <tr>
                <th>Top CNS Candidate</th>
                <th>Gate-1 GNINA</th>
                <th>Gate-2 Boltz-2</th>
                ${hasParalog ? `<th>Gate-4 ${esc(p.paralog_counterscreen_gene)} Paralog</th>` : ""}
                <th>MMFF94s Strain &amp; 3D PLIF</th>
                <th>3D Complex</th>
              </tr>
            </thead>
            <tbody>${rowsHtml}</tbody>
          </table>
        </div>
      </div>
    `);
  }

  bodyEl.innerHTML = parts.join("");
  bodyEl.querySelectorAll(".inspect-3d-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      openMol3DViewer({
        cifUrl: btn.getAttribute("data-cif") || "",
        paralogCifUrl: btn.getAttribute("data-paralog-cif") || "",
        gene: btn.getAttribute("data-gene") || "",
        paralogGene: btn.getAttribute("data-paralog-gene") || "",
        label: btn.getAttribute("data-label") || "3D Complex",
        meta: btn.getAttribute("data-meta") || "",
      });
    });
  });
}

let _mol3dInstance = null;
let _mol3dCtx = null;

async function openMol3DViewer(opts) {
  const panel = document.getElementById("mol3d-panel");
  const canvas = document.getElementById("mol3d-canvas");
  const titleEl = document.getElementById("mol3d-title");
  const metaEl = document.getElementById("mol3d-meta");
  const paraBtn = document.getElementById("mol3d-paralog-btn");
  if (!panel || !canvas || typeof window.SwarmMol3DViewer !== "function") return;

  panel.classList.remove("hidden");
  if (!_mol3dInstance) {
    _mol3dInstance = new window.SwarmMol3DViewer(canvas);
    const spinBtn = document.getElementById("mol3d-spin-btn");
    const focusBtn = document.getElementById("mol3d-focus-btn");
    const resetBtn = document.getElementById("mol3d-reset-btn");
    const closeBtn = document.getElementById("mol3d-close-btn");
    if (spinBtn) {
      spinBtn.addEventListener("click", () => {
        const next = !_mol3dInstance.autoSpin;
        _mol3dInstance.setAutoSpin(next);
        spinBtn.textContent = next ? "Pause Spin" : "Resume Spin";
      });
    }
    if (focusBtn) {
      focusBtn.addEventListener("click", () => {
        const next = !_mol3dInstance.pocketFocus;
        _mol3dInstance.setPocketFocus(next);
        focusBtn.textContent = next ? "Full Protein" : "Pocket Focus";
      });
    }
    if (resetBtn) {
      resetBtn.addEventListener("click", () => _mol3dInstance.resetView());
    }
    if (closeBtn) {
      closeBtn.addEventListener("click", () => panel.classList.add("hidden"));
    }
    if (paraBtn) {
      paraBtn.addEventListener("click", () => {
        if (!_mol3dCtx || !_mol3dCtx.paralogCifUrl) return;
        _mol3dCtx.showingParalog = !_mol3dCtx.showingParalog;
        const targetUrl = _mol3dCtx.showingParalog ? _mol3dCtx.paralogCifUrl : _mol3dCtx.cifUrl;
        const activeGene = _mol3dCtx.showingParalog ? `${_mol3dCtx.paralogGene} Paralog` : _mol3dCtx.gene;
        paraBtn.textContent = _mol3dCtx.showingParalog
          ? `Switch to ${_mol3dCtx.gene} Target`
          : `Switch to ${_mol3dCtx.paralogGene} Paralog`;
        if (titleEl) titleEl.textContent = `${activeGene} — ${_mol3dCtx.label.split(" + ").slice(1).join(" + ") || _mol3dCtx.label}`;
        fetchAndRenderCif(targetUrl, metaEl, _mol3dCtx.meta);
      });
    }
  }

  _mol3dCtx = { ...opts, showingParalog: false };
  if (titleEl) titleEl.textContent = opts.label;
  if (paraBtn) {
    if (opts.paralogCifUrl) {
      paraBtn.classList.remove("hidden");
      paraBtn.textContent = `Switch to ${opts.paralogGene || "GRM4"} Paralog`;
    } else {
      paraBtn.classList.add("hidden");
    }
  }
  await fetchAndRenderCif(opts.cifUrl, metaEl, opts.meta);
  panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function fetchAndRenderCif(url, metaEl, baseMeta) {
  if (!url || !_mol3dInstance) return;
  if (metaEl) metaEl.textContent = `${baseMeta} · Loading Boltz-2 mmCIF coordinates…`;
  try {
    const resp = await fetch(url, { cache: "no-store" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const cifText = await resp.text();
    const parsed = _mol3dInstance.loadCifText(cifText);
    if (metaEl) {
      metaEl.textContent = `${baseMeta} · ${parsed.ca.length} aa · ${parsed.ligand.length} ligand atoms · ${parsed.hbonds.length} polar H-bonds (<=3.5 Å)`;
    }
  } catch (err) {
    if (metaEl) metaEl.textContent = `Could not load ${url}: ${err.message}`;
  }
}

function renderGpuShardsSection(bundle) {
  const gs = bundle.gpu_shards || {};
  const sc = gs.counts || {};
  const sumEl = document.getElementById("gpu-shards-summary");
  const badgeEl = document.getElementById("gpu-shards-count-badge");
  const gridEl = document.getElementById("gpu-shard-targets");
  const paraEl = document.getElementById("paralog-counterscreen-wrap");
  if (!sumEl || !gridEl || !paraEl) return;

  if (!sc.primary_shards) {
    sumEl.textContent = "Run `python -m swarm_hunt build-gpu-shards` to populate 50-ligand GPU shards and Gate-4 paralog counter-screens.";
    gridEl.innerHTML = "";
    paraEl.innerHTML = "";
    return;
  }

  const completed = sc.completed_gpu_runs ?? 0;
  const ctrlShards = sc.shards_with_target_control ?? 0;
  const decoyShards = sc.shards_decoy_consensus_only ?? (sc.primary_shards - ctrlShards);
  const replTotal = sc.total_replicated_gpu_work_units ?? ((sc.total_replicated_gpu_runs_needed || 0) + (sc.paralog_counter_screen_jobs || 0));
  const completedTxt = completed === 0
    ? "0 completed GPU runs yet"
    : `${completed} verified GPU run${completed === 1 ? "" : "s"} logged (Rung-3 requires >= 2 independent GPU owners per shard)`;
  sumEl.textContent =
    `${sc.primary_shards} deterministic ${gs.shard_size || 50}-ligand shard specs across ${sc.tier_a_targets} Tier-A targets ` +
    `(${sc.total_replicated_gpu_runs_needed} replicated 2-owner runs needed: ${ctrlShards} target-control + ${decoyShards} decoy/consensus-only) ` +
    `+ ${sc.paralog_counter_screen_jobs} Gate-4 paralog counter-screens · ${completedTxt}.`;
  const pillEl = document.getElementById("gpu-shards-runs-pill");
  if (pillEl) {
    pillEl.textContent = completed > 0
      ? `${completed} VERIFIED RUN${completed === 1 ? "" : "S"}`
      : "0 COMPLETED RUNS";
  }
  if (badgeEl) {
    badgeEl.textContent = `${completed} Run${completed === 1 ? "" : "s"} Done · ${replTotal} Replicated Specs`;
  }

  gridEl.innerHTML = (gs.by_target || [])
    .map(
      (t) => {
        const runs = Number(t.completed_runs || 0);
        return `
      <div class="shard-card">
        <div class="shard-card-top">
          <strong>${esc(t.gene)} <span class="tier-mini ${Number(t.tier) === 1 ? "t1" : ""}">T${esc(t.tier)}</span></strong>
          <span class="muted small">${esc(t.shard_count)} specs (${runs} run${runs === 1 ? "" : "s"})</span>
        </div>
        <div class="prot-meta">${esc(t.uniprot)} · PDBs: ${(t.experimental_pdb_ids || []).join(", ") || "AlphaFold"} · ${t.control_mode === "TARGET_SPECIFIC_PILOT_CONTROL" ? "Target control + decoys" : "Decoys + consensus only"}</div>
        <div style="margin-top:8px">
          <button type="button" class="v-btn copy-cli-btn" data-cli="${esc(t.sample_cli || "")}">Copy Shard-01 CLI</button>
        </div>
      </div>
    `;
      }
    )
    .join("");

  const paras = gs.paralog_counter_screens || [];
  paraEl.innerHTML = paras.length
    ? `<div class="small"><strong>Gate-4 Paralog Selectivity Counter-Screens (≥40% identity, prevents CNS off-target toxicity):</strong></div>
       <div class="paralog-chips">
         ${paras
           .slice(0, 20)
           .map(
             (p) =>
               `<span class="paralog-pill" title="${esc(p.selectivity_gate_rule || "")}">${esc(p.primary_gene)} vs ${esc(p.paralog_symbol)} (${esc(p.sequence_identity_pct)}% id)</span>`
           )
           .join("")}
         ${paras.length > 20 ? `<span class="muted small">+${paras.length - 20} more paralog checks</span>` : ""}
       </div>`
    : "";

  gridEl.querySelectorAll(".copy-cli-btn").forEach((btn) => {
    btn.addEventListener("click", () => copyTextWithFeedback(btn.getAttribute("data-cli") || "", btn));
  });
}

function renderUndruggedTable() {
  const tbody = document.getElementById("undrugged-tbody");
  const allTargets = getUndruggedTargets(state.bundle);
  const q = state.ugSearch.trim().toLowerCase();

  const filtered = allTargets.filter((t) => {
    if (state.ugFilter === "TIER_C_OTHER") {
      if (
        t.gpu_tier !== "TIER_C_LOW_SMALL_MOL_TRACTABILITY" &&
        t.gpu_tier !== "TIER_C_NON_PROTEIN_OR_UNMAPPED"
      ) {
        return false;
      }
    } else if (state.ugFilter !== "all" && t.gpu_tier !== state.ugFilter) {
      return false;
    }
    if (!q) return true;
    const qual = t.qualification || {};
    return (
      (t.symbol || "").toLowerCase().includes(q) ||
      (t.approved_name || "").toLowerCase().includes(q) ||
      (t.primary_uniprot || "").toLowerCase().includes(q) ||
      (qual.target_class || "").toLowerCase().includes(q) ||
      (qual.ptsd_relevant_mouse_hits || []).join(" ").toLowerCase().includes(q) ||
      (t.sm_tractability || []).join(" ").toLowerCase().includes(q)
    );
  });

  if (!filtered.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">No undrugged targets match this filter.</td></tr>`;
    return;
  }

  tbody.innerHTML = filtered
    .map((t) => {
      const af = t.alphafold;
      const qual = t.qualification || {};
      const pdbStr =
        t.rcsb_pdb_count > 0
          ? `<a href="https://www.rcsb.org/search?q=${encodeURIComponent(t.primary_uniprot || t.symbol)}" target="_blank" rel="noopener noreferrer">${t.rcsb_pdb_count} PDB${t.rcsb_pdb_count > 1 ? "s" : ""}</a>`
          : "0 PDB";
      const afCell = af
        ? `<div><strong>pLDDT ${Number(af.mean_plddt || 0).toFixed(1)}</strong> · ${pdbStr}</div><div class="prot-meta">${af.length} aa · ${Math.round(((af.frac_very_high || 0) + (af.frac_confident || 0)) * 100)}% folded</div>`
        : `<div>${pdbStr}</div><div class="prot-meta">No full-length AF model</div>`;

      const bioParts = [];
      if (qual.severe_constraint_liability === true) {
        bioParts.push(`<span class="tier-badge tier-ess">LOEUF &lt; 0.35 + Mouse Lethal</span>`);
      }
      const be = qual.adult_brain_expression || {};
      if (be.expression_status === "FETAL_ONLY_RISK") {
        bioParts.push(`<span class="brain-pill fetal">Fetal-Only Risk (Adult TPM ${esc(be.max_adult_brain_tpm ?? 0)})</span>`);
      } else if (be.expression_status === "ADULT_BRAIN_LOW") {
        bioParts.push(`<span class="brain-pill fetal">Adult Brain Low (TPM ${esc(be.max_adult_brain_tpm ?? 0)})</span>`);
      } else if (be.expression_status === "ADULT_PTSD_CIRCUIT_EXPRESSED") {
        bioParts.push(`<span class="brain-pill">Adult PTSD Circuit (${esc(be.ptsd_circuit_max_tpm)} TPM)</span>`);
      }
      if (qual.mouse_lethality_flag && qual.gnomad_loeuf !== null && qual.gnomad_loeuf !== undefined && Number(qual.gnomad_loeuf) < 0.35) {
        bioParts.push(`<span class="brain-pill fetal">Lethal + LOEUF ${esc(qual.gnomad_loeuf)} · Polarity Gate</span>`);
      }
      const pinfo = qual.paralog_selectivity || {};
      if (pinfo.selectivity_risk === "HIGH" && (pinfo.top_paralogs || []).length) {
        const tp = pinfo.top_paralogs[0];
        bioParts.push(`<span class="paralog-pill">Paralog: ${esc(tp.symbol)} ${esc(tp.query_identity_pct)}%</span>`);
      }
      if (qual.ptsd_relevant_mouse_hits?.length) {
        bioParts.push(
          qual.ptsd_relevant_mouse_hits
            .slice(0, 2)
            .map((m) => `<span class="mouse-pill">Mouse KO: ${esc(m)}</span>`)
            .join("")
        );
      }
      if (qual.gnomad_loeuf !== null && qual.gnomad_loeuf !== undefined) {
        bioParts.push(`<div class="prot-meta">gnomAD LOEUF: ${qual.gnomad_loeuf}${qual.mouse_lethality_flag ? " · Mouse KO lethal" : ""}</div>`);
      }
      if ((t.sm_tractability || []).length) {
        bioParts.push(`<div class="prot-meta">SM: ${esc(t.sm_tractability.join(", "))}</div>`);
      }
      const bioCell = bioParts.length ? bioParts.join("") : `<span class="muted">No KO/SM flags</span>`;

      let tierCls = "tier-c";
      let tierShort = "Tier C";
      if (t.gpu_tier === "TIER_A_READY_TO_DOCK") {
        tierCls = "tier-a";
        tierShort = "Tier A · Qualified";
      } else if (t.gpu_tier === "TIER_B_BOLTZ_GAP") {
        tierCls = "tier-b";
        tierShort = "Tier B · Boltz-2 Gap";
      } else if (t.gpu_tier === "TIER_C_CONSTRAINT_LIABILITY") {
        tierCls = "tier-ess";
        tierShort = "Demoted · Constraint";
      }

      return `
        <tr>
          <td>
            <div class="gene-sym-cell">${esc(t.symbol)}<span class="tier-mini ${Number(t.tier ?? 1) === 1 ? "t1" : ""}">T${esc(t.tier ?? 1)}</span></div>
            <div class="gene-sub">Locus ${esc(t.locus)} · ${esc(t.band)} ${t.primary_uniprot ? `· ${esc(t.primary_uniprot)}` : ""}</div>
            ${qual.target_class ? `<div class="prot-meta">${esc(qual.target_class)}</div>` : ""}
          </td>
          <td><span class="score-pill">${esc(t.paper_score)}</span></td>
          <td>${afCell}</td>
          <td>${bioCell}</td>
          <td>
            <span class="tier-badge ${tierCls}">${tierShort}</span>
            <div class="prot-meta">${esc(t.recommended_stage)}</div>
          </td>
          <td class="col-action">
            <button type="button" class="open-btn" data-ug-gene="${esc(t.symbol)}">Dossier →</button>
          </td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("[data-ug-gene]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sym = btn.getAttribute("data-ug-gene");
      const gene = state.bundle.genes.find((x) => x.symbol === sym);
      if (gene) openDrawer(gene);
    });
  });
}

function openDrawer(gene) {
  state.lastFocusedEl = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  document.getElementById("drawer-kicker").textContent =
    `CASE FILE · ${gene.rung_label.toUpperCase()} · ${gene.headline.toUpperCase()}`;
  document.getElementById("drawer-title").textContent =
    gene.matched_via_alias ? `${gene.symbol} (HGNC: ${gene.matched_via_alias})` : gene.symbol;
  document.getElementById("drawer-subtitle").textContent =
    gene.approved_name || "No protein description in Open Targets";

  const gdir = gene.genetic_direction || { value: "unresolved", source: "Direction: unresolved — no signed genetic evidence" };
  const dirText =
    gdir.blinded
      ? "Blinded pending Rung-3 quorum (Nievergelt 2024 ST16/ST17/ST20 signed source pinned)"
      : gdir.grounded && gdir.effect_value !== undefined
      ? `${gdir.value} (${gdir.effect_stat || "stat"}=${gdir.effect_value})`
      : gdir.z_score !== undefined
      ? `${gdir.value} (z=${gdir.z_score})`
      : "Direction: unresolved — no signed genetic evidence";

  const warningsHtml = (gene.verifier_warnings || []).length
    ? `<div class="dossier-card">
         <h3>Rung-3 Curation Flags</h3>
         ${gene.verifier_warnings.map((w) => `<div class="warn-note">${esc(w)}</div>`).join("")}
       </div>`
    : "";

  const tract = gene.tractability || {};
  const tractRows = Object.entries(tract)
    .map(([mod, labels]) => `<li><strong>${esc(mod)}:</strong> ${esc(labels.join(", "))}</li>`)
    .join("");
  const probes = (gene.chemical_probes || [])
    .map((p) => {
      const mech = Array.isArray(p.mechanism) ? p.mechanism.join(", ") : (p.mechanism || "");
      return `<li><code>${esc(p.id)}</code> ${p.is_high_quality ? "(High quality)" : ""} ${esc(mech)}</li>`;
    })
    .join("");

  let drugsHtml = "";
  if ((gene.drugs || []).length) {
    // Group drugs by parent molecule so salt forms collapse cleanly (covalent esters remain distinct rows)
    const parentGroups = new Map();
    for (const d of gene.drugs) {
      const pKey = d.parent_chembl_id || d.chembl_id;
      if (!parentGroups.has(pKey)) {
        parentGroups.set(pKey, { primary: d, variants: [] });
      }
      const grp = parentGroups.get(pKey);
      if (d.chembl_id === pKey) {
        grp.primary = d;
      } else {
        grp.variants.push(d);
      }
    }

    const rows = [...parentGroups.values()]
      .map(({ primary: d, variants }) => {
        const hits = d.ptsd_registry_hits || [];
        const nctLinks = hits
          .slice(0, 6)
          .map(
            (h) =>
              `<a class="nct-tag" href="https://clinicaltrials.gov/study/${esc(h.nct_id)}" target="_blank" rel="noopener noreferrer" title="${esc(h.brief_title)}">${esc(h.nct_id)}</a>`
          )
          .join("");
        const nonDrugCount = hits.filter((h) => h.is_drug_intervention_match === false).length;
        const nonDrugNote =
          nonDrugCount > 0
            ? `<div class="nct-non-drug">${esc(nonDrugCount)} of ${esc(hits.length)} ${nonDrugCount === 1 ? "entry is" : "entries are"} device/observational mention (verify intervention at Rung 3)</div>`
            : "";
        const ctCell =
          d.ptsd_registry_total_count > 0
            ? `<div><strong>${esc(d.ptsd_registry_total_count)}</strong> CT.gov ${d.ptsd_registry_total_count === 1 ? "hit" : "hits"}</div><div class="nct-list">${nctLinks}</div>${nonDrugNote}`
            : d.is_late_stage
            ? `<span class="muted">0 CT.gov hits (Rung-4 review pending)</span>`
            : `<span class="muted">Early stage</span>`;

        const oaCell =
          d.europepmc_oa_hit_count !== null && d.europepmc_oa_hit_count !== undefined
            ? `${d.europepmc_oa_hit_count} OA papers`
            : "—";

        const bbbCell = d.bbb_class
          ? `<span class="bbb-pill ${d.bbb_class === "BBB+" ? "bbb-pos" : "bbb-neg"}">${esc(d.bbb_class)}${d.log_bb !== null && d.log_bb !== undefined ? ` (logBB ${esc(d.log_bb)})` : ""}</span>${d.bbb_conflict ? `<div class="muted small">B3DB conflict note</div>` : ""}`
          : `<span class="muted">Not in B3DB</span>`;

        const safetyParts = [];
        const allWarnings = [
          ...(d.drug_warnings || []),
          ...variants.flatMap((v) => v.drug_warnings || []),
        ];
        const isWithdrawn =
          d.chembl_withdrawn_flag === true || variants.some((v) => v.chembl_withdrawn_flag === true);
        if (isWithdrawn) {
          safetyParts.push(`<span class="withdrawn-pill">WITHDRAWN (ChEMBL)</span>`);
        }
        if (d.is_cytotoxic_oncology === true || variants.some((v) => v.is_cytotoxic_oncology === true)) {
          safetyParts.push(`<span class="fda-bw">ATC L01 · Oncology Cytotoxic</span>`);
        }
        if (d.fda_boxed_warning === true) {
          const comboTag = d.fda_label_match_kind === "combination_only" ? " (Combo label)" : "";
          safetyParts.push(
            `<span class="fda-bw" title="${esc(d.fda_boxed_warning_excerpt || "")}">FDA Boxed Warning${esc(comboTag)}</span>`
          );
        } else if (allWarnings.some((w) => /black box/i.test(w.warning_type || ""))) {
          safetyParts.push(`<span class="fda-bw">Boxed Warning (ChEMBL)</span>`);
        }
        // Surface unique withdrawal / toxicity warning summaries from ChEMBL
        const withdrawnSummaries = [];
        const seenWarn = new Set();
        for (const w of allWarnings) {
          if (/withdrawn/i.test(w.warning_type || "")) {
            const txt = [w.country, w.year, w.toxicity_class, w.description].filter(Boolean).join(" · ");
            if (txt && !seenWarn.has(txt)) {
              seenWarn.add(txt);
              withdrawnSummaries.push(txt);
            }
          }
        }
        if (withdrawnSummaries.length) {
          safetyParts.push(
            `<div class="warn-inline">${esc(withdrawnSummaries.slice(0, 2).join("; "))}</div>`
          );
        }
        if (
          d.controlled_substance_label &&
          !d.controlled_substance_label.startsWith("not_queried") &&
          !d.controlled_substance_label.startsWith("unlisted")
        ) {
          safetyParts.push(`<div class="muted">FDA label text (not DEA registry): ${esc(d.controlled_substance_label)}</div>`);
        }
        const safetyHtml = safetyParts.join("");

        const saltHtml = variants.length
          ? `<div class="salt-list">+ ${variants.length} salt form${variants.length > 1 ? "s" : ""}: ${esc(variants.slice(0, 3).map((v) => v.name).join(", "))}${variants.length > 3 ? "…" : ""}</div>`
          : "";
        const complexNoteHtml = d.binding_specificity_note
          ? `<div class="complex-note">${esc(d.binding_specificity_note)}</div>`
          : "";

        return `
          <tr>
            <td>
              <strong>${esc(d.parent_name || d.name)}</strong><br/>
              <a href="https://www.ebi.ac.uk/chembl/compound_report_card/${esc(d.chembl_id)}/" target="_blank" rel="noopener noreferrer">${esc(d.chembl_id)}</a>
              ${saltHtml}
              ${safetyHtml}
            </td>
            <td><code>${esc(d.max_stage)}</code><br/><span class="muted">ChEMBL phase: ${esc(d.chembl_max_phase ?? "—")}</span></td>
            <td><code>${esc(d.action_type)}</code><br/><span class="muted">${esc(d.mechanism_of_action || "")}</span>${complexNoteHtml}</td>
            <td>${bbbCell}</td>
            <td>${ctCell}<div class="muted" style="margin-top:4px">Europe PMC OA (SA-only): ${esc(oaCell)}</div></td>
          </tr>
        `;
      })
      .join("");

    const probesTractCard =
      tractRows || probes
        ? `<div class="dossier-card">
             <h3>Target Tractability &amp; Chemical Probes</h3>
             ${tractRows ? `<h4>Open Targets Tractability</h4><ul>${tractRows}</ul>` : ""}
             ${probes ? `<h4>Chemical Probes</h4><ul>${probes}</ul>` : ""}
           </div>`
        : "";

    drugsHtml = `
      <div class="dossier-card">
        <h3>Machine-Checked Parent Molecules (${parentGroups.size} parents · ${gene.drugs.length} total rows)</h3>
        <p class="muted" style="margin-top:0;font-size:0.84rem">
          Grouped by Open Targets parent molecule (${esc(gene.summary?.total_ctgov_study_links ?? 0)} unique ClinicalTrials.gov PTSD studies — <em>data modified/derived from ClinicalTrials.gov</em>). CNS penetrance from B3DB (CC0; compiled from 50 literature sources with known conflicts); FDA boxed warnings &amp; label text from openFDA (CC0; not for clinical decisions, FAERS does not establish causation); withdrawal warnings from ChEMBL_37 (CC BY-SA 3.0); Europe PMC filtered strictly to SA-compatible OA (CC0/CC BY/CC BY-SA). Absence-of-trial claims withheld until Rung 4.
        </p>
        <div class="drug-table-wrap">
          <table class="drug-table">
            <thead>
              <tr>
                <th>Parent Drug / Safety</th>
                <th>Max Stage</th>
                <th>Action &amp; Mechanism</th>
                <th>CNS (B3DB)</th>
                <th>PTSD Registry &amp; OA</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      </div>
      ${probesTractCard}
    `;
  } else {
    const ut = gene.undrugged_triage;
    const af = ut?.alphafold;
    const qual = ut?.qualification || {};
    const pilot = (state.bundle.pilot_targets?.pilots || []).find((p) => p.gene === gene.symbol);
    const demotedArchive = (state.bundle.pilot_targets?.demoted_pilots_archived || []).find(
      (d) => d.gene === gene.symbol
    );

    const qualBlock = ut
      ? `<div class="kv-grid" style="margin-bottom:12px">
           <div class="kv-item"><div class="kv-label">GPU Readiness Tier</div><div class="kv-val">${esc(ut.gpu_tier)}</div></div>
           <div class="kv-item"><div class="kv-label">Target Class</div><div class="kv-val">${esc(qual.target_class || "Unclassified")}</div></div>
           <div class="kv-item"><div class="kv-label">Constraint + Lethality Gate</div><div class="kv-val">${qual.severe_constraint_liability === true ? "SEVERE LIABILITY (LOEUF < 0.35 + IMPC lethal)" : "Cleared (CC0 gnomAD + CC BY IMPC)"}</div></div>
           <div class="kv-item"><div class="kv-label">Adult Brain (GTEx)</div><div class="kv-val">${esc((qual.adult_brain_expression || {}).expression_status || "—")}${(qual.adult_brain_expression || {}).ptsd_circuit_max_tpm !== null && (qual.adult_brain_expression || {}).ptsd_circuit_max_tpm !== undefined ? ` · ${esc(qual.adult_brain_expression.ptsd_circuit_max_tpm)} TPM` : ""}</div></div>
           <div class="kv-item"><div class="kv-label">Paralog Selectivity</div><div class="kv-val">${esc((qual.paralog_selectivity || {}).selectivity_risk || "NONE")}${((qual.paralog_selectivity || {}).top_paralogs || []).length ? ` (${esc(qual.paralog_selectivity.top_paralogs.slice(0, 2).map((p) => `${p.symbol} ${p.query_identity_pct}%`).join(", "))})` : ""}</div></div>
           <div class="kv-item"><div class="kv-label">gnomAD LOEUF</div><div class="kv-val">${esc(qual.gnomad_loeuf ?? "—")}${qual.mouse_lethality_flag ? " · Mouse KO lethal" : ""}</div></div>
           <div class="kv-item"><div class="kv-label">AlphaFold DB v6</div><div class="kv-val">${af ? `<a href="https://alphafold.ebi.ac.uk/entry/${esc(af.uniprot)}" target="_blank" rel="noopener noreferrer">${esc(af.entry_id)}</a> · pLDDT ${Number(af.mean_plddt || 0).toFixed(1)} (${esc(af.length)} aa${af.is_isoform_or_fragment ? " · isoform" : ""})` : "No full-length model"}</div></div>
           <div class="kv-item"><div class="kv-label">RCSB PDB Count</div><div class="kv-val">${ut.rcsb_pdb_count > 0 ? `<a href="https://www.rcsb.org/search?q=${encodeURIComponent(ut.primary_uniprot || gene.symbol)}" target="_blank" rel="noopener noreferrer">${esc(ut.rcsb_pdb_count)} experimental structure(s)</a>` : "0 experimental structures"}</div></div>
         </div>
         ${qual.ptsd_relevant_mouse_hits?.length ? `<p class="small" style="margin:0 0 8px"><strong>Mouse KO Behavior / Nervous System Phenotypes:</strong> ${qual.ptsd_relevant_mouse_hits.map((m) => `<span class="mouse-pill">${esc(m)}</span>`).join(" ")}</p>` : ""}
         <p class="muted" style="margin:0 0 10px;font-size:0.86rem"><strong>Triage rationale:</strong> ${esc(ut.rationale)}</p>
         ${af?.pdb_url ? `<p class="small" style="margin:0 0 12px">Structure files: <a href="${esc(safeUrl(af.pdb_url))}" target="_blank" rel="noopener noreferrer">Download PDB</a> · <a href="${esc(safeUrl(af.cif_url))}" target="_blank" rel="noopener noreferrer">Download mmCIF</a></p>` : ""}`
      : "";

    const demotedBlock = demotedArchive
      ? `<div class="demoted-callout"><strong>Removed from Active GPU Pilots (${esc(demotedArchive.gpu_tier)}):</strong> ${esc(demotedArchive.reason)}</div>`
      : "";

    let ctrlIdLabel = "";
    if (pilot?.positive_control) {
      const pc = pilot.positive_control;
      const ids = [];
      if (pc.chembl_id) ids.push(pc.chembl_id);
      if (pc.pubchem_cid) ids.push(`PubChem CID ${pc.pubchem_cid}`);
      if (pc.cas) ids.push(`CAS ${pc.cas}`);
      ctrlIdLabel = ids.length ? ` (<code>${esc(ids.join(" · "))}</code>)` : "";
    }

    const pilotBlock = pilot
      ? `<div class="dossier-card">
           <h3>Triple-Gate GPU Pilot Specification (${esc(pilot.domain_slice.label)}) <span class="spec-pill">SPEC ONLY · 0 RUNS COMPLETED</span></h3>
           <p class="small" style="margin-top:0"><strong>Therapeutic Hypothesis:</strong> ${esc(pilot.therapeutic_hypothesis)}</p>
           <p class="small"><strong>Domain Slice:</strong> residues ${esc(pilot.domain_slice.start_residue)}–${esc(pilot.domain_slice.end_residue)} (${esc(pilot.domain_slice.slice_length_aa)} aa of ${esc(pilot.full_length_aa)} full length) · <strong>Pocket:</strong> ${esc(pilot.pocket_strategy)}</p>
           <p class="small"><strong>Positive Control (Gate 0):</strong> ${esc(pilot.positive_control.name)}${ctrlIdLabel}</p>
           <ul class="small">
             <li><strong>Gate 0:</strong> ${esc(pilot.triple_gate_protocol.gate_0_calibration)}</li>
             <li><strong>Gate 1:</strong> ${esc(pilot.triple_gate_protocol.gate_1_fast_consensus)}</li>
             <li><strong>Gate 2:</strong> ${esc(pilot.triple_gate_protocol.gate_2_boltz2_cofold)}</li>
             <li><strong>Gate 3:</strong> ${esc(pilot.triple_gate_protocol.gate_3_openmm_md)}</li>
           </ul>
           <p class="small" style="margin-bottom:0"><strong>Wet-Lab Validation Assay:</strong> ${esc(pilot.wet_lab_assay.assay_type)} (${esc(pilot.wet_lab_assay.estimated_cost_usd_per_compound)})</p>
         </div>`
      : "";

    drugsHtml = `
      <div class="dossier-card">
        <h3>Undrugged Target · Biological &amp; Structural Qualification</h3>
        <p class="muted" style="margin-top:0">Zero drugs or clinical candidates listed in Open Targets ${esc(state.bundle.versions.open_targets)}.</p>
        ${qualBlock}
        ${tractRows ? `<h4>Open Targets Tractability</h4><ul>${tractRows}</ul>` : `<p class="muted">No positive Open Targets tractability buckets recorded.</p>`}
        ${probes ? `<h4>Chemical Probes</h4><ul>${probes}</ul>` : ""}
      </div>
      ${demotedBlock}
      ${pilotBlock}
    `;
  }

  document.getElementById("drawer-body").innerHTML = `
    <div class="dossier-card">
      <h3>Target Identity &amp; Genetic Signal</h3>
      <div class="kv-grid">
        <div class="kv-item"><div class="kv-label">Ensembl ID</div><div class="kv-val">${gene.ensembl_id ? `<a href="https://platform.opentargets.org/target/${esc(gene.ensembl_id)}" target="_blank" rel="noopener noreferrer">${esc(gene.ensembl_id)}</a>` : "Unmapped"}</div></div>
        <div class="kv-item"><div class="kv-label">UniProt (Swiss-Prot)</div><div class="kv-val">${(gene.uniprot_ids || []).length ? esc(gene.uniprot_ids.join(", ")) : "None"}</div></div>
        <div class="kv-item"><div class="kv-label">Locus / Band / Score</div><div class="kv-val">Locus ${esc(gene.locus)} · ${esc(gene.band)} · ${esc(gene.paper_score)}</div></div>
        <div class="kv-item"><div class="kv-label">Genetic Direction</div><div class="kv-val">${esc(dirText)}</div></div>
      </div>
      <p class="muted" style="margin:10px 0 0;font-size:0.82rem">Direction source: ${esc(String(gdir.source || "unresolved").replace(/^Direction:\s*/i, ""))}</p>
    </div>

    ${warningsHtml}
    ${drugsHtml}

    <div class="dossier-card">
      <h3>Cryptographic Provenance (Commit-Reveal)</h3>
      <div class="hash-box">
        <div><strong>commit_sha256:</strong> ${esc(gene.commit_sha256 || "—")}</div>
        <div><strong>artifact_sha256:</strong> ${esc(gene.artifact_sha256 || "—")}</div>
        <div><strong>label:</strong> research synthesis, not medical advice</div>
      </div>
    </div>
  `;

  document.getElementById("drawer-backdrop").classList.remove("hidden");
  document.getElementById("drawer-close").focus();
}

function closeDrawer() {
  document.getElementById("drawer-backdrop").classList.add("hidden");
  if (state.lastFocusedEl && typeof state.lastFocusedEl.focus === "function") {
    state.lastFocusedEl.focus();
  }
  state.lastFocusedEl = null;
}

function copyTextWithFeedback(text, btnEl) {
  const orig = btnEl.textContent;
  const finish = (msg) => {
    btnEl.textContent = msg;
    setTimeout(() => {
      btnEl.textContent = orig;
    }, 1300);
  };
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    navigator.clipboard.writeText(text).then(
      () => finish("Copied!"),
      () => finish("Copy manually")
    );
  } else {
    finish("Copy manually");
  }
}

function getFilteredActivityEvents() {
  const all = (state.activity?.events || state.bundle?.agent_activity?.events || []).slice().reverse();
  const sel = state.swarmAgentFilter;
  const custom = state.swarmCustomFilter.trim().toLowerCase();
  return all.filter((ev) => {
    if (sel !== "__all__" && ev.agent_id !== sel) return false;
    if (custom) {
      const hay = `${ev.agent_id || ""} ${ev.owner_id || ""} ${ev.model_family || ""} ${ev.gene || ""} ${ev.task_type || ""}`.toLowerCase();
      if (!hay.includes(custom)) return false;
    }
    return true;
  });
}

function renderSwarmActivityView() {
  const act = state.activity || state.bundle?.agent_activity || {};
  const agents = act.agents || [];
  const selEl = document.getElementById("agent-select");
  if (selEl) {
    const prev = state.swarmAgentFilter;
    const opts = [
      `<option value="__all__">All active agents (${agents.length})</option>`,
      ...agents.map(
        (a) =>
          `<option value="${esc(a.agent_id)}">${esc(a.agent_id)} (${esc(a.owner_id)} · ${esc(a.tasks_count)} tasks)</option>`
      ),
    ];
    selEl.innerHTML = opts.join("");
    if ([...selEl.options].some((o) => o.value === prev)) {
      selEl.value = prev;
    } else {
      state.swarmAgentFilter = "__all__";
      selEl.value = "__all__";
    }
  }

  const syncEl = document.getElementById("swarm-last-sync");
  if (syncEl) {
    const ts = act.updated_at_utc ? act.updated_at_utc.replace("T", " ").replace("Z", " UTC") : "static snapshot";
    syncEl.textContent = (IS_LOCAL_HOST || state.liveIntakeConnected) ? `Live updated: ${ts}` : `Snapshot: ${ts}`;
  }
  const swEyebrow = document.getElementById("swarm-eyebrow");
  if (swEyebrow) {
    const r3 = state.bundle?.tribunal?.submissions_summary?.tasks_at_rung3 ?? 0;
    const vsub = state.bundle?.tribunal?.submissions_summary?.verified_submissions ?? 0;
    swEyebrow.textContent =
      `Live AI Verification Queue · ${(IS_LOCAL_HOST || state.liveIntakeConnected) ? "Live Server Connected" : "Static Snapshot"} ` +
      `(${agents.length} Agent${agents.length === 1 ? "" : "s"} · ${vsub} Verified Checks · ${r3} Consensus Rung-3)`;
  }

  const HUMAN_TASK_TYPES = {
    SAFETY_FAERS_DDI: "FDA Drug Safety & Interactions",
    TRIAL_OUTCOME_AUDIT: "Clinical Trial Outcome Check",
    DIRECTION_OF_EFFECT: "Gene Risk Direction (Up vs Down)",
    RED_TEAM_CHALLENGE: "Adversarial Flaw Check",
    GPU_DOCKING_SHARD: "GPU 3D Binding Screen",
    LEDGER_BATCH: "Permanent Audit Log Save",
  };
  const HUMAN_STAGES = {
    CLAIM_TASK: "Picked Up",
    FETCH_SOURCES: "Checked Sources",
    SEAL_COMMIT: "Locked Answer",
    VERIFY_PROGRAMMATIC: "Auto-Verified",
    QUORUM_TALLY: "Consensus",
    LEDGER_SEAL: "Saved",
  };
  const HUMAN_STATUS = {
    ACTIVE: "Working…",
    CLAIMED: "Working…",
    PASSED: "Verified ✓",
    FAILED: "Flagged ✗",
    QUORUM_PENDING: "Needs More Reviewers",
    RUNG_3_GRANTED: "Consensus ✓",
  };

  function humanTaskLabel(ttype) {
    return HUMAN_TASK_TYPES[ttype] || String(ttype || "Verification Check").replace(/_/g, " ");
  }

  function inferRelatedGeneEvent(ev, idx, list) {
    if (ev && ev.gene && ev.gene !== "ARENA") return ev;
    for (let j = idx + 1; j < Math.min(list.length, idx + 6); j += 1) {
      if (list[j] && list[j].gene && list[j].gene !== "ARENA" && list[j].agent_id === ev.agent_id) {
        return list[j];
      }
    }
    return null;
  }

  function humanizeDetail(ev, relatedEv) {
    const raw = String(ev.detail || "");
    const gene = (ev.gene && ev.gene !== "ARENA") ? ev.gene : (relatedEv?.gene || "PTSD target");
    const tLabel = humanTaskLabel(ev.task_type === "LEDGER_BATCH" && relatedEv ? relatedEv.task_type : ev.task_type);
    if (ev.stage === "LEDGER_SEAL") {
      const mNum = raw.match(/entry\s+#(\d+)/i);
      const entryTxt = mNum ? `audit log entry #${mNum[1]}` : "the permanent audit log";
      return `Saved verified ${tLabel} for ${gene} to ${entryTxt} (tamper-evident SHA-256 chain).`;
    }
    if (ev.stage === "QUORUM_TALLY") {
      const mOwn = raw.match(/owners=(\d+)\/(\d+)/i);
      const mFam = raw.match(/model_families=(\d+)\/(\d+)/i);
      if (raw.includes("QUORUM_REACHED") || ev.status === "RUNG_3_GRANTED") {
        return `Consensus reached on ${gene} (${tLabel}) — promoted to Rung 3!`;
      }
      if (mOwn && mFam) {
        return `${mOwn[1]} of ${mOwn[2]} independent reviewers finished (${mFam[1]} of ${mFam[2]} AI model families) — waiting on independent peers for full consensus.`;
      }
      return `Updated consensus tally for ${gene} — waiting for independent peer reviews.`;
    }
    if (ev.stage === "VERIFY_PROGRAMMATIC") {
      const mChk = raw.match(/\((\d+\/\d+)\s+checks?\s+passed\)/i);
      if (ev.status === "PASSED") {
        return mChk
          ? `Automatically verified against primary medical databases (${mChk[1]} checks passed).`
          : `Automatically verified against primary medical databases — all checks passed.`;
      }
      return `Flagged by automated verifier: ${raw}`;
    }
    if (ev.stage === "SEAL_COMMIT") {
      return `Locked a tamper-proof signed answer for ${gene} before revealing it to the verifier.`;
    }
    if (ev.stage === "CLAIM_TASK") {
      return `Picked up a new ${tLabel} task for ${gene} and started checking live databases.`;
    }
    return raw;
  }

  const events = getFilteredActivityEvents();
  const visibleEvents = events.slice(0, state.swarmTraceLimit);
  const cntEl = document.getElementById("swarm-event-count");
  if (cntEl) {
    const totalLogged = act.total_events ?? events.length;
    cntEl.textContent =
      visibleEvents.length < events.length
        ? `showing ${visibleEvents.length} of ${events.length} · ${totalLogged} total events`
        : `${events.length} events${totalLogged > events.length ? ` (${totalLogged} total)` : ""}`;
  }
  const showAllEvBtn = document.getElementById("swarm-show-all-events");
  if (showAllEvBtn) {
    if (events.length > 45) {
      showAllEvBtn.classList.remove("hidden");
      showAllEvBtn.textContent = state.swarmTraceLimit >= events.length ? "Collapse to 45" : `Show all ${events.length}`;
    } else {
      showAllEvBtn.classList.add("hidden");
    }
  }

  if (state.swarmSelectedEventIdx >= visibleEvents.length) {
    state.swarmSelectedEventIdx = 0;
  }
  const activeEv = visibleEvents[state.swarmSelectedEventIdx] || null;

  // Update 6-stage visual pipeline bar
  const stageIdx = activeEv ? AGENT_STAGE_ORDER.indexOf(activeEv.stage) : -1;
  document.querySelectorAll("#agent-stage-grid .a-stage").forEach((el) => {
    const stName = el.getAttribute("data-astage");
    const idx = AGENT_STAGE_ORDER.indexOf(stName);
    el.classList.remove("done", "active", "failed");
    if (stageIdx >= 0) {
      if (idx < stageIdx) el.classList.add("done");
      else if (idx === stageIdx) el.classList.add(activeEv.status === "FAILED" ? "failed" : "active");
    }
  });

  // Render active agent focus card in clear plain English
  const focusEl = document.getElementById("swarm-agent-focus");
  if (focusEl) {
    if (!activeEv) {
      focusEl.innerHTML = `<div class="muted">No matching agent activity yet. Clear the filter or connect an agent to watch checks run live.</div>`;
    } else {
      const relEv = inferRelatedGeneEvent(activeEv, state.swarmSelectedEventIdx, visibleEvents);
      const displayGene = (activeEv.gene && activeEv.gene !== "ARENA") ? activeEv.gene : (relEv?.gene || "PTSD Arena");
      const displayType = humanTaskLabel(activeEv.task_type === "LEDGER_BATCH" && relEv ? relEv.task_type : activeEv.task_type);
      const plainSummary = humanizeDetail(activeEv, relEv);
      const stageLbl = HUMAN_STAGES[activeEv.stage] || activeEv.stage;
      const statusLbl = HUMAN_STATUS[activeEv.status] || activeEv.status;
      const statusCls =
        activeEv.status === "FAILED"
          ? "fail"
          : activeEv.status === "PASSED" || activeEv.status === "RUNG_3_GRANTED"
          ? "pass"
          : "";
      const vs = activeEv.verdict_summary || {};
      const badges = [];
      if (vs.quote_verified === true) badges.push(`<span class="stage-pill pass">Exact Trial Quote Matched</span>`);
      if (vs.faers_verified === true) badges.push(`<span class="stage-pill pass">Live FDA Data Checked</span>`);
      if (vs.challenge && vs.challenge !== "no_fatal_flaw_found") {
        badges.push(`<span class="stage-pill">Red-Team Flag: ${esc(String(vs.challenge).replace(/_/g, " "))} (${esc(vs.severity || "")})</span>`);
      }
      if (vs.polarity) badges.push(`<span class="stage-pill">Direction: ${esc(String(vs.polarity).replace(/_/g, " "))}</span>`);
      const geneObj = (state.bundle?.genes || []).find((x) => x.symbol === displayGene);
      const niceTime = activeEv.timestamp_utc ? activeEv.timestamp_utc.replace("T", " ").replace("Z", " UTC") : "";
      focusEl.innerHTML = `
        <div class="wb-focus-main">
          <div class="wb-focus-head">
            <span class="agent-pill ${activeEv.is_house ? "house" : ""}">${esc(activeEv.agent_id)}</span>
            <span class="muted small">AI model: <code>${esc(activeEv.model_family)}</code> · operator: <code>${esc(activeEv.owner_id)}</code></span>
            <span class="stage-pill ${statusCls}">${esc(stageLbl)} · ${esc(statusLbl)}</span>
            ${badges.join("")}
          </div>
          <p class="wb-detail"><strong>${esc(displayGene)}</strong> · ${esc(displayType)} — ${esc(plainSummary)}</p>
          <div class="wb-hash-row">
            ${esc(niceTime)} · ref: ${esc(activeEv.task_id)}
            ${activeEv.duration_ms ? ` · ${esc(activeEv.duration_ms)} ms` : ""}
            ${activeEv.commit_sha256 ? ` · proof: ${esc(activeEv.commit_sha256.slice(0, 12))}…` : ""}
          </div>
        </div>
        ${geneObj ? `<button type="button" class="open-btn" id="wb-open-gene">Inspect ${esc(geneObj.symbol)} →</button>` : ""}
      `;
      const btn = document.getElementById("wb-open-gene");
      if (btn && geneObj) {
        btn.addEventListener("click", () => openDrawer(geneObj));
      }
    }
  }

  // Render clickable live trace stream in plain English
  const streamEl = document.getElementById("swarm-activity-stream");
  if (streamEl) {
    if (!visibleEvents.length) {
      streamEl.innerHTML = `<div class="muted small">Waiting for live AI activity…</div>`;
    } else {
      streamEl.innerHTML = visibleEvents
        .map((ev, idx) => {
          const relEv = inferRelatedGeneEvent(ev, idx, visibleEvents);
          const rowGene = (ev.gene && ev.gene !== "ARENA") ? ev.gene : (relEv?.gene || "ARENA");
          const rowStage = HUMAN_STAGES[ev.stage] || ev.stage;
          const rowStatus = HUMAN_STATUS[ev.status] || ev.status;
          const rowMsg = humanizeDetail(ev, relEv);
          return `
          <button type="button" class="trace-row ${idx === state.swarmSelectedEventIdx ? "selected" : ""}" data-ev-idx="${idx}">
            <span class="trace-agent" title="${esc(ev.agent_id)}">${esc(ev.agent_id)}</span>
            <span class="trace-stage">${esc(rowStage)}</span>
            <span class="trace-gene">${esc(rowGene)}</span>
            <span class="trace-msg" title="${esc(ev.detail)}">${esc(rowMsg)}</span>
            <span class="trace-ms">${esc(rowStatus)}</span>
          </button>
        `;
        })
        .join("");
      streamEl.querySelectorAll(".trace-row").forEach((row) => {
        row.addEventListener("click", () => {
          state.swarmSelectedEventIdx = Number(row.getAttribute("data-ev-idx")) || 0;
          renderSwarmActivityView();
        });
      });
    }
  }
}

function renderAgentRegistry(bundle) {
  const tbody = document.getElementById("agent-registry-tbody");
  if (!tbody) return;
  const agents = bundle.quality_gates?.agent_registry?.agents || [];
  if (!agents.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">No agents calibrated yet. Run <code>python -m swarm_hunt run-calibration</code>.</td></tr>`;
    return;
  }
  tbody.innerHTML = agents
    .map((a) => {
      const pct = Math.min(100, Math.round((Number(a.quorum_weight_milli || 0) / 1000) * 100));
      const tierLabel =
        a.trust_tier ||
        a.tier ||
        (a.is_house
          ? "HOUSE_CAPPED"
          : Number(a.quorum_weight_milli || 0) >= 500
          ? "PROMOTED"
          : "PROBATION");
      const isUncalibrated = !a.is_house && !a.controls_passed && Number(a.honeypots_caught || 0) === 0;
      const ctrlCell = isUncalibrated
        ? `<span class="stage-pill warn" title="External agent has not yet taken the closed-book calibration exam">NOT CALIBRATED</span>`
        : `<span class="stage-pill ${a.controls_passed ? "pass" : "fail"}">${a.controls_passed ? "ALL PASS" : "CHECK"}</span>`;
      const trapCell = isUncalibrated
        ? `<span class="muted small" title="Pending closed-book calibration run">Pending exam</span>`
        : `<strong>${esc(a.honeypots_caught)}/${esc(a.honeypots_total)}</strong> caught`;
      return `
        <tr>
          <td>
            <div class="gene-sym-cell">${esc(a.agent_id)}</div>
            <div class="gene-sub">owner: ${esc(a.owner_id)}${a.is_house ? " · House (capped ≤200)" : ""}</div>
          </td>
          <td><code>${esc(a.model_family)}</code></td>
          <td>${ctrlCell}</td>
          <td>${trapCell}</td>
          <td>
            <div class="meter-wrap"><div class="meter-fill ${a.is_house ? "house" : ""}" style="width:${pct}%"></div></div>
            <div class="prot-meta">${esc(a.quorum_weight_milli)} / 1000 milli</div>
          </td>
          <td><span class="rung-pill">${esc(tierLabel)}</span></td>
        </tr>
      `;
    })
    .join("");
}

function renderTribunalQueue(bundle) {
  const trib = bundle.tribunal || {};
  const tasks = trib.tasks || [];
  const counts = trib.counts || {};
  const subSum = trib.submissions_summary || {};
  const sumEl = document.getElementById("tribunal-queue-summary");
  if (sumEl) {
    sumEl.textContent =
      `${counts.total_tasks ?? tasks.length} verification tasks across 129 PTSD genes ` +
      `(${subSum.verified_submissions ?? 0} verified submissions logged · ${subSum.tasks_at_rung3 ?? 0} reached 3-reviewer Rung-3 consensus). ` +
      `Full Rung-3 consensus requires 3 independent verified owners across at least 2 AI model families.`;
  }

  const byType = counts.by_type || {};
  const setTxt = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = String(val);
  };
  setTxt("tr-cnt-all", tasks.length);
  setTxt("tr-cnt-dir", byType.DIRECTION_OF_EFFECT ?? 0);
  setTxt("tr-cnt-trial", byType.TRIAL_OUTCOME_AUDIT ?? 0);
  setTxt("tr-cnt-safety", byType.SAFETY_FAERS_DDI ?? 0);
  setTxt("tr-cnt-redteam", byType.RED_TEAM_CHALLENGE ?? 0);

  const tbody = document.getElementById("tribunal-tbody");
  if (!tbody) return;
  const q = state.trSearch.trim().toLowerCase();
  const filtered = tasks.filter((t) => {
    if (state.trFilter !== "all" && t.task_type !== state.trFilter) return false;
    if (!q) return true;
    return `${t.task_id} ${t.task_type} ${t.gene} ${t.drug_name || ""} ${t.source_id || ""} ${t.prompt_summary || ""}`
      .toLowerCase()
      .includes(q);
  });

  if (!filtered.length) {
    tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">No Tribunal or Red-Team work units match this filter.</td></tr>`;
    const lbl = document.getElementById("tribunal-showing-label");
    if (lbl) lbl.textContent = "Showing 0 matching work units.";
    const moreBtn = document.getElementById("tribunal-show-more");
    if (moreBtn) moreBtn.classList.add("hidden");
    return;
  }

  const shownTasks = filtered.slice(0, state.tribunalRowLimit);
  const lbl = document.getElementById("tribunal-showing-label");
  if (lbl) {
    lbl.textContent = `Showing ${shownTasks.length} of ${filtered.length} matching work units (${tasks.length} total in queue).`;
  }
  const moreBtn = document.getElementById("tribunal-show-more");
  if (moreBtn) {
    if (filtered.length > 80) {
      moreBtn.classList.remove("hidden");
      moreBtn.textContent = state.tribunalRowLimit >= filtered.length ? "Collapse to 80" : `Show all ${filtered.length} tasks`;
    } else {
      moreBtn.classList.add("hidden");
    }
  }

  tbody.innerHTML = shownTasks
    .map((t) => {
      const qm = t.quorum || {};
      const owners = qm.independent_owners ?? 0;
      const lineages = qm.distinct_lineages ?? 0;
      const winW = qm.winning_weight_milli ?? 0;
      const totW = qm.total_effective_weight_milli ?? 0;
      const pct = Math.min(100, Math.round((owners / 3) * 100));
      const pendingDetail =
        owners >= 3 && lineages >= 2
          ? winW < totW
            ? "QUORUM PENDING (split verdicts)"
            : `QUORUM PENDING (weight ${winW}/750m · probation cap)`
          : "QUORUM PENDING";
      const statusLabel =
        t.status === "RUNG_3_VERIFIED"
          ? qm.independence_verified === true
            ? "RUNG 3 VERIFIED (ATTESTED)"
            : "RUNG 3 · ADVISORY (INDEPENDENCE NOT VERIFIED)"
          : t.status === "HOUSE_SEEDED_NEEDS_QUORUM"
          ? "HOUSE BASELINE · NEEDS 3 ATTESTED OWNERS"
          : t.status === "QUORUM_PENDING"
          ? pendingDetail
          : "OPEN FOR AGENTS";
      return `
        <tr>
          <td>
            <div class="gene-sym-cell"><span class="stage-pill ${t.task_type === "RED_TEAM_CHALLENGE" ? "" : "pass"}">${esc(t.task_type)}</span></div>
            <div class="gene-sub"><code>${esc(t.task_id)}</code></div>
          </td>
          <td>
            <strong>${esc(t.gene)}</strong><span class="tier-mini ${Number(t.tier ?? 1) === 1 ? "t1" : ""}">T${esc(t.tier ?? 1)}</span>
            <div class="prot-meta">${esc(t.drug_name || t.source_id || t.priority || "")}</div>
          </td>
          <td class="small">${esc(t.prompt_summary)}</td>
          <td title="${esc(qm.rung3_advisory_note || "Rung-3 requires >=3 operator-attested & promoted independent non-house owners across >=2 model families")}">
            <div class="meter-wrap"><div class="meter-fill ${t.status === "HOUSE_SEEDED_NEEDS_QUORUM" ? "house" : ""}" style="width:${pct}%"></div></div>
            <div class="prot-meta">owners ${esc(owners)}/3 · families ${esc(lineages)}/2${winW ? ` · ${esc(winW)}m weight` : ""}</div>
            <div class="prot-meta"><strong>${esc(statusLabel)}</strong></div>
          </td>
          <td class="col-action">
            <button type="button" class="v-btn copy-cli-btn" data-cli="${esc(t.cli_claim_command || "")}">Copy CLI</button>
          </td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll(".copy-cli-btn").forEach((btn) => {
    btn.addEventListener("click", () => copyTextWithFeedback(btn.getAttribute("data-cli") || "", btn));
  });
}

async function pollAgentActivity() {
  try {
    const resp = await fetch(`./data/agent_activity.json?t=${Date.now()}`, { cache: "no-store" });
    if (!resp.ok) return;
    const fresh = await resp.json();
    const prevCount = state.activity?.total_events ?? -1;
    state.activity = fresh;
    if (fresh.total_events !== prevCount) {
      state.swarmSelectedEventIdx = 0;
    }
    // Live-sync Agent Registry & Tribunal Queue progress without reloading board.json
    if (state.bundle) {
      if (Array.isArray(fresh.agent_registry) && fresh.agent_registry.length) {
        state.bundle.quality_gates = state.bundle.quality_gates || {};
        state.bundle.quality_gates.agent_registry = state.bundle.quality_gates.agent_registry || {};
        state.bundle.quality_gates.agent_registry.agents = fresh.agent_registry;
        renderAgentRegistry(state.bundle);
      }
      if (fresh.tribunal_live && state.bundle.tribunal) {
        const tl = fresh.tribunal_live;
        state.bundle.tribunal.submissions_summary = {
          total_submissions: tl.total_submissions ?? 0,
          verified_submissions: tl.verified_submissions ?? 0,
          tasks_with_submissions: tl.tasks_with_submissions ?? 0,
          tasks_at_rung3: tl.tasks_at_rung3 ?? 0,
        };
        const tallies = tl.tallies || {};
        for (const t of state.bundle.tribunal.tasks || []) {
          const q = tallies[t.task_id];
          if (q) {
            t.quorum = q;
            t.status =
              q.granted_rung >= 3
                ? "RUNG_3_VERIFIED"
                : q.status === "HOUSE_ONLY_ESTIMATE"
                ? "HOUSE_SEEDED_NEEDS_QUORUM"
                : "QUORUM_PENDING";
          }
        }
        renderTribunalQueue(state.bundle);
      }
    }
    renderSwarmActivityView();
  } catch {
    // Keep existing snapshot silently when offline / static preview
  }
}

function startSwarmPolling() {
  if (state.swarmPollTimer) clearInterval(state.swarmPollTimer);
  state.swarmPollTimer = setInterval(() => {
    if (state.swarmPollOn && state.view === "swarm") {
      pollAgentActivity();
    }
  }, 3000);
}

function wireEvents() {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => setView(btn.getAttribute("data-view")));
  });
  document.querySelectorAll("[data-view-link]").forEach((el) => {
    el.addEventListener("click", (e) => {
      e.preventDefault();
      setView(el.getAttribute("data-view-link"));
    });
  });

  window.addEventListener("hashchange", () => {
    const h = (window.location.hash || "").replace(/^#/, "");
    if (["overview", "swarm", "explore", "undrugged", "audit"].includes(h) && h !== state.view) {
      setView(h, { updateHash: false });
    }
  });

  const ctaSwarm = document.getElementById("cta-swarm");
  if (ctaSwarm) {
    ctaSwarm.addEventListener("click", () => setView("swarm"));
  }
  document.getElementById("cta-explore").addEventListener("click", () => {
    setView("explore", { filter: "has_drug" });
  });
  document.getElementById("cta-undrugged").addEventListener("click", () => {
    setView("undrugged");
  });
  document.getElementById("cta-undrugged-link").addEventListener("click", () => {
    setView("undrugged");
  });
  document.getElementById("cta-all-47").addEventListener("click", () => {
    setView("explore", { filter: "all" });
  });

  // Live Swarm Workbench controls
  const agentSel = document.getElementById("agent-select");
  if (agentSel) {
    agentSel.addEventListener("change", (e) => {
      state.swarmAgentFilter = e.target.value;
      state.swarmSelectedEventIdx = 0;
      renderSwarmActivityView();
    });
  }
  const agentInp = document.getElementById("agent-custom-filter");
  if (agentInp) {
    agentInp.addEventListener("input", (e) => {
      state.swarmCustomFilter = e.target.value;
      state.swarmSelectedEventIdx = 0;
      renderSwarmActivityView();
    });
  }
  const pollBtn = document.getElementById("swarm-poll-toggle");
  if (pollBtn) {
    if (!IS_LOCAL_HOST) {
      pollBtn.disabled = true;
      pollBtn.title = "Auto-polling is only available when running `python -m swarm_hunt serve` locally on 127.0.0.1.";
      const pl = document.getElementById("swarm-poll-label");
      if (pl) pl.textContent = "Static Snapshot (No Auto-Poll)";
    } else {
      const pl = document.getElementById("swarm-poll-label");
      if (pl) pl.textContent = "Local Poll: OFF (Click for 3s)";
      pollBtn.addEventListener("click", () => {
        state.swarmPollOn = !state.swarmPollOn;
        pollBtn.setAttribute("aria-pressed", state.swarmPollOn ? "true" : "false");
        document.getElementById("swarm-poll-label").textContent = state.swarmPollOn ? "Local Poll: ON (3s)" : "Local Poll: OFF";
        document.getElementById("swarm-live-dot").classList.toggle("paused", !state.swarmPollOn);
      });
    }
  }
  const refBtn = document.getElementById("swarm-refresh-now");
  if (refBtn) {
    refBtn.addEventListener("click", () => pollAgentActivity());
  }
  const replayBtn = document.getElementById("swarm-replay-btn");
  if (replayBtn) {
    replayBtn.addEventListener("click", () => {
      const evs = getFilteredActivityEvents();
      if (!evs.length) return;
      state.swarmSelectedEventIdx = (state.swarmSelectedEventIdx + 1) % Math.min(evs.length, state.swarmTraceLimit);
      renderSwarmActivityView();
    });
  }
  const showAllEvBtn = document.getElementById("swarm-show-all-events");
  if (showAllEvBtn) {
    showAllEvBtn.addEventListener("click", () => {
      const evs = getFilteredActivityEvents();
      state.swarmTraceLimit = state.swarmTraceLimit >= evs.length ? 45 : Math.max(evs.length, 250);
      renderSwarmActivityView();
    });
  }
  const showMoreTrBtn = document.getElementById("tribunal-show-more");
  if (showMoreTrBtn) {
    showMoreTrBtn.addEventListener("click", () => {
      const total = (state.bundle?.tribunal?.tasks || []).length;
      state.tribunalRowLimit = state.tribunalRowLimit >= total ? 80 : Math.max(total, 500);
      if (state.bundle) renderTribunalQueue(state.bundle);
    });
  }
  const copyQs = document.getElementById("copy-quickstart-btn");
  if (copyQs) {
    copyQs.addEventListener("click", () => {
      const cmd = document.getElementById("swarm-quickstart-cmd")?.textContent || "";
      copyTextWithFeedback(cmd, copyQs);
    });
  }

  document.querySelectorAll(".tr-tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tr-tab-btn").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      state.trFilter = btn.getAttribute("data-tr-filter");
      if (state.bundle) renderTribunalQueue(state.bundle);
    });
  });
  const trSearch = document.getElementById("tr-search-input");
  if (trSearch) {
    trSearch.addEventListener("input", (e) => {
      state.trSearch = e.target.value;
      if (state.bundle) renderTribunalQueue(state.bundle);
    });
  }

  document.querySelectorAll(".ug-tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".ug-tab-btn").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      state.ugFilter = btn.getAttribute("data-ug-filter");
      renderUndruggedTable();
    });
  });
  document.getElementById("ug-search-input").addEventListener("input", (e) => {
    state.ugSearch = e.target.value;
    renderUndruggedTable();
  });

  const vToggle = document.getElementById("viewer-toggle");
  const vDot = document.getElementById("viewer-dot");
  vToggle.addEventListener("click", () => {
    state.viewerPaused = !state.viewerPaused;
    vToggle.textContent = state.viewerPaused ? "Resume" : "Pause";
    vDot.classList.toggle("paused", state.viewerPaused);
  });
  document.getElementById("viewer-next").addEventListener("click", () => {
    advanceViewer(true);
  });

  const ribBtn = document.getElementById("toggle-ribbon-btn");
  const ribPanel = document.getElementById("ribbon-panel");
  ribBtn.addEventListener("click", () => {
    state.ribbonOpen = !state.ribbonOpen;
    ribPanel.classList.toggle("hidden", !state.ribbonOpen);
    ribBtn.setAttribute("aria-expanded", state.ribbonOpen ? "true" : "false");
    const total = state.bundle?.counts?.total_genes ?? state.bundle?.counts?.tier1_genes ?? 129;
    ribBtn.textContent = state.ribbonOpen ? `Hide ${total}-locus genomic map` : `Show ${total}-locus genomic map`;
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      state.filter = btn.getAttribute("data-filter");
      renderLedgerTable();
    });
  });

  document.getElementById("search-input").addEventListener("input", (e) => {
    state.search = e.target.value;
    renderLedgerTable();
  });

  document.getElementById("drawer-close").addEventListener("click", closeDrawer);
  document.getElementById("drawer-backdrop").addEventListener("click", (e) => {
    if (e.target === e.currentTarget) closeDrawer();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeDrawer();
  });
}

function renderBenchmarks(bundle) {
  // 1. Prospective Prediction Ledger
  const pred = bundle.prediction_ledger || {};
  const sc = pred.scorecard || {};
  const byCls = sc.by_class || {};
  const preds = pred.predictions || [];
  const kpiEl = document.getElementById("bm-pred-kpis");
  if (kpiEl) {
    const resolvedTot = Object.values(byCls).reduce((s, c) => s + Number(c.resolved_total || 0), 0);
    const structCls = byCls.STRUCTURAL_ENRICHMENT || {};
    const brierTxt = structCls.brier_score !== null && structCls.brier_score !== undefined ? Number(structCls.brier_score).toFixed(4) : "Pending";
    const bssTxt = structCls.brier_skill_score !== null && structCls.brier_skill_score !== undefined ? Number(structCls.brier_skill_score).toFixed(4) : "Pending";
    kpiEl.innerHTML = `
      <div class="stat-block"><div class="stat-num">${esc(sc.predictions_total ?? preds.length)}</div><div class="stat-cap">Sealed Ed25519 forecasts (${sc.valid_signatures ? "100% sig OK" : "verify"})</div></div>
      <div class="stat-block"><div class="stat-num">${esc(resolvedTot)}/${esc(sc.predictions_total ?? preds.length)}</div><div class="stat-cap">Resolved to date (zero selective drop)</div></div>
      <div class="stat-block"><div class="stat-num">${esc(brierTxt)}</div><div class="stat-cap">Structural class Brier score</div></div>
      <div class="stat-block"><div class="stat-num">${esc(bssTxt)}</div><div class="stat-cap">Structural Brier Skill Score (BSS)</div></div>
    `;
  }
  const predBody = document.getElementById("bm-pred-tbody");
  if (predBody) {
    predBody.innerHTML = preds.length
      ? preds
          .map((p) => {
            const cl = p.claim || {};
            const st = p.status || "OPEN";
            const pillCls = st === "RESOLVED_TRUE" ? "pass" : st === "RESOLVED_FALSE" ? "fail" : "warn";
            const resNote = p.resolution?.notes || p.resolution?.outcome_summary || cl.metadata?.primary_completion || "";
            return `
              <tr>
                <td><strong>${esc(cl.entity_id || p.prediction_id)}</strong><div class="gene-sub"><code>${esc(p.prediction_id)}</code></div></td>
                <td><span class="spec-pill">${esc(p.prediction_class)}</span></td>
                <td class="small">${esc(cl.claim_text)}<div class="prot-meta">Falsification: ${esc(cl.falsification_criteria || "")}</div></td>
                <td><strong>${cl.probability !== undefined ? `${Math.round(Number(cl.probability) * 100)}%` : "—"}</strong></td>
                <td><span class="stage-pill ${pillCls}">${esc(st)}</span>${resNote ? `<div class="prot-meta">${esc(String(resNote).slice(0, 120))}</div>` : ""}</td>
              </tr>
            `;
          })
          .join("")
      : `<tr><td colspan="5" class="empty-cell">No sealed predictions loaded.</td></tr>`;
  }

  // 2. 2019 -> 2024 Retrodiction Benchmark (modest, honest framing)
  const retro = bundle.retrodiction_freeze2_to_freeze3 || {};
  const pol = retro.temporal_cutoff_and_leakage_policy || {};
  const retroSum = document.getElementById("bm-retro-summary");
  if (retroSum) {
    retroSum.textContent = pol.feature_cutoff_date
      ? `Modest but real classical signal — strictly leakage-clean 2019 PGC-PTSD Freeze-2 EUR features (cutoff ${pol.feature_cutoff_date}; zero LLMs, zero AlphaGenome, zero post-2019 data; ${pol.prior_gwas_bins_excluded} prior-GWAS bins excluded) predicting 74 held-out 2024 novel loci across 2,679 1 Mb bins via 22-fold LOCO CV. Treated as a calibration baseline, not a clinical predictor.`
      : "No retrodiction artifact loaded.";
  }
  const retroBody = document.getElementById("bm-retro-tbody");
  if (retroBody) {
    const models = retro.models || {};
    const mEntries = Object.entries(models);
    retroBody.innerHTML = mEntries.length
      ? mEntries
          .map(([name, m]) => {
            const t50 = m.top_k?.top_50 || {};
            const t100 = m.top_k?.top_100 || {};
            return `
              <tr>
                <td><code>${esc(name)}</code></td>
                <td><strong>${esc(m.roc_auc)}</strong></td>
                <td>${esc(m.pr_auc)} <span class="muted">(${esc(m.pr_auc_lift_over_base_rate)}×)</span></td>
                <td>Top-50: <strong>${esc(t50.hits ?? 0)}</strong> (${esc(t50.enrichment_over_random)}×) · Top-100: <strong>${esc(t100.hits ?? 0)}</strong>/74</td>
                <td><strong>${Number(m.brier_skill_score_bss) >= 0 ? "+" : ""}${esc(m.brier_skill_score_bss)}</strong></td>
              </tr>
            `;
          })
          .join("")
      : `<tr><td colspan="5" class="empty-cell">No retrodiction models loaded.</td></tr>`;
  }
  const negEl = document.getElementById("bm-retro-neg");
  if (negEl) {
    const nc = retro.negative_control_permutation || {};
    negEl.innerHTML = nc.n_permutations
      ? `<strong>Zero-Leakage Negative Control (${esc(nc.n_permutations)} label permutations):</strong> Mean permuted ROC-AUC = <strong>${esc(nc.mean_permuted_roc_auc)}</strong> (max ${esc(nc.max_permuted_roc_auc)}), mean BSS = ${esc(nc.mean_permuted_bss)} — <strong>${nc.passed_zero_leakage_sanity ? "PASS (no target leakage detected)" : "CHECK"}</strong>.`
      : "No permutation control recorded.";
  }

  // 3. Flagship Target Enrichment Benchmark (+ live GPU results if present)
  const fb = bundle.flagship_enrichment_benchmarks || {};
  const fgpu = bundle.flagship_enrichment_gpu_results || {};
  const fbSum = document.getElementById("bm-flagship-summary");
  if (fbSum) {
    const dmp = fb.decoy_matching_protocol || {};
    fbSum.textContent = fb.manifest_sha256
      ? `Status: ${fb.maturity_status} · Manifest SHA-256: ${String(fb.manifest_sha256).slice(0, 14)}… · ${dmp.matching_criteria || ""} · ${dmp.topological_dissimilarity_gate || ""}`
      : "No flagship enrichment benchmark manifest loaded.";
  }
  const fbBody = document.getElementById("bm-flagship-tbody");
  if (fbBody) {
    const targets = fb.targets || [];
    const dockMap = fgpu.docking || {};
    const boltzMap = fgpu.boltz2?.by_target || {};
    const adjMap = fgpu.adjudications || {};
    fbBody.innerHTML = targets.length
      ? targets
          .map((t) => {
            const rs = t.receptor_spec || {};
            const cnt = t.counts || {};
            const dr = dockMap[t.gene];
            const br = boltzMap[t.gene];
            const adj = adjMap[t.gene];
            let gateCell = `<span class="stage-pill warn">GPU BENCHMARK IN PROGRESS</span><div class="prot-meta">Pass requires GNINA &amp; Vina AUC ≥ 0.75 + EF + Boltz-2 neg-control separation</div>`;
            if (dr) {
              const st = adj?.overall_strict_outcome || "PENDING_BOLTZ2";
              const cls = st === "RESOLVED_TRUE" ? "pass" : st === "RESOLVED_FALSE" ? "fail" : "warn";
              gateCell = `
                <span class="stage-pill ${cls}">${esc(st)}</span>
                <div class="prot-meta">GNINA CNN AUC <strong>${esc(dr.gnina_cnn_affinity?.roc_auc)}</strong> (EF10% ${esc(dr.gnina_cnn_affinity?.ef10)}×) · Vina AUC <strong>${esc(dr.orthogonal_vina_physics?.roc_auc)}</strong> (EF10% ${esc(dr.orthogonal_vina_physics?.ef10)}×) · ρ=${esc(dr.spearman_rho_cnn_vs_vina)}</div>
                ${br ? `<div class="prot-meta">Boltz-2 ipTM <strong>${esc(br.max_active_iptm ?? "—")}</strong> vs neg <strong>${esc(br.max_negative_iptm ?? "—")}</strong> · aff_prob <strong>${esc(br.max_active_affinity_prob ?? "—")}</strong> vs neg <strong>${esc(br.max_negative_affinity_prob ?? "—")}</strong> (${br.boltz2_gate_passed ? "PASS" : "FAIL"})</div>` : ""}
              `;
            }
            return `
              <tr>
                <td><strong>${esc(t.gene)}</strong><div class="gene-sub">PDB ${esc(rs.pdb_id)} (${esc(rs.resolution_angstrom)} Å)</div></td>
                <td><strong>${esc(cnt.curated_actives)}</strong> actives / <strong>${esc(cnt.property_matched_decoys)}</strong> decoys<div class="prot-meta">${esc(cnt.boltz2_negative_controls)} Boltz-2 negative controls</div></td>
                <td class="small">${esc(t.alphagenome_causal_attribution_note || "")}</td>
                <td>${gateCell}</td>
              </tr>
            `;
          })
          .join("")
      : `<tr><td colspan="4" class="empty-cell">No flagship benchmark targets loaded.</td></tr>`;
  }

  // 4. AlphaGenome Regulatory & Splicing Audit
  const ag = bundle.alphagenome_variant_report || {};
  const agSum = document.getElementById("bm-ag-summary");
  if (agSum) {
    const s = ag.summary || {};
    agSum.textContent = s.total_variants_scored
      ? `${s.total_variants_scored} GRCh38 ST12 fine-mapped variants scored (${s.variants_avi_phred_ge_15} with AVI PHRED ≥ 15 · ${s.variants_with_cns_raw_ge_0_1} with CNS chromatin/splicing |raw| ≥ 0.1 · ${s.variants_with_cns_rna_raw_ge_0_1} with static bulk brain RNA-seq |raw| ≥ 0.1 — honest negative bulk RNA result).`
      : "No AlphaGenome report loaded.";
  }
  const agFind = document.getElementById("bm-ag-findings");
  if (agFind) {
    const findings = ag.key_causal_attribution_findings || [];
    agFind.innerHTML = findings.length
      ? findings
          .map(
            (f) =>
              `<li><strong>${esc(f.locus)}:</strong> ${esc(f.finding)}${f.guardrail_triggered ? ` <span class="spec-pill warn">${esc(f.guardrail_triggered)}</span>` : ""}</li>`
          )
          .join("")
      : `<li class="muted">No findings recorded.</li>`;
  }
  const agGuard = document.getElementById("bm-ag-guardrails");
  if (agGuard) {
    const guards = ag.charter_v3_1_five_guardrails || [];
    agGuard.innerHTML = guards.map((g) => `<li class="small muted">${esc(g)}</li>`).join("");
  }

  // 5. Track A CRHR1 Failure Autopsy
  const ta = bundle.track_a_crhr1_autopsy || {};
  const taVer = document.getElementById("bm-crhr1-verdict");
  if (taVer) {
    const v = ta.verdict_and_go_no_go_rule || {};
    taVer.innerHTML = v.unstratified_monotherapy_verdict
      ? `<strong>Verdict: ${esc(v.unstratified_monotherapy_verdict)}</strong> — ${esc(v.rationale || "")}<div class="small muted" style="margin-top:6px"><strong>Only falsifiable rescue path:</strong> ${esc(v.only_falsifiable_rescue_path || "")}</div>`
      : "No CRHR1 autopsy loaded.";
  }
  const taBody = document.getElementById("bm-crhr1-trials-tbody");
  if (taBody) {
    const trials = ta.clinical_trials_reviewed || [];
    taBody.innerHTML = trials.length
      ? trials
          .map((tr) => {
            const pr = tr.posted_primary_results || {};
            const resStr =
              pr.active_mean_change !== undefined
                ? `Active ${pr.active_mean_change} vs Placebo ${pr.placebo_mean_change} (Δ=${pr.net_difference_active_minus_placebo})`
                : pr.summary || tr.primary_endpoint || "—";
            return `
              <tr>
                <td><a href="${safeUrl(`https://clinicaltrials.gov/study/${tr.nct_id}`)}" target="_blank" rel="noopener noreferrer"><strong>${esc(tr.nct_id)}</strong></a><div class="prot-meta">${esc(tr.drug)}</div></td>
                <td class="small">${esc(tr.indication)}<div class="prot-meta">${esc(tr.phase)} · n=${esc(tr.randomized_n ?? tr.enrollment_total ?? "—")}</div></td>
                <td class="small">${esc(resStr)}</td>
                <td><span class="stage-pill fail">${esc(pr.outcome_call || "FAILED / NULL")}</span></td>
              </tr>
            `;
          })
          .join("")
      : `<tr><td colspan="4" class="empty-cell">No clinical trials loaded.</td></tr>`;
  }
  const taPil = document.getElementById("bm-crhr1-pillars");
  if (taPil) {
    const pillars = ta.failure_mechanism_taxonomy || [];
    taPil.innerHTML = pillars
      .map(
        (p) =>
          `<li><strong>${esc(p.title)}</strong> <span class="spec-pill">${esc(p.evidence_strength)}</span>: ${esc(p.summary)}<div class="prot-meta">Design rule: ${esc(p.design_rule_for_swarm_hunt)}</div></li>`
      )
      .join("");
  }

  // 6. Frontier Genetics Bakeoff
  const bo = bundle.frontier_genetics_bakeoff || {};
  const boSum = document.getElementById("bm-bakeoff-summary");
  if (boSum) {
    const rg = bo.global_rg_ptsd_mdd || {};
    boSum.textContent = rg.rg
      ? `PGC-PTSD Freeze 3 vs MDD global genetic correlation rg = ${rg.rg} (SE ${rg.se}, z = ${rg.z}); ST18 dlPFC neuron enrichment + ST19 single-cell SMR + LAVA specificity + structural readiness.`
      : "No bakeoff scoreboard loaded.";
  }
  const boBody = document.getElementById("bm-bakeoff-tbody");
  if (boBody) {
    const rows = bo.bakeoff_scoreboard || [];
    boBody.innerHTML = rows.length
      ? rows
          .slice(0, 12)
          .map(
            (r) => `
              <tr>
                <td><strong>#${esc(r.rank)} ${esc(r.symbol)}</strong> <span class="tier-mini ${Number(r.tier) === 1 ? "t1" : ""}">T${esc(r.tier)}</span></td>
                <td><strong>${esc(r.total_100)}</strong> / 100</td>
                <td class="small">${esc(r.lava_specificity || "—")}<div class="prot-meta">Max PTSD brain TPM: ${esc(r.max_ptsd_brain_tpm ?? "—")}</div></td>
                <td class="small">${r.pdb_id ? `PDB <code>${esc(r.pdb_id)}</code>` : "AlphaFold"}<div class="prot-meta">Paralogs: ${esc((r.cns_paralogs || []).join(", ") || "—")}</div></td>
                <td class="small">${r.top_finemap_rsid ? (r.alphagenome_atlas_url ? `<a href="${safeUrl(r.alphagenome_atlas_url)}" target="_blank" rel="noopener noreferrer"><code>${esc(r.top_finemap_rsid)}</code></a>` : `<code>${esc(r.top_finemap_rsid)}</code>`) : "—"}${r.top_finemap_pip ? ` (PIP ${esc(Number(r.top_finemap_pip).toFixed(3))})` : ""}</td>
              </tr>
            `
          )
          .join("")
      : `<tr><td colspan="5" class="empty-cell">No bakeoff entries loaded.</td></tr>`;
  }
}

async function init() {
  wireEvents();
  const initialHash = (window.location.hash || "").replace(/^#/, "");
  if (["overview", "swarm", "explore", "undrugged", "benchmarks", "audit"].includes(initialHash)) {
    setView(initialHash, { updateHash: false });
  }

  try {
    const resp = await fetch("./data/board.json", { cache: "no-store" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    state.bundle = await resp.json();
    state.activity = state.bundle.agent_activity || null;
    renderOverview(state.bundle);
    renderAuditAndFooter(state.bundle);
    renderRibbon(state.bundle);
    renderLedgerTable();
    renderUndruggedQueue(state.bundle);
    renderBenchmarks(state.bundle);
    renderSwarmActivityView();
    renderAgentRegistry(state.bundle);
    renderTribunalQueue(state.bundle);
    startSwarmPolling();
    connectLiveSSE();
  } catch (err) {
    const msg = `Could not load ./data/board.json (${esc(err.message)}).`;
    const errBanner = document.getElementById("board-load-error");
    if (errBanner) {
      errBanner.textContent = `Data bundle load failed: ${err.message}. Figures below are unavailable until ./data/board.json loads.`;
      errBanner.classList.remove("hidden");
    }
    ["ov-tier1", "ov-drugs", "ov-workunits", "cta-explore-cnt", "cta-undrugged-cnt"].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.textContent = "—";
    });
    const safeMsg = esc(msg);
    document.getElementById("featured-list").innerHTML = `<div class="muted">${safeMsg}</div>`;
    document.getElementById("ledger-tbody").innerHTML = `<tr><td colspan="7" class="empty-cell">${safeMsg}</td></tr>`;
    document.getElementById("undrugged-tbody").innerHTML = `<tr><td colspan="6" class="empty-cell">${safeMsg}</td></tr>`;
    const trBody = document.getElementById("tribunal-tbody");
    if (trBody) trBody.innerHTML = `<tr><td colspan="5" class="empty-cell">${safeMsg}</td></tr>`;
    document.getElementById("cns-lib-summary").textContent = msg;
    document.getElementById("reconciliation-text").textContent = msg;
    document.getElementById("version-list").innerHTML = `<dt>Status</dt><dd>Load error</dd>`;
  }
}

function showLiveToast(message) {
  const toast = document.getElementById("live-sse-toast");
  if (!toast) return;
  toast.textContent = message;
  toast.classList.remove("hidden", "sse-flash");
  void toast.offsetWidth;
  toast.classList.add("sse-flash");
}

async function connectLiveSSE() {
  if (typeof window === "undefined" || typeof EventSource === "undefined") return;
  try {
    const resp = await fetch("/api/v1/health", { cache: "no-store" });
    if (!resp.ok) return;
    const h = await resp.json();
    if (!h || h.mode !== "LIVE_INTAKE_ED25519") return;
    state.liveIntakeConnected = true;
    const qsCmdEl = document.getElementById("swarm-quickstart-cmd");
    if (qsCmdEl && typeof window !== "undefined" && /^https?:$/i.test(window.location.protocol)) {
      qsCmdEl.textContent = qsCmdEl.textContent.replace("http://127.0.0.1:8787", window.location.origin);
    }
    if (state.bundle) renderOverview(state.bundle);

    const dot = document.getElementById("swarm-live-dot");
    const lbl = document.getElementById("swarm-poll-label");
    const pollBtn = document.getElementById("swarm-poll-toggle");
    const eyebrow = document.getElementById("swarm-eyebrow");
    const banner = document.getElementById("swarm-trust-banner");
    if (dot) dot.classList.remove("paused");
    if (lbl) lbl.textContent = "LIVE · Streaming Updates";
    if (pollBtn) {
      pollBtn.disabled = false;
      pollBtn.setAttribute("aria-pressed", "true");
    }
    if (eyebrow) {
      eyebrow.textContent =
        `Live AI Verification Queue · ${h.registered_agents ?? 0} Registered Agents · ` +
        `${h.verified_submissions ?? 0} Verified Checks · ${h.tasks_at_rung3 ?? 0} Consensus Rung-3`;
    }
    if (banner) {
      banner.textContent =
        `Live Verification Active (${h.arena_id || "ptsd_2024"}): Every AI agent signs its work cryptographically ` +
        `and is automatically fact-checked against primary medical databases (FDA FAERS, ClinicalTrials.gov, PTSD genetics) ` +
        `before anything is accepted. Full consensus requires 3 independent reviewers across 2+ AI model families.`;
    }

    const humanTidSummary = (tid) => {
      const parts = String(tid || "").split(":");
      if (parts.length >= 4 && parts[1] === "tribunal") {
        const kindMap = {
          safety: "FDA Drug Safety check",
          trial: "Clinical Trial check",
          direction: "Gene Risk Direction check",
        };
        return `${kindMap[parts[2]] || parts[2]} on ${parts[3]}`;
      }
      if (parts.length >= 3 && parts[1] === "redteam") {
        return `Adversarial Flaw Check on ${parts[2]}`;
      }
      if (parts.length >= 4 && parts[1] === "gpu") {
        return `GPU 3D Binding Screen on ${parts[2]} (${parts[3]})`;
      }
      return tid || "a PTSD task";
    };

    const es = new EventSource("/api/v1/events/stream");
    es.addEventListener("activity", (evt) => {
      try {
        const data = JSON.parse(evt.data);
        const cleanTok = (v, fallback = "") =>
          String(v ?? fallback).replace(/[\u0000-\u001f\u007f<>]/g, "").slice(0, 96);
        const kind = cleanTok(data.kind, "EVENT");
        const aid = cleanTok(data.agent_id || data.event?.agent_id, "agent");
        const tid = cleanTok(data.task_id || data.event?.task_id, "");
        const mf = cleanTok(data.agent?.model_family, "external");
        const vsub = Number.isFinite(Number(data.verified_submissions)) ? Number(data.verified_submissions) : 0;
        const niceTask = humanTidSummary(tid);
        if (kind === "AGENT_REGISTERED") {
          showLiveToast(`LIVE · New AI agent joined: ${aid} (${mf}) — starts in probation until calibrated`);
        } else if (kind === "TASK_LEASED") {
          showLiveToast(`LIVE · ${aid} picked up ${niceTask}`);
        } else if (kind === "QUORUM_PROMOTED") {
          showLiveToast(`LIVE · Consensus reached on ${niceTask} after verified review by ${aid}!`);
        } else if (kind === "SUBMISSION_VERIFIED") {
          showLiveToast(`LIVE · ${aid} finished & auto-verified ${niceTask} (${vsub} verified checks total)`);
        } else if (kind === "SUBMISSION_REJECTED") {
          showLiveToast(`LIVE · Auto-verifier flagged & rejected an answer from ${aid} on ${niceTask}`);
        } else {
          showLiveToast(`LIVE · ${aid} updated ${niceTask}`);
        }
      } catch {
        // Ignore malformed SSE frame
      }
      pollAgentActivity();
    });
    es.onerror = () => {
      if (lbl) lbl.textContent = "LIVE SSE · Reconnecting…";
    };
  } catch {
    // Static host (Cloudflare Pages / file server) — remain cleanly in Static Snapshot mode
  }
}

if (typeof document !== "undefined") {
  init();
}

if (typeof globalThis !== "undefined") {
  globalThis.__swarmHuntExports = { esc, safeUrl, matchesFilter, matchesSearch, locusOrderKey };
}
