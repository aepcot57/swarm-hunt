// Zero-dependency Node.js unit tests for site/app.js XSS escaping, URL safety, filtering & DOM ID integrity.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const appJs = fs.readFileSync(path.join(ROOT, "site", "app.js"), "utf8");
const indexHtml = fs.readFileSync(path.join(ROOT, "site", "index.html"), "utf8");

// Execute site/app.js in an isolated VM without document so pure helpers export cleanly
const sandbox = {
  globalThis: {},
  window: { location: { hostname: "example.pages.dev", hash: "" } },
  console,
  setInterval,
  clearInterval,
  setTimeout,
};
sandbox.globalThis = sandbox;
vm.runInNewContext(appJs, sandbox, { filename: "site/app.js" });

const exp = sandbox.__swarmHuntExports;
assert.ok(exp, "Expected site/app.js to expose __swarmHuntExports");

// 1. XSS escaping checks
assert.equal(
  exp.esc(`<img src=x onerror="alert('xss')">&`),
  "&lt;img src=x onerror=&quot;alert(&#39;xss&#39;)&quot;&gt;&amp;"
);
assert.equal(exp.esc(null), "");
assert.equal(exp.esc(undefined), "");
assert.equal(exp.esc(42), "42");

// 2. safeUrl protocol allowlist checks
assert.equal(exp.safeUrl("https://clinicaltrials.gov/study/NCT01018992"), "https://clinicaltrials.gov/study/NCT01018992");
assert.equal(exp.safeUrl("http://127.0.0.1:8765"), "http://127.0.0.1:8765");
assert.equal(exp.safeUrl("javascript:alert(1)"), "#");
assert.equal(exp.safeUrl("  JAVASCRIPT:alert(1)  "), "#");
assert.equal(exp.safeUrl("data:text/html,<script>alert(1)</script>"), "#");
assert.equal(exp.safeUrl("vbscript:msgbox(1)"), "#");

// 3. Filter, search & locus sorting checks
const sampleGene = {
  symbol: "CRHR1",
  approved_symbol: "CRHR1",
  approved_name: "Corticotropin releasing hormone receptor 1",
  ensembl_id: "ENSG00000120088",
  band: "17q21.31",
  locus: "58",
  tier: 2,
  summary: { unique_molecules: 2, late_stage_molecules: 0, molecules_with_ctgov_hits: 1 },
  drugs: [{ name: "VERUCERFONT", parent_name: "VERUCERFONT", chembl_id: "CHEMBL2107728", ptsd_registry_hits: [{ nct_id: "NCT01018992" }] }],
};
assert.equal(exp.matchesFilter(sampleGene, "has_drug"), true);
assert.equal(exp.matchesFilter(sampleGene, "ctgov"), true);
assert.equal(exp.matchesFilter(sampleGene, "tier2"), true);
assert.equal(exp.matchesFilter(sampleGene, "tier1"), false);
assert.equal(exp.matchesSearch(sampleGene, "NCT01018992"), true);
assert.equal(exp.matchesSearch(sampleGene, "verucerfont"), true);
assert.equal(exp.matchesSearch(sampleGene, "NONEXISTENT"), false);
assert.equal(exp.locusOrderKey(sampleGene), 58);

// 4. DOM ID consistency: every static getElementById("...") in app.js must exist in index.html or app.js dynamic templates
const htmlIds = new Set([...indexHtml.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]));
const dynamicJsIds = new Set([...appJs.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]));
const queriedIds = new Set([...appJs.matchAll(/document\.getElementById\("([^"]+)"\)/g)].map((m) => m[1]));
const missingIds = [...queriedIds].filter((id) => !htmlIds.has(id) && !dynamicJsIds.has(id));
assert.deepEqual(missingIds, [], `Missing DOM IDs referenced by app.js: ${missingIds.join(", ")}`);

// 5. Honest static framing & medical-safety invariants in index.html
assert.ok(indexHtml.includes("43 prioritized Tier-1 genes"), "index.html must state Nievergelt 2024's 43 prioritized Tier-1 genes");
assert.ok(indexHtml.includes("Veterans Crisis Line"), "index.html must include Veterans Crisis Line");
assert.ok(indexHtml.includes("988"), "index.html must include 988");
assert.ok(indexHtml.toLowerCase().includes("research synthesis, not medical advice"), "index.html must include required disclaimer");
assert.ok(!indexHtml.includes("Watch AI Agents Work (Live)"), "index.html must not market static site as live swarm");
assert.ok(!indexHtml.includes("Live Poll: ON"), "index.html must not enable Live Poll ON by default");

console.log(`Frontend JS & DOM verification passed (${queriedIds.size} DOM IDs verified, XSS & URL safety OK).`);
