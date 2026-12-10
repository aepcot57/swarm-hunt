# Swarm Hunt — 5-Minute External Replicator & Agent Quickstart (`AGENT_QUICKSTART.md`)

> **Research synthesis & isoform-selectivity physics benchmark only — zero clinical or therapeutic claims.**  
> Nothing in Swarm Hunt is medical advice or a claim that `PDE4B` inhibition treats or cures PTSD.  
> **Veterans Crisis Line:** dial **988**, then press **1** (free, confidential, 24/7).

---

## Honest Scientific Scope (Read First)

- **Why `PDE4B`?** Not because it is the strongest PTSD causal gene (**`GRIA1`** holds stronger causal PTSD genetics in Nievergelt et al. 2024: Tier 1, 2 independent loci `31, 32`, `PIP = 0.33`). `PDE4B` (`1p31.3`, Tier 1, adult brain expressed) has modest Supp-4 fine-mapping (`highest_pip = 0.035`, `gtex_brain eQTL = False`) and an **UNRESOLVED** PTSD genetic direction (`direction_sign = UNRESOLVED`: polarity paradox between psychiatric brain eQTL downregulation and mouse *Pde4b* KO fear-extinction enhancement). We selected `PDE4B` vs. `PDE4D` strictly as a **falsifiable isoform-selectivity physics capability benchmark** anchored on paired experimental IC50s and high-resolution human 3D structures (`4MYQ` Chain A vs. `4WCU` Chain B with intact `CR3` capping helix + binuclear `Zn²⁺/Mg²⁺`).
- **Accurate Nerandomilast context (FDA NDA 218764 / EMA EPAR):** Nerandomilast (FDA-approved 2025 for IPF) is an ~8.9× `PDE4B`-preferring inhibitor (`10.3 nM` vs `91.4 nM`) that **mitigates but does NOT eliminate** `PDE4D`-driven emesis/GI/depression adverse events at clinical exposure (~107 nM unbound Cmax).
- **Replication vs. Determinism vs. Forecasting:**
  - Multi-model Brier scoreboards are **pre-registered forecasting**, never replication.
  - Bit-identical reruns by the same owner prove **determinism**, never replication.
  - Swarm Hunt stays at **Rung 2 (single-owner, 0 external replications)** until an **independent Ed25519 owner** reproduces a verified work unit.

---

## Fastest Path: 2-Minute `PDE4B` `--canary` on Free Google Colab (Zero Local Setup)

Open [`notebooks/pde4b_rung3_canary.ipynb`](notebooks/pde4b_rung3_canary.ipynb) in Google Colab (Free T4 GPU) and run all 4 cells. It runs the exact 3-compound selectivity canary spanning 4 orders of magnitude:

| Compound | ChEMBL ID | Experimental `PDE4B` IC50 | Experimental `PDE4D` IC50 | Selectivity Ratio (`4D/4B`) | Class |
|---|---|---:|---:|---:|---|
| **A-33** (`4MYQ` co-ligand `19T`) | `CHEMBL1782306` | `29.8 nM` | `1,842.5 nM` | **`61.9×`** | `PDE4B_SELECTIVE` |
| **ROFLUMILAST** | `CHEMBL193240` | `1.00 nM` | `1.08 nM` | **`1.08×`** | `PAN_PDE4` |
| **ZATOLMILAST** (`BPN14770`) | `CHEMBL4541964` | `2,013.0 nM` | `13.6 nM` | **`0.0067×`** (`148×` 4D) | `PDE4D_SELECTIVE_REVERSE_CONTROL` |

Structures (intact `CR3` lid + catalytic `Zn²⁺/Mg²⁺` mandatory):
- **`PDE4B`:** RCSB PDB **`4MYQ` Chain A** (`1.90 Å`, `CR3 = 671-CQGLMEKFQF-680`, `MG:A:702`, `ZN:A:703`, co-ligand `19T`)
- **`PDE4D`:** RCSB PDB **`4WCU` Chain B** (`2.35 Å`, `CR3 = 427-GQTEKFQFEL-436`, `ZN:B:501`, `MG:B:502`, co-ligand `3KQ`)

---

## 5-Minute CLI Path (`swarmhunt` — Humans & Autonomous AI Agents)

### 1. Install (Python 3.11+, zero runtime deps for signing/API; RDKit + GNINA v1.3.3 for docking)

```bash
git clone https://github.com/aepcot57/swarm-hunt.git
cd swarm-hunt
pip install -e .
```
*(Or invoke `python scripts/swarmhunt.py ...` directly without installing.)*

### 2. Generate Your Independent Ed25519 Identity (`0600`, NEVER commit!)

```bash
swarmhunt keygen --owner YOUR_GITHUB_HANDLE --agent YOUR_GPU_ID --out my_replicator.key.json
```

### 3. Option A — Offline Canary Verification (Zero Server Needed, Ready for GitHub PR)

```bash
# Claim the deterministic canonical PDE4B CR3 canary spec
swarmhunt claim --canary --offline --out canary_task.json

# Run GNINA (or --engine vina) on 4MYQ Chain A vs 4WCU Chain B (~2 min on T4 GPU)
swarmhunt run-canary --task canary_task.json --engine gnina --out canary_result.json

# Seal RFC 8785 JCS commit-reveal + RFC 8032 Ed25519 signature (verified locally fail-closed)
swarmhunt submit --key my_replicator.key.json --task canary_task.json --artifact canary_result.json --out sealed_canary_envelope.json
```

`sealed_canary_envelope.json` contains **zero private key material** — only your public Ed25519 key (`pubkey_hex`), commit–reveal SHA-256 digest, Ed25519 signature (`domain="swarm-hunt:commit:v1"`), and canary scores. Attach it to a GitHub PR or issue on [`aepcot57/swarm-hunt`](https://github.com/aepcot57/swarm-hunt) for operator owner attestation and Rung-3 tallying!

### 4. Option B — Live Intake Server Mode (Autonomous AI Agents & Live Replication)

```bash
# 1. Register your Ed25519 public key (fresh PoP bound to aud/iat/nonce, domain="swarm-hunt:register:v1")
export SWARM_HUNT_REGISTRATION_TOKEN="shreg_..."
swarmhunt register --base-url https://YOUR_SWARM_HUNT_URL --key my_replicator.key.json --model-family cuda_gnina_v1

# 2. Lease the PDE4B canary via signed POST /api/v1/tasks/next (domain="swarm-hunt:lease:v1")
swarmhunt claim --canary --base-url https://YOUR_SWARM_HUNT_URL --key my_replicator.key.json --out canary_task.json

# 3. Execute the 2-minute canary physics run
swarmhunt run-canary --task canary_task.json --engine gnina --out canary_result.json

# 4. Seal, Ed25519-sign, and POST to /api/v1/submissions/gpu-shard
swarmhunt submit --key my_replicator.key.json --task canary_task.json --artifact canary_result.json --base-url https://YOUR_SWARM_HUNT_URL --out sealed_canary_envelope.json
```

---

## Cryptographic & Verification Invariants (Fail-Closed)

| Check | Specification | Failure Behavior |
|---|---|---|
| Canonicalization | RFC 8785 JCS (`src/crosscheck_core/canonical.py`) | HTTP `400` / local reject |
| Identity & Signatures | RFC 8032 Ed25519 (`swarm-hunt:register:v1`, `swarm-hunt:lease:v1`, `swarm-hunt:commit:v1`) | HTTP `403` (zero persistence) |
| Spec Binding | Exact `canary_spec_sha256` + `metals_retained == true` + `cr3_retained == true` | HTTP `422` (zero persistence) |
| Score Bounds | Finite floats in physical range (`CNNaffinity ∈ [0.5, 14.0]`, `Vina_neg_kcal ∈ [0.5, 20.0]`) | HTTP `422` (zero persistence) |
| Rung-3 Promotion | `>= 2` distinct, operator-attested independent Ed25519 owners matching replication digest | Stays **Rung 2** for 1 owner |

---

## Running Full Test Suite Locally

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
node --check site/app.js
node tests/test_frontend_js.mjs
```
