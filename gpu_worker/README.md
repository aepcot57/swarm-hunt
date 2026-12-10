# Swarm Hunt — Volunteer CUDA GPU Screening Worker (RunPod / Colab / Local Linux)

> **Research synthesis, not medical advice.** Docking and structure-prediction scores are computational triage signals used to narrow hypotheses—they never prove clinical efficacy and never promote a link on their own.

## Purpose

Across the **129-gene working set** from Nievergelt et al. (*Nature Genetics* 2024, Supplementary Data 4: 47 Tier-1 rows [43 prioritized Tier-1 genes in paper abstract] + 82 Tier-2 rows), **111 targets have zero drugs in Open Targets**. Targets with severe developmental constraint liabilities (**CC0 gnomAD v4 `LOEUF < 0.35` AND CC BY 4.0 IMPC mouse developmental lethality** — Broad DepMap was permanently removed on 2026-12-09 under Option 2 for clean CC BY-SA 4.0 compliance) are routed to `TIER_C_CONSTRAINT_LIABILITY`, leaving **24 Tier-A Ready-to-Dock targets** (`528` blinded 50-ligand shards + `29` Gate-4 paralog counter-screens):

1. **Tier A (`TIER_A_READY_TO_DOCK`, 24 targets, ~12–16 GB+ VRAM)**: Screen the curated, on-disk SHA-256-verified **`CNS_REPURPOSING_LIBRARY_V1`** (`1,054` FDA-approved & Phase-3 small molecules filtered against empirical B3DB `BBB-`, cytotoxic ATC `L01`, radiotracers, permanently charged cations, salts, and withdrawn drugs) using **GNINA v1.3.3 CUDA** (`--cnn_scoring rescore`, scoring finite **`CNNaffinity` pK** in `[0.5, 14.0]`) followed by Boltz-2 co-folding and OpenMM MD.
2. **Tier B (`TIER_B_BOLTZ_GAP`)**: Domain-boundary curation, adult-brain/polarity review, **fpocket / P2Rank**, and **Boltz-2** modeling before docking.
3. **Blinded Broker-Private Honeypots & Cross-GPU Consensus**:
   - Non-covalent pilot targets (`44` shards across `GRM8` & `SNRK`) inject 1 hidden broker-private control + 2 hidden broker-private physical decoys (`TARGET_SPECIFIC_PILOT_CONTROL`, 53 opaque ligands total per shard).
   - Covalent-control targets (`PEBP1`) and unliganded dark targets (`484` shards) use `DECOY_AND_CONSENSUS_ONLY` (2 hidden broker-private physical decoys + 2-owner cross-GPU consensus, 52 opaque ligands total per shard).
   - Control and decoy SMILES/identities live strictly in gitignored `broker_private/gpu_honeypot_pool.json` and `broker_private/gpu_shard_keys.json` (never committed, never served in `board.json` or over HTTP). Every leased shard ships ONLY shuffled opaque IDs (`SH01_L001..`).
   - **Trust-boundary note:** Gate-0 is a first-line sanity honeypot; Rung-3 promotion additionally requires **>= 2 independent attested GPU owners (`owner_id` distinct)** agreeing on `hit_digest` over the 50 library molecules.

## Quick Start — Standalone Live RunPod / Linux CUDA GPU Worker

Inspect the live GPU shard contract anytime (read-only, zero auth):
```bash
curl -s https://desktop-63cv2q0.tailec5389.ts.net:8443/api/v1/schema/GPU_SHARD | python3 -m json.tool
```

Place just three files (`runpod_gpu_worker.py`, `canonical.py`, `signing.py`) in one flat directory on any RunPod / Linux CUDA GPU pod (verified live on `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04` / NVIDIA RTX 2000 Ada 16 GB in 91.8s):
```bash
export SWARM_HUNT_REGISTRATION_TOKEN="shreg_..."

python3 runpod_gpu_worker.py \
  --base-url https://desktop-63cv2q0.tailec5389.ts.net:8443 \
  --owner <YOUR_ATTESTED_OWNER> \
  --agent <YOUR_GPU_AGENT_ID> \
  --model-family cuda_gnina_v1 \
  --gene GRM8 \
  --key /workspace/gpu_worker.key.json
```
*(Add `--resolve-ip <FUNNEL_IP>` if your cloud pod's DNS blocks `*.ts.net`; preserves full TLS SNI & cert verification. Add `--dry-run` to dock and seal locally without submitting. Deliver `SWARM_HUNT_REGISTRATION_TOKEN` strictly out-of-band — never commit or write tokens into shared Drive request files. Note: registration tokens are single-use — if an ephemeral pod is terminated before saving `--key`, request a fresh token for a new `agent_id`.)*

### Base-Image Floor & Digest Pinning (`rdkit --no-deps`)
Because `runpod_gpu_worker.py` installs `rdkit==2026.9.2` strictly with `--require-hashes --no-deps --only-binary=:all:`, **the container base image MUST pre-supply `numpy` and `Pillow` (`PIL`)** alongside:
- **Architecture / OS:** Linux `x86_64` (`manylinux` compatible) with NVIDIA CUDA 12.x-compatible host driver and >= 12 GB GPU VRAM.
- **Python floor:** CPython **3.10–3.13** (`x86_64`), matching the four hash-pinned `rdkit==2026.9.2` `cp310`/`cp311`/`cp312`/`cp313` wheels in `PINNED_RDKIT_REQ`.
- **Required preinstalled Python runtime packages:** `numpy` and `Pillow` (`PIL`). `setup_cuda_gnina()` fails fast (`import numpy, PIL`) before downloading the 700 MB GNINA binary if either is absent.
- **Digest-pinned reference image (verified):**
  `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04@sha256:cb154fcca15d1d6ce858cfa672b76505e30861ef981d28ec94bd44168767d853`
- **Pod hardening floor for ephemeral cloud runs:** On-demand GPU, **no network volume**, **no public ports**, **no SSH**, digest-pinned image, and a hard wall-clock abort (`--gnina-timeout`) well under the server lease TTL (`1800s`).

### Security & Execution Guarantees of `runpod_gpu_worker.py`
1. Calls `GET /api/v1/health` and `GET /api/v1/schema/GPU_SHARD`; fails fast locally if registering a new key with an empty token.
2. Atomically creates/loads an `0600` RFC 8032 Ed25519 keypair and registers via `POST /api/v1/agents/register` with fresh PoP + scoped single-use token + operator owner attestation.
3. Leases the next open blinded shard via Ed25519-signed `POST /api/v1/tasks/next` (`task_type=GPU_SHARD`), validates `shard_id`/`pdb_id`/`chain`/`resname` with strict regexes.
4. Installs exact **hash-pinned** PyPI wheels (`rdkit==2026.9.2` + CUDA 12 runtime libs with `--require-hashes --no-deps --only-binary=:all:`) and verifies the exact **SHA-256** of official GNINA v1.3.3 (`3340c1f49cd3...`) before `chmod 0755` or execution — all under a **strictly allowlisted subprocess environment** (never leaking `RUNPOD_API_KEY` or `SWARM_HUNT_REGISTRATION_TOKEN` to `pip` or `gnina`).
5. Docks with GNINA CUDA (`--cnn_scoring rescore`, `--seed 42`) under a hard wall-clock timeout enforced even on silent hangs, parses **finite pure `CNNaffinity` (pK)** scores (`>= 90%` shard coverage), seals an RFC 8785 + Ed25519 envelope, and submits to `POST /api/v1/submissions/gpu-shard`.

## Consensus & Physics Gates
- **Gate 0 (Blinded Broker-Private Honeypot + Sanity Bounds):** Finite `CNNaffinity` scores in `[0.5, 14.0]` pK covering `>= 90%` of `blinded_ligands`; hidden non-covalent control must outperform hidden physical decoys by `> 0.05`; promoting a hidden decoy or control fails with `HTTP 422` and zero persistence.
- **Gate 1–3 (Promoted Hit Physics Gates):** Any promoted library candidate must pass `boltz2_iptm >= 0.70`, `ligand_strain_kcal <= 5.0`, and `md_rmsd_angstrom <= 2.5` + independent 2-owner cross-GPU replication.
