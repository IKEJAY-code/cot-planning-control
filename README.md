# Measurable Planning Signals Rarely Govern Action in Chain-of-Thought Language Agents

[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Data: CC-BY-4.0](https://img.shields.io/badge/Data-CC--BY--4.0-green.svg)](#companion-dataset-hugging-face)

Official reproducible code, frozen figure source data, latent-policy modeling
(`model-v2`), hidden-layer probing (`activation_v3`), chain-of-thought (CoT)
transcript mining, and publication figure pipelines for:

> **Measurable planning signals rarely govern action in chain-of-thought language agents**

---

## Key Highlights

- **4 language-model families × 2 reasoning regimes (CoT / No-CoT) × 50 sessions × 250 trials** = 100,000 Stage-1 and 100,000 Stage-2 choices (200,000 raw LLM calls) in a drifting two-step decision task.
- **64-bit JAX Nested-CV Mixture-of-Agents HMM (`model-v2`)** separating four Stage-1 strategies: model-based planning (MBr), recent-outcome learning (MFr), reached-state history (MBc), and action repetition (MFc) across dynamic latent modes ($K = 1\dots 6$).
- **175-layer teacher-forced activation probing (`activation_v3`)** with out-of-fold PCA-ridge regression, rich task-history controls, and circular-shift negative controls.
- **100% deterministic reproduction** of all derived tables and all 11 publication figures (**Figures 1–6** and **Extended Data Figures 1–5**) with zero hardcoded paths.

---

## Quick Start (Installation)

We recommend [`uv`](https://docs.astral.sh/uv/) (Python 3.11–3.12):

```bash
# Locked installation (exact tested versions via uv.lock):
uv sync --extra download --extra model-v2 --extra dev

# Or standard editable venv install:
uv venv
uv pip install -e ".[download,dev]"
```

For full upstream JAX MoA-HMM fitting or vLLM rollout/activation extraction:

```bash
# Add 64-bit JAX for MoA-HMM fitting (CPU; use jax[cuda12] on GPU)
uv pip install -e ".[model-v2]"

# Add PyTorch / Transformers / vLLM for raw LLM rollouts and hidden-state extraction
uv pip install -e ".[runtime,llm]"
```

Run the unit and source-data integrity test suite:

```bash
uv run pytest -q
```

---

## Reproducing All 11 Figures

### Option A: Instant Offline Reproduction (No External Download, ~4 MB Repo)

**Figures 1, 2, 3** and **Extended Data Figures 1–5** run directly from the
checksum-verified frozen source data committed in `paper/source_data/` and
`paper/cot_trace_examples/`:

```bash
python scripts/reproduce_all_figures.py --offline-only --out-dir outputs/figures
```

### Option B: Full Reproduction of All 11 Figures (Figures 1–6 + Extended Data 1–5)

**Figures 4, 5, and 6** additionally read per-trial MoA-HMM dynamics and
layer-by-layer OOF probe predictions from the companion Hugging Face dataset
(~228 MB for `--figures-only`, or ~1.0 GB including all 200,000 raw LLM
transcripts):

```bash
# 1. Download frozen archives from Hugging Face (~228 MB for Figures 4-6)
python scripts/download_hf_data.py --repo-id IKEJAY/cot-planning-control --figures-only

# 2. Render all 11 vector PDFs, Illustrator-editable SVGs, and 300-DPI PNGs
python scripts/reproduce_all_figures.py --out-dir outputs/figures
```

If `paper/cot_trace_examples/moa_hmm_trial_dynamics_100k.csv.gz` is not present,
`reproduce_all_figures.py` automatically regenerates it from
`data_local/nmi_model_and_probe_results.zip` via
`scripts/analysis/extract_hmm_dynamics.py`.

---

## Reproducing Every Derived Dataset from Raw Archives

All derived CSV tables used in the manuscript can be deterministically rebuilt
from the two frozen Hugging Face archives (see
[`docs/DATA_LINEAGE.md`](docs/DATA_LINEAGE.md) for the complete panel-by-panel
provenance map):

```bash
# Download the full dataset (includes the 770 MB raw 200,000-call JSONL trajectories)
python scripts/download_hf_data.py --repo-id IKEJAY/cot-planning-control

# 1. Rebuild all 5 CoT transcript-mining tables + verbatim conflict excerpts (~15 s on CPU)
python scripts/analysis/mine_cot_transcripts.py \
    --zip data_local/nmi_raw_trajectories.zip \
    --out-dir paper/cot_trace_examples

# 2. Rebuild the 100,000-trial OOF HMM dynamics table + 40-fold dwell stats (~12 s on CPU)
python scripts/analysis/extract_hmm_dynamics.py \
    --zip data_local/nmi_model_and_probe_results.zip \
    --out-dir paper/cot_trace_examples

# 3. Unpack archives and re-run all 5 independent numerical & bootstrap closure auditors (~30 s on CPU)
python scripts/prepare_artifact_root.py --artifact-root artifacts_local
export ARTIFACT_ROOT="$PWD/artifacts_local"

python scripts/validation/validate_model_v2_planning_conflict.py \
    --config configs/model_v2_planning_conflict.yaml \
    --analysis-root "$ARTIFACT_ROOT/model-v2-planning-conflict-analyses/20260908_36_planning-conflict_699ff51" \
    --output-root outputs/validation_conflict

python scripts/validation/validate_model_v2_planning_source.py \
    --analysis "$ARTIFACT_ROOT/model-v2-planning-source-analyses/20260907_33_planning-source_b3c27bc" \
    --primary "$ARTIFACT_ROOT/model-v2-runs/20260831_6_model-v2_01e2c45" \
    --fixed-analysis "$ARTIFACT_ROOT/model-v2-fixed-k5-analyses/20260903_24_k5-deep_eadbce8" \
    --validation-output outputs/validation_source \
    --source-data outputs/validation_source_freeze

python scripts/validation/validate_model_v2_k3_venditto.py \
    "$ARTIFACT_ROOT/model-v2-fixed-k3-venditto-analyses/20260909_35_venditto-k3_11337ed"

python scripts/validation/validate_model_v2_k3_venditto_restarts.py \
    "$ARTIFACT_ROOT/model-v2-fixed-k3-venditto-restart-diagnostics/20260909_35_venditto-restarts_54536e6"

python scripts/activation_v3/audit_v5_run.py \
    "$ARTIFACT_ROOT/model-v2-planning-representation-runs/20260907_32_planning-representation-v5_6083832" \
    --output-dir outputs/validation_v5_probes
```

---

## Full Upstream Pipeline (GPU / Server)

1. **LLM Serving & Behavioural Rollouts** (8 primary cells in `configs/`, portable vLLM launch scripts in `scripts/serving/`):
   All four open-weight models were served in native **`bfloat16`** (unquantized) via vLLM (`vllm 0.5.0.post1` for Qwen3-14B; `vllm 0.23.1rc1` + `torch 2.11.0+cu129` + `transformers 5.12.0` for Gemma4-12B, GLM-4.7-Flash, and Qwen3.5-35B-A3B):

   | Model | HF Checkpoint | Precision | Layers / Hidden | vLLM Reasoning Parser & Key Flags | Launch Script |
   |---|---|---|---:|---|---|
   | **Qwen3-14B** | `Qwen/Qwen3-14B` | `bfloat16` | 40 / 5,120 | Default `<think>` handling | `scripts/serving/start_vllm_qwen3_14b.sh` |
   | **Gemma4-12B** | `google/gemma-4-12b-it` | `bfloat16` | 48 / 3,840 | `--reasoning-parser gemma4 --trust-remote-code --max-model-len 32768` | `scripts/serving/start_vllm_gemma4_12b.sh` |
   | **GLM-4.7-Flash** | `zai-org/GLM-4.7-Flash` | `bfloat16` | 47 / 2,048 | `--reasoning-parser glm45 --tensor-parallel-size 2 --max-model-len 32768` | `scripts/serving/start_vllm_glm47_flash.sh` |
   | **Qwen3.5-35B-A3B** | `Qwen/Qwen3.5-35B-A3B` | `bfloat16` | 40 / 2,048 | `--reasoning-parser qwen3 --tensor-parallel-size 2` (No-CoT also sets `--default-chat-template-kwargs '{"enable_thinking": false}'`) | `scripts/serving/start_vllm_qwen35_35b_{cot,nocot}.sh` |

   ```bash
   reversal-llm two-step --config configs/two_step_devaluation_gemma4_12b_cot_50s.yaml
   ```
2. **64-bit JAX Nested-CV MoA-HMM Fitting** (`docs/MODEL_SPEC.md`, `configs/`):
   To reconstruct a verified local `ARTIFACT_ROOT` directly from the downloaded Hugging Face archives (including frozen `baseline-v1` SHA-256 verification):
   ```bash
   python scripts/prepare_artifact_root.py --with-behavior --artifact-root artifacts_local
   export ARTIFACT_ROOT="$PWD/artifacts_local"
   model-v2 validate-data configs/model_v2_run.example.yaml
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
     model-v2 run configs/model_v2_run.example.yaml
   ```
   Conflict adjudication, planning-source attribution, and fixed-$K$ ($K=3, 5$)
   robustness refits use the corresponding configs in `configs/` and
   validation scripts in `scripts/validation/`.
3. **175-Layer Activation Extraction & History-Controlled Linear Probing**:
   Raw residual-stream hidden states (>150 GB across 4 open-weight models × 2
   conditions × 50 sessions) are deterministically regenerated via teacher-forcing
   over `nmi_raw_trajectories.zip` using `reversal-llm extract-activations`
   (`src/reversal_llm/activations.py`) and probed with
   `model-v2-planning-representation` (`scripts/activation_v3/run_v5_gpu4567.sh`,
   `configs/model_v2_planning_representation_v5_frozen.yaml`).
4. **Frozen Figure Source-Data Builders**:
   Upstream aggregation and audit scripts live in `scripts/figures/builders/`.

---

## Companion Dataset (Hugging Face)

All large frozen artifacts are hosted under **CC-BY-4.0** at
**https://huggingface.co/datasets/IKEJAY/cot-planning-control**:

| File | Size | Contents |
|---|---|---|
| `archives/nmi_raw_trajectories.zip` | 807 MB | Complete lossless `.jsonl.gz` transcripts of all 200,000 LLM calls (`baseline-v1`), full prompts, `<think>` / `reasoning_content`, and raw outputs |
| `archives/nmi_model_and_probe_results.zip` | 225 MB | Complete nested-CV `model-v2` parameters (42,400 restarts, 40 outer refits), per-trial HMM posteriors, 680 OOF linear-probe prediction files across 175 layers, and conflict/source tables |
| `archives/nmi_fixed_k_robustness_results.zip` | 14.6 MB | Complete frozen fixed-$K=3$, fixed-$K=5$, and Venditto-$K=3$ robustness refit and analysis outputs underlying Extended Data Figure 2 |
| `derived/moa_hmm_trial_dynamics_100k.csv.gz` | 13.8 MB | Pre-extracted 100,000-trial OOF HMM dynamics table (reproducible via `scripts/analysis/extract_hmm_dynamics.py`) |
| `derived/figure2v2_bootstrap_draws.npz` | 18.9 MB | 10,000 matched cluster-bootstrap draws for Figure 2 provenance verification |

---

## Repository Layout

```text
.
├── assets/icons/               # 4 ISC-licensed Lucide SVG icons used in Figs. 3 & 6
├── artifacts/manifests/        # Frozen SHA-256 provenance manifests
├── configs/                    # All frozen experiment, MoA-HMM, probe & figure YAML configs
├── docs/
│   ├── MODEL_SPEC.md           # Exact MoA-HMM and linear-probe mathematical specification
│   ├── PROJECT.md              # Experimental design and scientific contract
│   └── DATA_LINEAGE.md         # Panel-by-panel data provenance table
├── paper/
│   ├── source_data/            # Frozen checksum-verified CSV/JSON tables for Figs. 1-5 & ED 1-4
│   └── cot_trace_examples/     # Compact derived CoT & fold-dwell tables + verbatim excerpts
├── scripts/
│   ├── download_hf_data.py     # Hugging Face dataset downloader + SHA-256 verifier
│   ├── prepare_artifact_root.py# Unpacks HF archives into a verified ARTIFACT_ROOT tree
│   ├── reproduce_all_figures.py# One-command reproduction of all 11 manuscript figures
│   ├── analysis/               # CoT transcript mining & HMM dynamics extraction scripts
│   ├── figures/                # Final portable figure renderers (Figs. 1-6, ED 1-5) + builders/
│   ├── activation_v2/          # Activation extraction & v2 audit scripts
│   ├── activation_v3/          # History-controlled v5 linear-probing scripts
│   ├── artifacts/              # baseline-v1 checksum & validation scripts
│   ├── model_v2/               # Parameter-recovery benchmark & launcher
│   ├── serving/                # Portable vLLM launch scripts (native BF16 + reasoning parsers)
│   └── validation/             # Independent conflict, source, and fixed-K3 validators
├── src/reversal_llm/           # Core Python package (env, runner, model_v2, activation_v2/v3, figure_data)
└── tests/                      # Unit and frozen source-data integrity tests
```

---

## License

- **Code**: [MIT License](LICENSE)
- **Icons** (`assets/icons/`): [ISC License](assets/icons/LICENSE) (Lucide)
- **Data** (`paper/source_data/`, `paper/cot_trace_examples/`, and companion Hugging Face dataset): **CC-BY-4.0**
