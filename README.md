# ML-Augmented Warm-Starting for MILP Solvers

**An Application to Large Language Model Inference Scheduling**

> Master's Thesis — Public Research Code

---

## Abstract

This project investigates whether lightweight machine-learning policies can provide useful
**assignment-level warm-starts** for a mixed-integer linear programming (MILP) solver on
synthetic LLM-serving scheduling instances. The ML policy proposes initial GPU assignment
solutions; **Gurobi** remains responsible for feasibility, sequencing, branch-and-bound
search, and final objective improvement.

The scheduling objective is **SLA-aware**: it combines total completion time with weighted
SLA tardiness rather than optimising only makespan.

---

## Table of Contents

- [Key Findings](#key-findings)
- [Pipeline Overview](#pipeline-overview)
- [Repository Structure](#repository-structure)
- [Setup](#setup)
- [Running the Code — Step by Step](#running-the-code--step-by-step)
  - [Quick Start (No Gurobi Required)](#quick-start-no-gurobi-required)
  - [Full Pipeline (Gurobi Required)](#full-pipeline-gurobi-required)
- [Module Reference](#module-reference)
  - [Core Modules (`src/`)](#core-modules-src)
  - [Scripts (`scripts/`)](#scripts-scripts)
- [Configuration](#configuration)
- [Environments](#environments)
- [Data Availability](#data-availability)
- [Final Thesis Outputs](#final-thesis-outputs)
- [Reproduction Notes](#reproduction-notes)
- [Citation](#citation)
- [License](#license)

---

## Key Findings

| Finding | Detail |
|---------|--------|
| Warm-starts reduce search effort | Branch-and-bound node counts decrease in the majority of evaluated instances |
| ML top-1 is brittle | Naive single-assignment ML proposals are fragile and often sub-optimal |
| ML top-3 reranking works best | The strongest learned proposal mechanism samples multiple candidates and reranks |
| Greedy heuristics are competitive | Earliest-completion heuristics remain fast and strong baselines |
| Future value | Richer LLM-serving settings with dynamic memory, batching, and multi-GPU coordination |

---

## Pipeline Overview

The project follows a **seven-stage pipeline**. Each stage feeds into the next:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                        FULL PIPELINE ORDER                             │
│                                                                        │
│  ① Generate synthetic instances ─────── src/simulator.py               │
│         │                                                              │
│  ② Solve with MILP for labels ───────── src/solve_milp.py              │
│         │                                                              │
│  ③ Filter labels by solver gap ──────── scripts/filter_training_data.py│
│         │                                                              │
│  ④ Build PyTorch tensors ────────────── src/build_graphs_1.py          │
│         │                                                              │
│  ⑤ Train the policy model ──────────── scripts/train_3.py             │
│         │                                                              │
│  ⑥ Evaluate on held-out test set ───── scripts/evaluation_master.py   │
│         │                                                              │
│  ⑦ Generate figures & diagnostics ──── scripts/generate_final_plots.py│
│                                         scripts/environment_diagnostics│
└─────────────────────────────────────────────────────────────────────────┘
```

> **Note:** Stages ①–③ and ⑤–⑥ are computationally expensive and require Gurobi.
> The repository ships with pre-computed outputs for stages that allow partial
> reproduction without re-running the full pipeline.

---

## Repository Structure

```text
.
├── config.py                          # Central configuration (paths, hyperparameters)
├── requirements.txt                   # Python dependencies
├── AUDIT.md                           # Release audit log
├── .gitignore                         # Excluded artifacts
│
├── src/                               # Core implementation modules
│   ├── __init__.py
│   ├── simulator.py                   #  ① Synthetic LLM-serving instance generator
│   ├── solve_milp.py                  #  ② MILP formulation + label generation
│   ├── build_graphs_1.py              #  ④ JSON → PyTorch tensor conversion
│   ├── model_2.py                     #  Policy network architecture (set-transformer)
│   └── policies.py                    #  Warm-start policies (greedy, ML, hybrid)
│
├── scripts/                           # Runnable pipeline scripts
│   ├── __init__.py
│   ├── filter_training_data.py        #  ③ Gap-based label filtering
│   ├── train_3.py                     #  ⑤ Policy training loop
│   ├── generate_test_data.py          #  Generate held-out test instances
│   ├── evaluation_master.py           #  ⑥ Full warm-start evaluation
│   ├── generate_final_plots.py        #  ⑦ Thesis figure generation
│   └── environment_diagnostics.py     #  ⑦ Environment-level diagnostic tables
│
├── data/
│   └── solver_labelled_train/         # 604 retained solver-labelled training JSONs
│
├── results/                           # Final thesis result CSVs
│   ├── thesis_evaluation_results.csv
│   ├── thesis_evaluation_results_enriched.csv
│   ├── environment_diagnostics_wide.csv
│   ├── environment_method_diagnostics.csv
│   ├── diagnostic_topk_policy_results.csv
│   └── fig_2_node_reduction_outcome_summary.csv
│
└── figures/                           # Final thesis figures (PNG)
    ├── Incumbent_Trajectory.png
    ├── Warm_Start_Comparison.png
    ├── Gap_Best_Reference.png
    ├── Environment_Breakdown.png
    ├── Policy_Regret.png
    └── Policy_Rollout_Latency.png
```

---

## Setup

### Prerequisites

| Requirement | Notes |
|-------------|-------|
| **Python 3.14+** | Tested on Python 3.14 |
| **Gurobi** | Required for MILP label generation (stage ②) and evaluation (stage ⑥). [Academic licences are free.](https://www.gurobi.com/academia/academic-program-and-licenses/) |
| **PyTorch** | CPU is sufficient; MPS (Apple Silicon) and CUDA are auto-detected |

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/<jacques-git-data>/ml-warmstart-milp-llm-scheduling.git
cd ml-warmstart-milp-llm-scheduling

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install Python dependencies
pip install -r requirements.txt
```

### Verify Installation

```bash
# Syntax-check all modules
python3 -m py_compile config.py
python3 -m py_compile src/simulator.py src/solve_milp.py src/build_graphs_1.py src/model_2.py src/policies.py
python3 -m py_compile scripts/filter_training_data.py scripts/train_3.py scripts/generate_test_data.py
python3 -m py_compile scripts/evaluation_master.py scripts/generate_final_plots.py scripts/environment_diagnostics.py

# Quick import check
python3 -c "import config; from src.build_graphs_1 import BuildConfig; print('OK — device:', config.DEVICE)"
```

---

## Running the Code — Step by Step

### Quick Start (No Gurobi Required)

These steps use the **pre-computed data** included in the repository and do **not** require Gurobi.

#### Build PyTorch Tensors from Included Labelled Data

```bash
python3 -m src.build_graphs_1
```

- **Reads:** `data/solver_labelled_train/` (604 solver-labelled JSON instances)
- **Writes:** `pytorch_events/*.pt` (one `.pt` file per instance)
- **Runtime:** ~1–2 minutes

#### Regenerate Final Thesis Figures

```bash
python3 -m scripts.generate_final_plots
```

- **Reads:** `results/thesis_evaluation_results.csv`
- **Writes:** `figures/*.png` (6 thesis figures)
- **Runtime:** ~10 seconds

---

### Full Pipeline (Gurobi Required)

To reproduce the entire pipeline **from scratch**, follow these steps **in order**.
Each step depends on the outputs of the previous one.

#### Step ① — Generate Synthetic Training Instances

```bash
python3 -m src.simulator
```

| | |
|---|---|
| **Reads** | Nothing (generates from config) |
| **Writes** | `synthetic_data/*.json` |
| **Details** | Generates 800 synthetic LLM-serving scheduling instances (100 per environment × 8 environments) with randomly sampled sizes of 20 or 50 requests |
| **Runtime** | ~30 seconds |

#### Step ② — MILP Label Generation

```bash
python3 -m src.solve_milp
```

| | |
|---|---|
| **Reads** | `synthetic_data/*.json` |
| **Writes** | `training_data/*.json`, `milp_solve_stats/*.json` |
| **Details** | Solves each instance with Gurobi (7-minute time limit, 5% MIP gap target) to extract optimal GPU assignment labels. Supports resuming — already-labelled files are skipped |
| **Runtime** | **~6–10 hours** (up to 7 min per instance × 800 instances) |
| **Requires** | Gurobi licence |

> ⚠️ **This is the most expensive step.** The repository includes 604 pre-labelled
> instances in `data/solver_labelled_train/` so you can skip this step for downstream tasks.

#### Step ③ — Filter Training Labels by Solver Gap

```bash
python3 -m scripts.filter_training_data
```

| | |
|---|---|
| **Reads** | `training_data/*.json` |
| **Writes** | `training_data_filtered_balanced/*.json` |
| **Details** | Retains only instances where the MILP solver achieved ≤ 10% MIP gap, ensuring high-quality training labels. Reports per-environment balance statistics |
| **Runtime** | ~10 seconds |

#### Step ④ — Build PyTorch Training Tensors

```bash
python3 -m src.build_graphs_1
```

| | |
|---|---|
| **Reads** | `data/solver_labelled_train/*.json` (or `training_data_filtered_balanced/` if running from scratch — update `BuildConfig.input_dir` in the source or `config.py`) |
| **Writes** | `pytorch_events/*.pt` |
| **Details** | Converts each labelled JSON instance into a PyTorch tensor dictionary containing: request features (10-dim), future-lookahead window (K=16), sorted GPU state (10-dim × 8 slots), masks, and MILP-derived target labels |
| **Runtime** | ~1–2 minutes |

#### Step ⑤ — Train the Policy Model

```bash
python3 -m scripts.train_3
```

| | |
|---|---|
| **Reads** | `pytorch_events/*.pt` |
| **Writes** | `llm_scheduler_policy_best.pt` (best checkpoint), `llm_scheduler_norm.pt` (normalisation statistics) |
| **Details** | Trains an autoregressive set-transformer policy with AdamW (lr=1e-3, 50 epochs, batch size 256). Uses 80/20 instance-level train/val split. Saves the checkpoint with the best validation top-1 accuracy |
| **Runtime** | ~15–45 minutes (depends on hardware and dataset size) |

#### Step ⑤b — Generate Held-Out Test Instances

```bash
python3 -m scripts.generate_test_data
```

| | |
|---|---|
| **Reads** | Nothing (generates from config with separate seed) |
| **Writes** | `test_data_final/*.json` |
| **Details** | Generates 200 unseen test instances (25 per environment × 8 environments) using a different random seed (`2027`) to ensure no overlap with training data |
| **Runtime** | ~10 seconds |

#### Step ⑥ — Evaluate Warm-Start Strategies

```bash
python3 -m scripts.evaluation_master
```

| | |
|---|---|
| **Reads** | `test_data_final/*.json`, `llm_scheduler_policy_best.pt`, `llm_scheduler_norm.pt` |
| **Writes** | `results/thesis_evaluation_results.csv`, `results/thesis_evaluation_results_enriched.csv` |
| **Details** | For each test instance, runs 6 MILP arms: cold-start (no warm-start), earliest-available, earliest-completion, ML top-1, ML top-3 reranked, and hybrid EC+ML. Each arm solves a 10-second MILP with 1% gap target. Records objectives at 1s, 2s, 5s, and 10s, plus node counts and gap metrics |
| **Runtime** | **~3–6 hours** (6 arms × 200 instances × 10s each) |
| **Requires** | Gurobi licence + trained model checkpoint |

#### Step ⑦ — Generate Figures and Diagnostics

```bash
# Thesis figures
python3 -m scripts.generate_final_plots

# Environment-level diagnostics (optional, also requires test data + model)
python3 -m scripts.environment_diagnostics
```

| | |
|---|---|
| **Reads** | `results/thesis_evaluation_results.csv` (plots); also `test_data_final/*.json` + model checkpoint (diagnostics) |
| **Writes** | `figures/*.png`, `results/environment_diagnostics_wide.csv`, `results/environment_method_diagnostics.csv` |
| **Runtime** | ~10 seconds (plots); ~10–30 minutes (diagnostics, re-runs policy rollouts) |

---

## Module Reference

### Core Modules (`src/`)

| Module | Description |
|--------|-------------|
| `simulator.py` | Generates synthetic LLM-serving scheduling instances with three request classes (interactive, normal, batch), eight GPU environments, and two arrival patterns (smooth, bursty). Each instance is a JSON file containing requests with arrival times, token lengths, memory requirements, SLA deadlines, and priority weights |
| `solve_milp.py` | Builds and solves the heterogeneous SLA-aware MILP formulation using Gurobi. Decision variables: binary assignment `x[i,g]`, continuous start times `t[i]`, completion times `C[i]`, and tardiness `T[i]`. Extracts optimal assignments as training labels |
| `build_graphs_1.py` | Converts labelled JSON instances into PyTorch tensors. For each request decision step, constructs: a 10-dim request feature vector, a lookahead window of K=16 future requests, a GPU state matrix sorted by a canonical ranking (feasibility → predicted completion → availability), and the MILP-derived target label |
| `model_2.py` | Defines `LLMSchedulerPolicy`, an autoregressive set-transformer with: (1) request encoder, (2) future-lookahead cross-attention, (3) GPU set encoder (2-layer transformer), and (4) pointer-style scorer. The model outputs logits over GPU slots, masked by feasibility constraints |
| `policies.py` | Implements warm-start assignment policies: `earliest_available` (greedy), `earliest_completion` (greedy), `ml_top1` (argmax from model), `ml_topk_best` (sample top-3 candidates and rerank by simulated objective), and `hybrid_ec_ml` (pick the better of EC and ML top-3). Also provides `evaluate_assignment_objective` for fast objective simulation |

### Scripts (`scripts/`)

| Script | Description |
|--------|-------------|
| `filter_training_data.py` | Copies labelled instances with MIP gap ≤ 10% to a balanced output directory. Reports retention rates and gap statistics per environment |
| `train_3.py` | Training loop: loads pre-built tensors, computes normalisation statistics, trains with cross-entropy loss and gradient clipping, and saves the best checkpoint by validation top-1 accuracy |
| `generate_test_data.py` | Generates held-out test instances using a separate random seed to prevent data leakage |
| `evaluation_master.py` | Orchestrates full evaluation: computes policy rollouts, runs 6 parallel MILP arms per instance, records incumbent trajectories at multiple time points, and writes detailed CSV results |
| `generate_final_plots.py` | Creates 6 thesis figures: incumbent trajectory, warm-start comparison (node reduction outcomes), gap-to-reference bar chart, policy regret, rollout latency, and environment breakdown |
| `environment_diagnostics.py` | Computes per-environment diagnostic tables: memory pressure metrics, assignment speed metrics, win rates, and hybrid source breakdowns |

---

## Configuration

All shared parameters are in [`config.py`](config.py):

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `SEED` | 42 | Global random seed for training data |
| `MAX_GPUS` | 8 | Maximum GPUs (tensor padding dimension) |
| `LOOKAHEAD_K` | 16 | Future-request lookahead window |
| `INSTANCE_SIZES` | [20, 50] | Request counts per instance |
| `TRAIN_INSTANCES_PER_ENV` | 100 | Training instances per environment |
| `TEST_INSTANCES_PER_ENV` | 25 | Test instances per environment |
| `LAMBDA_SLA` | 10.0 | SLA tardiness penalty weight |
| `TRAIN_TIME_LIMIT` | 420s | MILP solver time limit (label generation) |
| `TRAIN_MIP_GAP` | 5% | MILP target gap (label generation) |
| `EVAL_TIME_LIMIT` | 10s | MILP solver time limit (evaluation) |
| `EVAL_MIP_GAP` | 1% | MILP target gap (evaluation) |
| `FILTER_MAX_GAP` | 10% | Maximum gap for label retention |
| `TOP_K` | 3 | Top-K candidates for ML reranking |
| `NUM_SAMPLES` | 6 | Stochastic samples in top-K reranking |
| `TEMPERATURE` | 0.8 | Sampling temperature for top-K |

---

## Environments

The study uses **8 heterogeneous GPU environments** spanning different hardware
configurations and arrival patterns:

| ID | GPUs | Memory (GB) | Speed Profile | Arrival | Description |
|----|------|-------------|---------------|---------|-------------|
| E1 | 8 | 8×80 | Homogeneous (1.0) | Smooth | Homogeneous baseline |
| E2 | 8 | 8×80 | Homogeneous (1.0) | Bursty | Homogeneous + bursty load |
| E3 | 8 | 4×40 + 4×80 | Heterogeneous (0.85–1.25) | Smooth | Mixed memory + speed |
| E4 | 8 | 4×40 + 4×80 | Heterogeneous (0.85–1.25) | Bursty | Mixed memory + speed + bursty |
| E5 | 4 | 4×80 | Speed-heterogeneous (0.9–1.2) | Smooth | Smaller cluster, speed variation |
| E6 | 4 | 4×80 | Speed-heterogeneous (0.9–1.2) | Bursty | Smaller cluster + bursty |
| E7 | 4 | 2×40 + 2×80 | Heterogeneous (0.85–1.25) | Smooth | Small mixed cluster |
| E8 | 4 | 2×40 + 2×80 | Heterogeneous (0.85–1.25) | Bursty | Small mixed cluster + bursty |

---

## Data Availability

### Included in Repository

| Artifact | Location | Description |
|----------|----------|-------------|
| Solver-labelled training instances | `data/solver_labelled_train/` | 604 JSON instances with MILP-derived labels |
| Evaluation results | `results/` | 6 CSV files with final thesis metrics |
| Thesis figures | `figures/` | 6 PNG figures used in the thesis |

### Excluded from Repository (via `.gitignore`)

| Artifact | Why Excluded |
|----------|-------------|
| Raw synthetic data (`synthetic_data/`) | Can be regenerated with stage ① |
| MILP labels (`training_data/`) | Expensive to generate; a subset is included |
| Filtered labels (`training_data_filtered_balanced/`) | Can be regenerated from labels |
| PyTorch tensors (`pytorch_events/`) | Can be regenerated from included data |
| Model checkpoint (`llm_scheduler_policy_best.pt`) | Large binary; must be retrained |
| Normalisation stats (`llm_scheduler_norm.pt`) | Generated during training |
| Held-out test data (`test_data_final/`) | Can be regenerated with `generate_test_data.py` |
| Solver statistics (`milp_solve_stats/`) | Generated alongside MILP labels |

---

## Final Thesis Outputs

### Figures

| Figure | File | Description |
|--------|------|-------------|
| Incumbent Trajectory | `figures/Incumbent_Trajectory.png` | Average MILP objective over solve time across all arms |
| Warm-Start Comparison | `figures/Warm_Start_Comparison.png` | Search-effort outcome categories (improved / neutral / worse) |
| Gap to Reference | `figures/Gap_Best_Reference.png` | Mean final objective gap to best observed reference |
| Environment Breakdown | `figures/Environment_Breakdown.png` | Per-environment gap comparison across methods |
| Policy Regret | `figures/Policy_Regret.png` | Policy objective regret vs earliest-completion baseline |
| Rollout Latency | `figures/Policy_Rollout_Latency.png` | Raw policy execution time comparison (log scale) |

### Result Tables

| File | Description |
|------|-------------|
| `thesis_evaluation_results.csv` | Raw per-instance evaluation results (200 instances × 6 arms) |
| `thesis_evaluation_results_enriched.csv` | Enriched with gap-to-reference and node-reduction metrics |
| `environment_diagnostics_wide.csv` | Per-environment aggregate diagnostics |
| `environment_method_diagnostics.csv` | Per-environment per-method assignment diagnostics |
| `diagnostic_topk_policy_results.csv` | Top-K policy variant comparison |
| `fig_2_node_reduction_outcome_summary.csv` | Node reduction outcome category table |

---

## Reproduction Notes

- **Full reproduction** requires Gurobi, trained model checkpoints, and the held-out
  test set — all of which are excluded from this repository.
- **Partial reproduction** is possible: use the included labelled data to rebuild
  tensors, retrain the model, regenerate test instances, and re-evaluate.
- The expensive MILP label-generation (stage ②) and evaluation (stage ⑥) steps are
  preserved in code for transparency, but they take substantial time.
- Running `evaluation_master.py` without the trained model will skip all ML-based arms
  and fall back to greedy-only evaluation.
- All scripts support **keyboard interruption** (Ctrl+C) and will preserve any progress
  already written to disk.

---

## Citation

Citation details will be added after publication.

---

## License

License details will be added before archival release.
