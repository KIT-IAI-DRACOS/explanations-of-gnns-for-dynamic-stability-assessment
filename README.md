# Assessing Explanations of GNNs for Dynamic Stability Assessment of Power Grids

Official code for the paper:

> **Assessing Explanations of Graph Neural Networks for Dynamic Stability Assessment of Power Grids**  
> Martin Sadric, Sebastian Pütz, Christian Nauck, Veit Hagenmeyer, Frank Hellmann, Benjamin Schäfer  
> *ACM Sustainability Week 2026*, Banff, AB, Canada  
> DOI: [10.1145/3765611.3815508](https://doi.org/10.1145/3765611.3815508)

## Overview

This repository contains code to train GNN models for Fault-Ride-Through (FRT) stability prediction in inverter-dominated power grids and to apply post-hoc explanation methods (Integrated Gradients, Saliency, Shapley Value Sampling, and others) to those models. It also implements a counterfactual edge-removal framework for topology-based stability improvement.

**Key results:**
- DBGNN achieves skill score 0.903 on FRT-Stability (vs. ≤0.03 for non-graph methods)
- Node type is the dominant predictive feature; continuous power flow features play a secondary role
- GNN-guided edge removal improves predicted stability by ~45% at the most critical node while preserving global grid integrity

## Data and Pre-trained Models

Datasets and trained model weights are hosted on Zenodo:

| Resource | DOI |
|---|---|
| FRT-Stability + IEEE39-AC datasets | [10.5281/zenodo.20128840](https://doi.org/10.5281/zenodo.20128840) |
| Pre-trained model weights (all 4 GNNs, 5 seeds) | [10.5281/zenodo.20128791](https://doi.org/10.5281/zenodo.20128791) |

Download and place them as follows:

```
data/
  synthetic/input_data.h5                    # FRT-Stability dataset
  ieee39_ac_phys_dataset/input_data.h5       # IEEE39-AC dataset
  ieee/input_data.h5                         # IEEE-96 OOD evaluation grid

models/                                      # pre-trained weights (optional)
  DBGNN/best_model/
  GCN/best_model/
  ...
```

## Installation

**Python 3.12+ required.** We use [uv](https://github.com/astral-sh/uv) for dependency management, but `pip` works too.

### macOS / CPU

```bash
uv venv && source .venv/bin/activate
uv pip install -e .
# For non-graph SHAP explanations (Fig 4):
uv pip install -e ".[shap]"
```

### Linux with CUDA (HPC / GPU cluster)

Use the CUDA-specific configuration that pins PyG optional dependencies and CUDA wheels:

```bash
cp pyproject_linux_cuda.toml pyproject.toml
uv venv && source .venv/bin/activate
uv sync
```

### Weights & Biases (optional, for experiment tracking)

```bash
uv pip install -e ".[wandb]"
# then add --use-wandb to any train command
```

## Repository Structure

```
main.py                      # unified CLI — single entrypoint for all experiments
src/
  train/
    homo_gnn/                # GNN training (GCN, TAG, GATv2, DBGNN)
    non_graph/               # MLP, GBT, Linear Regression
    utils/
  explain/
    homo_gnn/                # Captum explainers + GNNExplainer
    non_graph/               # SHAP for non-graph models
  cf_analysis/               # counterfactual edge-removal and locality analysis
  data_analysis/             # feature correlations and k-hop node influence
  dracos_explain/            # core explainer library (wraps PyG + Captum)
  dracos_visualization/      # graph visualisation utilities
  plot_config.py             # shared matplotlib style
scripts/                     # reproduction scripts — one per paper section
```

## Reproducing Paper Results

All experiments are run through `main.py`. The scripts below correspond directly to tables and figures in the paper. Run them from the repository root with your virtual environment active.

### Quick start with pre-trained models

If you downloaded the pre-trained weights from Zenodo, skip training and go straight to the explanation and analysis scripts. Set `CHECKPOINT` to the `best_model` directory for DBGNN.

---

### Step 1 — Dataset analysis

*Reproduces: Figure 10 (FRT distribution by node type), feature correlation plots*

```bash
bash scripts/08_data_analysis.sh
```

---

### Step 2 — Train non-graph baselines

*Reproduces: Table 1 / Table 7 — MLP and GBT rows*

```bash
bash scripts/02_train_nongraph_models.sh
```

---

### Step 3 — Train GNN models

*Reproduces: Table 1 / Table 7 (GNN rows), Table 2 / Table 8 (by node type), Table 4 (MSE + outliers)*

```bash
bash scripts/01_train_gnn_models.sh
```

After training, set the checkpoint paths for subsequent steps:

```bash
export DBGNN_FRT=results/DBGNN/<timestamp>/best_model
export DBGNN_IEEE39=results/DBGNN/<timestamp>/best_model   # IEEE39-AC DBGNN checkpoint
```

---

### Step 4 — FRT-Stability explanations

*Reproduces: Figure 3 (IG + Shapley aggregated), Figure 8 (all 5 gradient methods), Figure 9 (GNNExplainer), Figure 11 (by node type), Figure 12 (spatial)*

```bash
CHECKPOINT=$DBGNN_FRT bash scripts/03_explain_gnn_frt.sh
```

---

### Step 5 — IEEE39-AC explanations (ground-truth validation)

*Reproduces: Figure 2 (local + aggregated IG with dummy sanity check, OOD evaluation)*

```bash
CHECKPOINT=$DBGNN_IEEE39 bash scripts/04_explain_gnn_ieee39.sh
```

---

### Step 6 — Non-graph model explanations

*Reproduces: Figure 4 (SHAP beeswarm for GBT)*

```bash
bash scripts/05_explain_nongraph.sh
```

Requires the `shap` optional dependency (`uv pip install -e ".[shap]"`).

---

### Step 7 — k-hop influence analysis

*Reproduces: Figure 5 (self-dominance vs neighbour-dominance by hop), Table 6 (neighbourhood composition)*

```bash
CHECKPOINT=$DBGNN_FRT bash scripts/06_khop_influence.sh
```

---

### Step 8 — Counterfactual analysis

*Reproduces: Figure 6 (edge removal impact, n=150 grids), Figure 7 (locality by hop distance)*

```bash
CHECKPOINT=$DBGNN_FRT bash scripts/07_counterfactuals.sh
```

---

### Table 5 — Feature ablation study

Table 5 tests DBGNN with different subsets of node and edge features. This is done by modifying the feature selection in [src/train/homo_gnn/graphset.py](src/train/homo_gnn/graphset.py) (see `node_features_names` at line 25) and then re-running training with `--model-name DBGNN`. The 24 configurations tested are documented in Table 5 of the paper.

---

## Reproducibility Notes

All models reproduce the paper's results closely. GATv2 on FRT-Stability occasionally has one seed that fails to converge, which inflates the standard deviation across runs. Individual converged seeds reach R²≈0.92, consistent with the paper. If the reported mean ± std differs, re-running with different seeds or using the pre-trained weights from Zenodo will give the expected result.

## CLI Reference

The main entrypoint exposes the following subcommands:

```
python main.py train gnn                       # train a GNN model
python main.py train non-graph                 # train MLP / GBT / LR
python main.py explain gnn                     # run post-hoc GNN explanations
python main.py explain non-graph               # run SHAP for non-graph models
python main.py eval model                      # evaluate a saved checkpoint
python main.py eval explanation edge-removal   # counterfactual analysis
python main.py eval explanation locality       # locality by hop distance
python main.py data analyze correlations       # feature correlation plots
python main.py data analyze node-influence     # k-hop influence analysis
```

Use `--help` on any subcommand for the full list of options:

```bash
python main.py train gnn --help
python main.py explain gnn --help
```

## Citation

```bibtex
@inproceedings{sadric2026assessing,
  title     = {Assessing Explanations of Graph Neural Networks for Dynamic Stability Assessment of Power Grids},
  author    = {Sadric, Martin and P{\"u}tz, Sebastian and Nauck, Christian and Hagenmeyer, Veit and Hellmann, Frank and Sch{\"a}fer, Benjamin},
  booktitle = {ACM Sustainability Week Companion '26},
  year      = {2026},
  doi       = {10.1145/3765611.3815508},
  publisher = {ACM},
  address   = {New York, NY, USA},
}
```

## License

This work is licensed under a [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/).

## Acknowledgements

We gratefully acknowledge funding from the Helmholtz Association Initiative and Networking Fund through Helmholtz AI (grant no. VH-NG-1727) and the Federal Ministry for Economic Affairs and Energy (BMWE, FKZ 03EI1092C). Computational resources were provided by the state of Baden-Württemberg through bwHPC and the Helmholtz Association via the HAICORE@KIT partition.

**AI coding assistants (GitHub Copilot, ChatGPT, and Claude) were used during the development of this codebase.**
