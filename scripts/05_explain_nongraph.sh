#!/usr/bin/env bash
# Run SHAP explanations for non-graph models (GBT, MLP, LR).
#
# Reproduces:
#   Figure 4  — SHAP beeswarm plot for the GBT model on FRT-Stability
#
# Prerequisites:
#   pip install ".[shap]"   (or pip install shap)
#   Train non-graph models first (scripts/02_train_nongraph_models.sh).
#
# Usage:
#   bash scripts/05_explain_nongraph.sh
set -e

echo "================================================"
echo "  Non-graph model explanations (SHAP)"
echo "  Started: $(date)"
echo "================================================"

echo ""
echo "── FRT-Stability ──────────────────────────────"
python main.py explain non-graph \
    --dataset synthetic \
    --model all

echo ""
echo "── IEEE39-AC ──────────────────────────────────"
python main.py explain non-graph \
    --dataset active-power \
    --model all

echo ""
echo "================================================"
echo "  Non-graph explanations complete.  $(date)"
echo "================================================"
