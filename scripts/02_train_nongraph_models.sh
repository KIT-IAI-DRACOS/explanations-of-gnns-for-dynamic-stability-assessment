#!/usr/bin/env bash
# Train non-graph baselines: Linear Regression, MLP, Gradient Boosted Trees (GBT).
#
# Reproduces:
#   Table 1 / Table 7  — non-graph rows (MLP, GBT skill / R² scores)
#
# Runtime: minutes (no GPU required).
# Models are saved to:  models/non_graph_models/
#
# Usage:
#   bash scripts/02_train_nongraph_models.sh
set -e

echo "================================================"
echo "  Non-graph baseline training"
echo "  Started: $(date)"
echo "================================================"

echo ""
echo "── FRT-Stability ──────────────────────────────"
python main.py train non-graph --dataset synthetic

echo ""
echo "── IEEE39-AC ──────────────────────────────────"
python main.py train non-graph --dataset active-power

echo ""
echo "================================================"
echo "  Non-graph training complete.  $(date)"
echo "  Results: results/  |  Models: models/non_graph_models/"
echo "================================================"
