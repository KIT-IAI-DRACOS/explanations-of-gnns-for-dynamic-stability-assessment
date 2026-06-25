#!/usr/bin/env bash
# Compute k-hop neighbourhood influence analysis with Integrated Gradients.
#
# Reproduces:
#   Figure 5  — relative feature importance vs stability, by hop distance
#               (self-dominance vs neighbour-dominance for extreme outliers)
#   Table 6   — proportion of inverter / load neighbours per node category
#
# Prerequisites:
#   Train DBGNN on FRT-Stability (scripts/01_train_gnn_models.sh) and set CHECKPOINT.
#
# Usage:
#   CHECKPOINT=results/DBGNN/<timestamp>/best_model bash scripts/06_khop_influence.sh
set -e

CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to the DBGNN best_model directory}"

echo "================================================"
echo "  k-hop influence analysis"
echo "  Checkpoint: $CHECKPOINT"
echo "  Started: $(date)"
echo "================================================"

# ── Figure 5 + Table 6 ────────────────────────────────────────────────────────
echo ""
echo "[Fig 5] k-hop influence, all nodes, 0–4 hops (10 samples)"
python main.py data analyze node-influence \
    --checkpoint-path "$CHECKPOINT" \
    --num-samples 10 \
    --max-hops 4 \
    --algorithm IntegratedGradients \
    --plot-hop-vs-stability \
    --plot-all-nodes \
    --plot-neighborhood-composition \
    --plot-composition-grid

echo ""
echo "================================================"
echo "  k-hop influence analysis complete.  $(date)"
echo "================================================"
