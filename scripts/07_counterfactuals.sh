#!/usr/bin/env bash
# Run counterfactual edge-removal analysis and locality analysis.
#
# Reproduces:
#   Figure 6  — edge removal impact on predicted stability (GT / Baseline / Improved)
#   Figure 7  — mean absolute prediction change by hop distance from removed edge
#
# Prerequisites:
#   Train DBGNN on FRT-Stability (scripts/01_train_gnn_models.sh) and set CHECKPOINT.
#
# Usage:
#   CHECKPOINT=results/DBGNN/<timestamp>/best_model bash scripts/07_counterfactuals.sh
set -e

CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to the DBGNN best_model directory}"

echo "================================================"
echo "  Counterfactual analysis (edge removal + locality)"
echo "  Checkpoint: $CHECKPOINT"
echo "  Started: $(date)"
echo "================================================"

# ── Figure 6: Edge removal impact across 150 test grids ───────────────────────
echo ""
echo "[Fig 6] Edge removal impact — 150 test grids"
python main.py eval explanation edge-removal \
    --model-dir "$CHECKPOINT" \
    --num-grids 150 \
    --random-seed 42

# ── Figure 7: Locality of impact by hop distance ──────────────────────────────
echo ""
echo "[Fig 7] Locality analysis — 150 test grids"
python main.py eval explanation locality \
    --model-dir "$CHECKPOINT" \
    --num-grids 150 \
    --random-seed 42

echo ""
echo "================================================"
echo "  Counterfactual analysis complete.  $(date)"
echo "================================================"
