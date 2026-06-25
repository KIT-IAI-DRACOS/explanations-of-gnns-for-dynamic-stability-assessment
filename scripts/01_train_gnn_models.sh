#!/usr/bin/env bash
# Train all four GNN architectures (GCN, GATv2, TAG, DBGNN) on both datasets.
#
# Reproduces:
#   Table 1 / Table 7  — overall skill / R² scores (graph-based rows)
#   Table 2 / Table 8  — skill / R² broken down by node type (inverter / load)
#   Table 4            — MSE metrics including extreme outlier nodes
#
# Runtime: several hours on GPU (5 seeds × 1000 epochs × 4 models × 2 datasets).
# Models are saved to:  results/<model_name>/<timestamp>/
#
# Usage:
#   bash scripts/01_train_gnn_models.sh
set -e

echo "================================================"
echo "  GNN training — FRT-Stability + IEEE39-AC"
echo "  Started: $(date)"
echo "================================================"

# ── FRT-Stability (surv target) ───────────────────────────────────────────────
echo ""
echo "── FRT-Stability ──────────────────────────────"

for MODEL in GCN TAG GAT DBGNN; do
    echo ""
    echo "[$MODEL] FRT-Stability"
    python main.py train gnn \
        --dataset synthetic \
        --target surv \
        --model-name "$MODEL" \
        --epochs 1000 \
        --num-seeds 5 \
        --save-best
done

# ── IEEE39-AC (active-power target) ──────────────────────────────────────────
echo ""
echo "── IEEE39-AC ──────────────────────────────────"

for MODEL in GCN TAG GAT DBGNN; do
    echo ""
    echo "[$MODEL] IEEE39-AC"
    python main.py train gnn \
        --dataset active-power \
        --target active-power \
        --model-name "$MODEL" \
        --epochs 1000 \
        --num-seeds 5 \
        --save-best
done

echo ""
echo "================================================"
echo "  GNN training complete.  $(date)"
echo "  Results: results/multi_seed_summaries/"
echo "================================================"
