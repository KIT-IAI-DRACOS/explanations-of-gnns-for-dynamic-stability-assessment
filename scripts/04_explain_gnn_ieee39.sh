#!/usr/bin/env bash
# Run GNN explanations on the IEEE39-AC dataset (known ground-truth validation).
# Also runs the dummy-feature sanity check.
#
# Reproduces:
#   Figure 2a  — spatial explanation for node 16 (1-hop locality)
#   Figure 2b  — local feature importance for node 16
#   Figure 2c  — aggregated feature importance across all nodes (with dummy)
#
# Prerequisites:
#   Train DBGNN on IEEE39-AC first (scripts/01_train_gnn_models.sh) and set CHECKPOINT.
#
# Usage:
#   CHECKPOINT=results/DBGNN/<timestamp>/best_model bash scripts/04_explain_gnn_ieee39.sh
set -e

CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to the IEEE39-AC DBGNN best_model directory}"

echo "================================================"
echo "  GNN explanations — IEEE39-AC (validation)"
echo "  Checkpoint: $CHECKPOINT"
echo "  Started: $(date)"
echo "================================================"

# ── Figure 2a+b: Local explanation for node 16 ────────────────────────────────
echo ""
echo "[Fig 2a+b] IntegratedGradients — node 16, local + spatial"
python main.py explain gnn \
    --checkpoint-path "$CHECKPOINT" \
    --algorithms IntegratedGradients \
    --node-indices "16" \
    --node-selection-mode manual \
    --plot-types aggregated_node_features \
    --plot-types node_feature_masks \
    --with-dummy \
    --sample-index 0

# ── Figure 2c: Aggregated importance with dummy feature ───────────────────────
echo ""
echo "[Fig 2c] IntegratedGradients — aggregated all nodes (with dummy sanity check)"
python main.py explain gnn \
    --checkpoint-path "$CHECKPOINT" \
    --algorithms IntegratedGradients \
    --node-selection-mode by_node_type \
    --node-types all_nodes \
    --plot-types aggregated_node_features \
    --with-dummy \
    --sample-indices "0,1,2,3,4,5,6,7,8,9"

# ── OOD sample (IEEE-96): qualitative generalization check ───────────────────
echo ""
echo "[OOD] IntegratedGradients — IEEE-96 out-of-distribution sample"
python main.py explain gnn \
    --checkpoint-path "$CHECKPOINT" \
    --algorithms IntegratedGradients \
    --algorithms ShapleyValueSampling \
    --algorithms GNNExplainer \
    --node-selection-mode by_node_type \
    --node-types all_nodes \
    --plot-types aggregated_node_features \
    --use-ood-sample \
    --shapley-n-samples 25 \
    --gnn-explainer-epochs 200

echo ""
echo "================================================"
echo "  IEEE39-AC explanations complete.  $(date)"
echo "================================================"
