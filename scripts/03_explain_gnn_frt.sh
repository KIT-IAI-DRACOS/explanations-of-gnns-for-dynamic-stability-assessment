#!/usr/bin/env bash
# Run GNN post-hoc explanations on FRT-Stability using all gradient-based
# methods and Shapley Value Sampling.
#
# Reproduces:
#   Figure 3   — aggregated feature importance (IntegratedGradients + ShapleyValueSampling)
#   Figure 8   — all five gradient-based methods side-by-side
#   Figure 9   — GNNExplainer aggregated feature importance
#   Figure 11  — feature importance split by node type (load / inverter)
#   Figure 12  — spatial (per-node) explanation for sample 0
#
# Prerequisites:
#   Train DBGNN first (scripts/01_train_gnn_models.sh) and set CHECKPOINT below.
#
# Usage:
#   CHECKPOINT=results/DBGNN/<timestamp>/best_model bash scripts/03_explain_gnn_frt.sh
set -e

CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to the DBGNN best_model directory}"

echo "================================================"
echo "  GNN explanations — FRT-Stability"
echo "  Checkpoint: $CHECKPOINT"
echo "  Started: $(date)"
echo "================================================"

# ── Figure 3a: IntegratedGradients — all nodes aggregated ─────────────────────
echo ""
echo "[Fig 3a] IntegratedGradients — aggregated (all nodes)"
python main.py explain gnn \
    --checkpoint-path "$CHECKPOINT" \
    --algorithms IntegratedGradients \
    --node-selection-mode by_node_type \
    --node-types all_nodes \
    --plot-types aggregated_node_features \
    --sample-indices "0,1,2,3,4,5,6,7,8,9"

# ── Figure 3b: ShapleyValueSampling — all nodes aggregated (1 sample) ─────────
echo ""
echo "[Fig 3b] ShapleyValueSampling — aggregated (all nodes, sample 0)"
python main.py explain gnn \
    --checkpoint-path "$CHECKPOINT" \
    --algorithms ShapleyValueSampling \
    --node-selection-mode by_node_type \
    --node-types all_nodes \
    --plot-types aggregated_node_features \
    --shapley-n-samples 25 \
    --sample-index 0

# ── Figure 8: All five gradient-based methods ─────────────────────────────────
echo ""
echo "[Fig 8] All five gradient-based methods — aggregated (all nodes)"
python main.py explain gnn \
    --checkpoint-path "$CHECKPOINT" \
    --algorithms IntegratedGradients \
    --algorithms Saliency \
    --algorithms InputXGradient \
    --algorithms GuidedBackprop \
    --algorithms Deconvolution \
    --node-selection-mode by_node_type \
    --node-types all_nodes \
    --plot-types aggregated_node_features \
    --sample-indices "0,1,2,3,4,5,6,7,8,9"

# ── Figure 9: GNNExplainer ────────────────────────────────────────────────────
echo ""
echo "[Fig 9] GNNExplainer — aggregated (all nodes)"
python main.py explain gnn \
    --checkpoint-path "$CHECKPOINT" \
    --algorithms GNNExplainer \
    --node-selection-mode by_node_type \
    --node-types all_nodes \
    --plot-types aggregated_node_features \
    --gnn-explainer-epochs 200 \
    --gnn-explainer-lr 0.01 \
    --sample-indices "0,1,2,3,4,5,6,7,8,9"

# ── Figure 11: Feature importance by node type ────────────────────────────────
echo ""
echo "[Fig 11] IntegratedGradients — by node type (load / inverter)"
python main.py explain gnn \
    --checkpoint-path "$CHECKPOINT" \
    --algorithms IntegratedGradients \
    --node-selection-mode by_node_type \
    --node-types all_nodes \
    --node-types inverter \
    --node-types load \
    --plot-types aggregated_node_features \
    --sample-indices "0,1,2,3,4,5,6,7,8,9"

# ── Figure 12: Spatial explanation for sample 0 ───────────────────────────────
echo ""
echo "[Fig 12] IntegratedGradients — spatial (sample 0, all nodes)"
python main.py explain gnn \
    --checkpoint-path "$CHECKPOINT" \
    --algorithms IntegratedGradients \
    --node-selection-mode by_node_type \
    --node-types all_nodes \
    --plot-types node_feature_masks \
    --sample-index 0

echo ""
echo "================================================"
echo "  FRT-Stability explanations complete.  $(date)"
echo "================================================"
