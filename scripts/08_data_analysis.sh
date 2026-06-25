#!/usr/bin/env bash
# Dataset analysis: feature correlations and FRT probability distributions.
#
# Reproduces:
#   Figure 10  — distribution of FRT probability p_frt by node type
#   Appendix   — feature correlation plots
#
# No trained model required.
#
# Usage:
#   bash scripts/08_data_analysis.sh
set -e

echo "================================================"
echo "  Dataset analysis"
echo "  Started: $(date)"
echo "================================================"

echo ""
echo "── Figure 10: FRT probability distribution by node type ────"
python main.py data analyze distribution \
    --dataset-path data/synthetic/input_data.h5

echo ""
echo "── FRT-Stability: feature correlations ────────"
python main.py data analyze correlations \
    --dataset-path data/synthetic/input_data.h5

echo ""
echo "── IEEE39-AC: feature correlations ────────────"
python main.py data analyze correlations \
    --dataset-path data/ieee39_ac_phys_dataset/input_data.h5

echo ""
echo "================================================"
echo "  Data analysis complete.  $(date)"
echo "================================================"
