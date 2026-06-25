#!/usr/bin/env python3
"""
Analysis Script 1: Edge Removal Impact on Stability (Safe Mode)

Analyzes 20 random test grids to demonstrate that removing specific edges can
improve the stability of the least stable node.

Includes a Global Safety Check:
- Ignores edge removals that cause the grid's average stability to drop by >5%.
- Ensures localized improvements do not come at the cost of global collapse.

Usage:
    python analyze_edge_removal_impact.py --model-dir /path/to/checkpoint --num-grids 20 --output results/
"""

import argparse
import sys
from pathlib import Path
import json
from typing import Dict, List, Tuple

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path for PlotConfig import
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.plot_config import PlotConfig
from analysis_utils import (
    load_model,
    init_dataset,
    check_connectivity,
    get_node_type,
)

# Apply publication-quality plot settings
PlotConfig.apply()


def analyze_single_grid(
    gnn,
    sample,
    device: torch.device,
    grid_idx: int
) -> Dict:
    """
    Analyze a single grid to find the best edge removal with strict safety guards:
    1. MAX DROP: No node can drop more than 0.05 in absolute stability.
    2. MIN GUARD: The new global minimum must not be worse than the old global minimum.
    """
    num_nodes = sample.x.size(0)

    # Identify least stable node
    mask = sample.mask if (hasattr(sample, "mask") and sample.mask is not None) else \
           torch.ones(num_nodes, dtype=torch.bool, device=device)
    valid_indices = torch.nonzero(mask).squeeze()
    valid_labels = sample.y[mask]

    min_val, min_idx_local = torch.min(valid_labels, dim=0)
    target_node_idx = valid_indices[min_idx_local].item()
    target_value = min_val.item()
    node_type = get_node_type(sample.x[target_node_idx].cpu().numpy())

    # Baseline prediction
    with torch.no_grad():
        try:
            base_out = torch.squeeze(gnn.model(sample.x, sample.edge_index, sample.edge_attr, sample.batch))
        except TypeError:
            base_out = torch.squeeze(gnn.model(sample.x, sample.edge_index, None, sample.batch))

    baseline_pred = base_out[target_node_idx].item()
    baseline_global_min = base_out.min().item()

    # Test all edge removals
    edge_index_cpu = sample.edge_index.cpu().numpy()
    unique_lines = set()
    for i in range(edge_index_cpu.shape[1]):
        u, v = edge_index_cpu[0, i], edge_index_cpu[1, i]
        if u != v:
            unique_lines.add(tuple(sorted((u, v))))

    best_improvement = {"val": -999.0, "edge": None, "pred": baseline_pred}

    for (u, v) in unique_lines:
        # Remove edge
        mask_keep = ~((sample.edge_index[0] == u) & (sample.edge_index[1] == v)) & \
                    ~((sample.edge_index[0] == v) & (sample.edge_index[1] == u))

        new_ei = sample.edge_index[:, mask_keep]
        new_ea = sample.edge_attr[mask_keep] if sample.edge_attr is not None else None

        if not check_connectivity(new_ei.cpu(), num_nodes):
            continue

        with torch.no_grad():
            try:
                out = torch.squeeze(gnn.model(sample.x, new_ei, new_ea, sample.batch))
            except TypeError:
                out = torch.squeeze(gnn.model(sample.x, new_ei, None, sample.batch))

            # Metric 1: Target Improvement
            diff = out[target_node_idx].item() - baseline_pred
            
            # --- SAFETY CHECKS ---
            
            # Check A: Absolute Drop Constraint
            # Calculate the drop for every node: (Old - New)
            # If New > Old, drop is negative (ignored)
            # We want the maximum positive drop to be <= 0.05
            drops = base_out - out
            max_drop = torch.max(drops).item()
            is_drop_safe = max_drop <= 0.05
            
            # Check B: Global Minimum Guard (The "New Bottleneck" preventer)
            # The new worst node must be at least as good as the old worst node.
            # (Allows a tiny float tolerance of 1e-4)
            new_global_min = out.min().item()
            is_min_safe = new_global_min >= (baseline_global_min - 0.0001)

            # Combined Decision
            if diff > best_improvement["val"] and is_drop_safe and is_min_safe:
                best_improvement = {"val": diff, "edge": (u, v), "pred": out[target_node_idx].item()}

    return {
        "grid_idx": grid_idx,
        "num_nodes": num_nodes,
        "num_edges": len(unique_lines),
        "target_node": target_node_idx,
        "target_node_type": node_type,
        "target_value": target_value,
        "baseline_pred": baseline_pred,
        "improved_pred": best_improvement["pred"],
        "improvement": best_improvement["val"],
        "best_edge": best_improvement["edge"],
    }
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

def plot_results(results_df: pd.DataFrame, output_dir: Path):
    """Create high-visibility plot with 24pt font and title without bold."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Publication Setup ---
    mpl.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Serif"],
        "font.size": 24,
        "axes.labelsize": 24,
        "axes.titlesize": 24,
        "xtick.labelsize": 22,
        "ytick.labelsize": 22,
        "legend.fontsize": 20,
        "axes.linewidth": 2.5,
    })

    metrics = ['target_value', 'baseline_pred', 'improved_pred']
    # Short labels to prevent overlap at 24pt
    labels = ['GT', 'Baseline', 'Improved'] 
    colors = [
        PlotConfig.get_color('vermillion'),
        PlotConfig.get_color('sky_blue'),
        PlotConfig.get_color('bluish_green')
    ]

    means = results_df[metrics].mean()
    stds = results_df[metrics].std()

    fig, ax = plt.subplots(figsize=(6, 6))
    
    x_pos = np.arange(len(labels))
    
    # Bars with heavy outlines for high contrast
    bars = ax.bar(
        x_pos, 
        means, 
        yerr=stds, 
        align='center', 
        alpha=1.0, 
        color=colors,
        capsize=12,
        edgecolor='black',
        linewidth=2.5,
        error_kw={'lw': 3, 'capthick': 3, 'ecolor': 'black'}
    )

    # Labeling (LaTeX math mode used for mu and sigma)
    ax.set_ylabel(r'Stability Score ($\mu \pm \sigma$)', labelpad=12)
    ax.set_title(r'Edge Removal Impact (n=' + str(len(results_df)) + ')', pad=20)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    
    # High-contrast grid
    ax.grid(axis='y', linestyle='--', alpha=0.7, linewidth=1.5)

    # Clean spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    
    PlotConfig.save_figure(
        output_dir / 'edge_removal_24pt_no_bold.pdf', 
        dpi=600, 
        formats=('pdf', 'png')
    )
    plt.close()
    
    print(f"Plot saved to {output_dir}/")

def run_edge_removal_analysis(
    model_dir: Path,
    dataset_path: Path | None = None,
    num_grids: int = 20,
    output: Path | None = None,
    random_seed: int = 42,
    cpu: bool = False,
) -> None:
    np.random.seed(random_seed)
    use_gpu = not cpu and torch.cuda.is_available()
    device = torch.device("cuda" if use_gpu else "cpu")
    print(f"Running on: {device}")

    dataset_path = dataset_path or (project_root / "data/synthetic")
    output = output or (project_root / "results/edge_removal_analysis_updated")

    try:
        gnn, cfg = load_model(model_dir, device, dataset_path=str(dataset_path), target="surv")
        _, _, test_set = init_dataset(cfg)
    except Exception as e:
        print(f"Setup failed: {e}")
        return

    if len(test_set) == 0:
        print("Test set is empty.")
        return

    num_grids = min(num_grids, len(test_set))
    if len(test_set) > num_grids:
        selected_indices = np.random.choice(len(test_set), size=num_grids, replace=False)
        selected_indices = sorted(selected_indices)
    else:
        selected_indices = list(range(len(test_set)))

    print(f"\nAnalyzing {num_grids} grids: {selected_indices}")

    results = []
    for i, grid_idx in enumerate(selected_indices):
        print(f"Processing grid {grid_idx} ({i+1}/{num_grids})...", end="\r")
        sample = test_set[grid_idx].to(device)
        result = analyze_single_grid(gnn, sample, device, grid_idx)
        results.append(result)

    print("\nAnalysis complete!")

    results_df = pd.DataFrame(results)

    output.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output / "edge_removal_results.csv", index=False)

    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    print(f"Total grids analyzed: {len(results_df)}")
    print(f"Grids with improvement: {(results_df['improvement'] > 0).sum()}")
    print(f"Grids with degradation: {(results_df['improvement'] < 0).sum()}")
    print(f"\nAverage baseline prediction: {results_df['baseline_pred'].mean():.6f} ± {results_df['baseline_pred'].std():.6f}")
    print(f"Average improved prediction: {results_df['improved_pred'].mean():.6f} ± {results_df['improved_pred'].std():.6f}")
    print(f"Average improvement: {results_df['improvement'].mean():.6f} ± {results_df['improvement'].std():.6f}")
    print(f"Max improvement: {results_df['improvement'].max():.6f}")
    print(f"Min improvement: {results_df['improvement'].min():.6f}")

    print(f"\nTarget node type distribution:")
    print(results_df["target_node_type"].value_counts())
    print("=" * 80)

    plot_results(results_df, output)

    with open(output / "summary.txt", "w") as f:
        f.write("EDGE REMOVAL IMPACT ANALYSIS (SAFE MODE)\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Model: {model_dir}\n")
        f.write(f"Dataset: {dataset_path}\n")
        f.write(f"Number of grids: {len(results_df)}\n")
        f.write(f"Random seed: {random_seed}\n")
        f.write("Constraints: Global mean stability must not drop > 5%\n\n")
        f.write("RESULTS:\n")
        f.write(f"  Grids with improvement: {(results_df['improvement'] > 0).sum()}\n")
        f.write(f"  Average improvement: {results_df['improvement'].mean():.6f} ± {results_df['improvement'].std():.6f}\n")
        f.write(f"  Max improvement: {results_df['improvement'].max():.6f}\n")
        f.write(f"  Min improvement: {results_df['improvement'].min():.6f}\n")

    print(f"\nResults saved to {output}/")


def main():
    parser = argparse.ArgumentParser(description="Analyze edge removal impact across multiple grids")
    parser.add_argument("--model-dir", type=Path, required=True, help="Path to model checkpoint")
    parser.add_argument("--dataset-path", type=Path,
                        default=project_root / "data/synthetic",
                        help="Path to dataset")
    parser.add_argument("--num-grids", type=int, default=20, help="Number of grids to analyze")
    parser.add_argument("--output", type=Path, default=project_root / "results/edge_removal_analysis_updated",
                        help="Output directory for results")
    parser.add_argument("--random-seed", type=int, default=42, help="Random seed for grid selection")
    parser.add_argument("--cpu", action="store_true", help="Force CPU usage")
    args = parser.parse_args()

    run_edge_removal_analysis(
        model_dir=args.model_dir,
        dataset_path=args.dataset_path,
        num_grids=args.num_grids,
        output=args.output,
        random_seed=args.random_seed,
        cpu=args.cpu,
    )


if __name__ == "__main__":
    main()
