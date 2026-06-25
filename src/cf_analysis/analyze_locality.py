#!/usr/bin/env python3
"""
Analysis Script 2: Locality Analysis of Edge Removal Effects

Demonstrates that edge removals primarily affect nodes in the immediate neighborhood
(0-hop and 1-hop) rather than distant nodes.

For each of 20 random test grids:
- Tests the best edge removal (that improves least stable node)
- Measures how much each node's prediction changes
- Categorizes nodes by hop distance from the removed edge
- Records statistics per hop distance

Outputs:
- CSV file with per-grid hop distance statistics
- Table showing average impact by hop distance across all grids
- Heatmap visualization of locality patterns

Usage:
    python analyze_locality.py --model-dir /path/to/checkpoint --num-grids 20 --output results/
"""

import argparse
import sys
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from torch_geometric.utils import to_networkx

# Add project root to path for PlotConfig import
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.plot_config import PlotConfig
from analysis_utils import (
    load_model,
    init_dataset,
    check_connectivity,
)

# Apply publication-quality plot settings
PlotConfig.apply()


def get_hop_distances(G: nx.Graph, edge_u: int, edge_v: int, num_nodes: int) -> Dict[int, int]:
    """
    Calculate hop distance from removed edge to each node.

    Args:
        G: NetworkX graph (original, before edge removal)
        edge_u: First endpoint of removed edge
        edge_v: Second endpoint of removed edge
        num_nodes: Total number of nodes

    Returns:
        Dictionary mapping node_idx -> hop_distance
    """
    path_u = nx.single_source_shortest_path_length(G, edge_u)
    path_v = nx.single_source_shortest_path_length(G, edge_v)

    hop_distances = {}
    for n in range(num_nodes):
        d_u = path_u.get(n, 999)
        d_v = path_v.get(n, 999)
        hop_distances[n] = min(d_u, d_v)

    return hop_distances


def analyze_single_grid_locality(
    gnn,
    sample,
    device: torch.device,
    grid_idx: int
) -> Tuple[Dict, pd.DataFrame]:
    """
    Analyze locality of edge removal effects for a single grid.

    Args:
        gnn: Loaded GNN model
        sample: Graph sample
        device: PyTorch device
        grid_idx: Index of the grid being analyzed

    Returns:
        Tuple of (summary_dict, detailed_dataframe)
    """
    num_nodes = sample.x.size(0)
    G_nx = to_networkx(sample, to_undirected=True)

    # Identify least stable node
    mask = sample.mask if (hasattr(sample, "mask") and sample.mask is not None) else \
           torch.ones(num_nodes, dtype=torch.bool, device=device)
    valid_indices = torch.nonzero(mask).squeeze()
    valid_labels = sample.y[mask]

    min_val, min_idx_local = torch.min(valid_labels, dim=0)
    target_node_idx = valid_indices[min_idx_local].item()

    # Baseline prediction
    with torch.no_grad():
        try:
            base_out = torch.squeeze(gnn.model(sample.x, sample.edge_index, sample.edge_attr, sample.batch))
        except TypeError:
            base_out = torch.squeeze(gnn.model(sample.x, sample.edge_index, None, sample.batch))

    base_out_cpu = base_out.cpu().numpy()
    baseline_pred = base_out_cpu[target_node_idx]

    # Find best edge removal
    edge_index_cpu = sample.edge_index.cpu().numpy()
    unique_lines = set()
    for i in range(edge_index_cpu.shape[1]):
        u, v = edge_index_cpu[0, i], edge_index_cpu[1, i]
        if u != v:
            unique_lines.add(tuple(sorted((u, v))))

    best_improvement = {"val": -999.0, "edge": None, "new_out": None}

    for (u, v) in unique_lines:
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

            diff = out[target_node_idx].item() - baseline_pred

            if diff > best_improvement["val"]:
                best_improvement = {"val": diff, "edge": (u, v), "new_out": out.cpu().numpy()}

    if best_improvement["edge"] is None:
        return None, None

    # Calculate hop distances from removed edge
    edge_u, edge_v = best_improvement["edge"]
    hop_distances = get_hop_distances(G_nx, edge_u, edge_v, num_nodes)

    # Calculate absolute changes per node
    new_out_cpu = best_improvement["new_out"]
    abs_changes = np.abs(new_out_cpu - base_out_cpu)

    # Group by hop distance
    hop_stats = defaultdict(list)
    for node_idx in range(num_nodes):
        hop = hop_distances[node_idx]
        if hop < 999:  # Exclude unreachable nodes
            hop_stats[hop].append(abs_changes[node_idx])

    # Calculate statistics per hop
    hop_summary = {}
    for hop in sorted(hop_stats.keys()):
        changes = hop_stats[hop]
        hop_summary[hop] = {
            "count": len(changes),
            "mean_abs_change": np.mean(changes),
            "median_abs_change": np.median(changes),
            "std_abs_change": np.std(changes),
            "max_abs_change": np.max(changes),
            "total_abs_change": np.sum(changes),
        }

    # Overall summary
    summary = {
        "grid_idx": grid_idx,
        "num_nodes": num_nodes,
        "target_node": target_node_idx,
        "improvement": best_improvement["val"],
        "edge_u": edge_u,
        "edge_v": edge_v,
    }

    # Add hop-wise summaries (up to 3 hops)
    for hop in range(4):
        if hop in hop_summary:
            summary[f"hop_{hop}_count"] = hop_summary[hop]["count"]
            summary[f"hop_{hop}_mean_change"] = hop_summary[hop]["mean_abs_change"]
            summary[f"hop_{hop}_total_change"] = hop_summary[hop]["total_abs_change"]
        else:
            summary[f"hop_{hop}_count"] = 0
            summary[f"hop_{hop}_mean_change"] = 0.0
            summary[f"hop_{hop}_total_change"] = 0.0

    # Create detailed DataFrame for this grid
    detailed_rows = []
    for hop, stats in hop_summary.items():
        detailed_rows.append({
            "grid_idx": grid_idx,
            "hop": hop,
            **stats
        })
    detailed_df = pd.DataFrame(detailed_rows)

    return summary, detailed_df


import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

def plot_results(summary_df: pd.DataFrame, detailed_df: pd.DataFrame, output_dir: Path):
    """
    Create high-visibility plots with 24pt font, serif style, and heavy lines.
    Matches the style of Analysis Script 1.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Publication Setup (Same as Script 1) ---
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

    # Limit analysis to 0-5 hops for clarity
    detailed_df = detailed_df[detailed_df['hop'] <= 5]

    # --- Plot 1: Average Impact by Hop (Bar Chart) ---
    fig, ax = plt.subplots(figsize=(10, 8))

    hop_avg = detailed_df.groupby('hop')['mean_abs_change'].agg(['mean', 'std'])
    x = hop_avg.index
    y = hop_avg['mean']
    yerr = hop_avg['std']

    # Bars with heavy outlines
    bars = ax.bar(
        x, y, 
        yerr=yerr,
        align='center',
        color=PlotConfig.get_color('sky_blue'),
        alpha=1.0,
        edgecolor='black',
        linewidth=2.5,
        capsize=10,
        error_kw={'lw': 3, 'capthick': 3, 'ecolor': 'black'}
    )

    ax.set_xlabel(r'Hop Distance')
    ax.set_ylabel(r'Mean Abs. Prediction Change')
    ax.set_title(r'Locality of Impact', pad=20)
    ax.set_xticks(x)
    
    # High-contrast grid
    ax.grid(axis='y', linestyle='--', alpha=0.7, linewidth=1.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    PlotConfig.save_figure(output_dir / 'locality_by_hop_24pt.pdf', dpi=600, formats=('pdf', 'png'))
    plt.close()

    # --- Plot 2: Heatmap (Grid vs Hop) ---
    # Heatmaps require specific handling to look good with huge fonts
    fig, ax = plt.subplots(figsize=(12, 10))

    pivot_data = detailed_df.pivot_table(
        values='mean_abs_change',
        index='grid_idx',
        columns='hop',
        fill_value=0
    )

    # Use seaborn but override the font sizes manually for the colorbar
    heatmap = sns.heatmap(
        pivot_data, 
        annot=True, 
        fmt='.2f', 
        cmap='YlOrRd',
        cbar_kws={'label': r'Mean Abs Change'},
        linewidths=1.5,
        linecolor='black',
        ax=ax,
        annot_kws={'fontsize': 14} # Annotations need to be smaller to fit
    )

    # Fix Colorbar Font Size
    cbar = heatmap.collections[0].colorbar
    cbar.ax.tick_params(labelsize=22)
    cbar.set_label(r'Mean Abs Change', size=24)

    ax.set_xlabel(r'Hop Distance')
    ax.set_ylabel(r'Grid Index')
    ax.set_title(r'Locality Pattern (Heatmap)', pad=20)

    plt.tight_layout()
    PlotConfig.save_figure(output_dir / 'locality_heatmap_24pt.pdf', dpi=600, formats=('pdf', 'png'))
    plt.close()

    # --- Plot 3: Distribution of Affected Nodes (Bar Chart) ---
    fig, ax = plt.subplots(figsize=(10, 8))

    hop_counts = detailed_df.groupby('hop')['count'].sum()

    bars = ax.bar(
        hop_counts.index, 
        hop_counts.values,
        color=PlotConfig.get_color('bluish_green'),
        alpha=1.0,
        edgecolor='black',
        linewidth=2.5
    )

    ax.set_xlabel(r'Hop Distance')
    ax.set_ylabel(r'Total Nodes Affected')
    ax.set_title(r'Affected Node Distribution', pad=20)
    ax.set_xticks(hop_counts.index)

    # High-contrast grid
    ax.grid(axis='y', linestyle='--', alpha=0.7, linewidth=1.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Add text labels on top of bars
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width()/2., 
            height + (height * 0.02),
            f'{int(height)}',
            ha='center', va='bottom', fontsize=20
        )

    plt.tight_layout()
    PlotConfig.save_figure(output_dir / 'nodes_by_hop_24pt.pdf', dpi=600, formats=('pdf', 'png'))
    plt.close()

    print(f"Plots saved to {output_dir}/")

def run_locality_analysis(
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
    output = output or (project_root / "results/locality_analysis")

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

    summaries = []
    detailed_dfs = []

    for i, grid_idx in enumerate(selected_indices):
        print(f"Processing grid {grid_idx} ({i+1}/{num_grids})...", end="\r")
        sample = test_set[grid_idx].to(device)
        summary, detailed = analyze_single_grid_locality(gnn, sample, device, grid_idx)

        if summary is not None:
            summaries.append(summary)
            detailed_dfs.append(detailed)

    print("\nAnalysis complete!")

    summary_df = pd.DataFrame(summaries)
    detailed_df = pd.concat(detailed_dfs, ignore_index=True)

    output.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output / "locality_summary.csv", index=False)
    detailed_df.to_csv(output / "locality_detailed.csv", index=False)

    print("\n" + "=" * 80)
    print("LOCALITY ANALYSIS RESULTS")
    print("=" * 80)

    print("\nAverage impact by hop distance (across all grids):")
    print("-" * 80)
    hop_stats = detailed_df.groupby("hop").agg({
        "count": "sum",
        "mean_abs_change": ["mean", "std"],
        "max_abs_change": "max",
    }).round(6)
    print(hop_stats)

    print("\n" + "=" * 80)
    print("LOCALITY EVIDENCE:")
    print("=" * 80)

    total_change_by_hop = detailed_df.groupby("hop")["total_abs_change"].sum()
    pct_0_1 = 0
    if len(total_change_by_hop) > 0:
        total_change = total_change_by_hop.sum()
        change_0_1_hop = total_change_by_hop[total_change_by_hop.index <= 1].sum()
        pct_0_1 = (change_0_1_hop / total_change * 100) if total_change > 0 else 0

        print(f"Total impact in 0-1 hops: {pct_0_1:.2f}% of all changes")
        print(f"Impact at 0-hop: {detailed_df[detailed_df['hop']==0]['mean_abs_change'].mean():.6f}")
        print(f"Impact at 1-hop: {detailed_df[detailed_df['hop']==1]['mean_abs_change'].mean():.6f}")
        if len(detailed_df[detailed_df['hop']>=2]) > 0:
            print(f"Impact at 2+ hops: {detailed_df[detailed_df['hop']>=2]['mean_abs_change'].mean():.6f}")

    print("=" * 80)

    plot_results(summary_df, detailed_df, output)

    with open(output / "summary.txt", "w") as f:
        f.write("LOCALITY ANALYSIS\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Model: {model_dir}\n")
        f.write(f"Dataset: {dataset_path}\n")
        f.write(f"Number of grids: {len(summary_df)}\n")
        f.write(f"Random seed: {random_seed}\n\n")
        f.write("RESULTS:\n")
        f.write(f"  Total impact in 0-1 hops: {pct_0_1:.2f}%\n")
        f.write(f"  Average impact at 0-hop: {detailed_df[detailed_df['hop']==0]['mean_abs_change'].mean():.6f}\n")
        f.write(f"  Average impact at 1-hop: {detailed_df[detailed_df['hop']==1]['mean_abs_change'].mean():.6f}\n")

    print(f"\nResults saved to {output}/")


def main():
    parser = argparse.ArgumentParser(description="Analyze locality of edge removal effects")
    parser.add_argument("--model-dir", type=Path, required=True, help="Path to model checkpoint")
    parser.add_argument("--dataset-path", type=Path,
                        default=project_root / "data/synthetic",
                        help="Path to dataset")
    parser.add_argument("--num-grids", type=int, default=20, help="Number of grids to analyze")
    parser.add_argument("--output", type=Path, default=project_root / "results/locality_analysis",
                        help="Output directory for results")
    parser.add_argument("--random-seed", type=int, default=42, help="Random seed for grid selection")
    parser.add_argument("--cpu", action="store_true", help="Force CPU usage")
    args = parser.parse_args()

    run_locality_analysis(
        model_dir=args.model_dir,
        dataset_path=args.dataset_path,
        num_grids=args.num_grids,
        output=args.output,
        random_seed=args.random_seed,
        cpu=args.cpu,
    )


if __name__ == "__main__":
    main()
