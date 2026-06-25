#!/usr/bin/env python3
"""
K-Hop Influence Analysis: Percentage Sum Aggregation

Analyzes and plots the relative importance per hop (%) using percentage sum aggregation.

PLOTS THE 6 DEFINING LINES:
1. All Nodes (Avg)          - Global Baseline (System-wide behavior)
2. All Inverters (Avg)      - Generation Baseline
3. All Loads (Avg)          - Demand Baseline
4. Most Stable Inverter     - Best Case Generator (Max Prediction)
5. Least Stable Load        - Worst Case Load (Min Prediction)
6. Least Stable Component   - Absolute Worst Case (Min Prediction overall)

Usage:
    python analyse_node_features.py --checkpoint-path models/best_model.pth --num-samples 10 --algorithm GNNExplainer
"""

import argparse
import sys
import random
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch_geometric.utils import to_networkx
import networkx as nx

# Add project root to path
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.explain.homo_gnn.model_loader import load_model_for_explanation
from src.dracos_explain import Explainer
from src.dracos_explain.config import ExplainerConfig, ModelConfig
from src.dracos_explain.dracos_algorithm import get_algorithms
from src.plot_config import PlotConfig

# Apply publication-quality plot settings
PlotConfig.apply()


# ==========================================
# 1. NODE SELECTION LOGIC
# ==========================================

def identify_extreme_nodes(data, predictions) -> Dict:
    """Identify the specific extreme nodes based on Prediction Value."""
    node_features = data.x.cpu().numpy()
    pred_array = predictions.detach().cpu().numpy().flatten()

    # Node types
    is_inverter = node_features[:, 0] > 0.5
    is_load = node_features[:, 1] > 0.5

    inv_indices = np.where(is_inverter)[0]
    load_indices = np.where(is_load)[0]

    results = {}

    # 1. MOST STABLE INVERTER (Max Prediction)
    if len(inv_indices) > 0:
        best_inv_idx = inv_indices[np.argmax(pred_array[inv_indices])]
        results['most_stable_inverter'] = {
            'index': best_inv_idx,
            'value': pred_array[best_inv_idx]
        }
    else:
        results['most_stable_inverter'] = None

    # 2. LEAST STABLE LOAD (Min Prediction)
    if len(load_indices) > 0:
        worst_load_idx = load_indices[np.argmin(pred_array[load_indices])]
        results['least_stable_load'] = {
            'index': worst_load_idx,
            'value': pred_array[worst_load_idx]
        }
    else:
        results['least_stable_load'] = None

    # 3. LEAST STABLE COMPONENT (Min Prediction overall)
    worst_overall_idx = np.argmin(pred_array)
    results['least_stable_component'] = {
        'index': worst_overall_idx,
        'value': pred_array[worst_overall_idx]
    }

    return results


# ==========================================
# 2. METRIC UTILITIES
# ==========================================

def get_khop_subgraph_nodes(data, node_idx: int, num_hops: int) -> Dict[int, List[int]]:
    G = to_networkx(data, to_undirected=True)
    try:
        distances = nx.single_source_shortest_path_length(G, node_idx, cutoff=num_hops)
    except nx.NodeNotFound:
        return {}
    hop_groups = defaultdict(list)
    for node, dist in distances.items():
        hop_groups[dist].append(node)
    return dict(hop_groups)


def analyze_neighborhood_composition(data, node_idx: int, max_hops: int) -> Dict[int, Dict]:
    hop_groups = get_khop_subgraph_nodes(data, node_idx, max_hops)
    node_features = data.x.cpu().numpy()
    composition = {}
    for hop, nodes in hop_groups.items():
        if hop == 0: continue
        total = len(nodes)
        # Count node types in this hop
        is_inverter = node_features[nodes, 0] > 0.5
        is_load = node_features[nodes, 1] > 0.5
        num_inverters = np.sum(is_inverter)
        num_loads = np.sum(is_load)

        composition[hop] = {
            'total_nodes': total,
            'num_inverters': int(num_inverters),
            'num_loads': int(num_loads),
            'pct_inverters': (num_inverters / total * 100) if total > 0 else 0,
            'pct_loads': (num_loads / total * 100) if total > 0 else 0
        }
    return composition


def compute_khop_influence(explanation, data, node_idx: int, max_hops: int) -> Dict[int, float]:
    hop_groups = get_khop_subgraph_nodes(data, node_idx, max_hops)
    node_mask = explanation.node_mask.detach().cpu().numpy()
    if node_mask.ndim == 2:
        node_mask = np.abs(node_mask).sum(axis=1)
    else:
        node_mask = np.abs(node_mask)
    hop_influence = {}
    for hop, nodes in hop_groups.items():
        total_influence = np.sum(node_mask[nodes])
        hop_influence[hop] = float(total_influence)
    return hop_influence


def compute_influence_metrics(all_results, node_indices, max_hops):
    """Compute only percentage sum aggregation metric."""
    valid_indices = [idx for idx in node_indices if idx in all_results]
    if not valid_indices: return None

    raw_sums = []
    for idx in valid_indices:
        res = all_results[idx]
        khop = res['khop_influence']

        node_sums = np.zeros(max_hops + 1)

        for h in range(max_hops + 1):
            if h in khop:
                val_sum = khop[h]
                node_sums[h] = val_sum

        raw_sums.append(node_sums)

    raw_sums = np.array(raw_sums)
    sums_total = raw_sums.sum(axis=1, keepdims=True) + 1e-10

    return np.mean((raw_sums / sums_total) * 100, axis=0)


def explain_nodes(model, data, node_indices, algorithm, explainer_config, model_config, max_hops):
    results = {}
    explainer = Explainer(
        model=model, algorithm=algorithm, explanation_type='model',
        node_mask_type=explainer_config.node_mask_type,
        edge_mask_type=explainer_config.edge_mask_type, model_config=model_config,
    )

    print(f"  Generating explanations for {len(node_indices)} nodes...")
    for i, node_idx in enumerate(node_indices):
        explainer_kwargs = {'x': data.x, 'edge_index': data.edge_index, 'index': node_idx}
        if hasattr(data, 'edge_attr') and data.edge_attr is not None:
            explainer_kwargs['edge_attr'] = data.edge_attr

        explanation = explainer(**explainer_kwargs)
        
        khop_influence = compute_khop_influence(explanation, data, node_idx, max_hops)
        neighborhood_comp = analyze_neighborhood_composition(data, node_idx, max_hops)

        results[node_idx] = {
            'khop_influence': khop_influence,
            'neighborhood_composition': neighborhood_comp,
        }
    return results


# ==========================================
# 3. PLOTTING
# ==========================================

ACM_TITLE_SIZE = 24
ACM_SUBTITLE_SIZE = 22
ACM_LABEL_SIZE = 24
ACM_TICK_SIZE = 22
ACM_LEGEND_SIZE = 20
ACM_ANNOTATION_SIZE = 20


def apply_acm_plot_style():
    """Apply ACM-ready font sizes and line weights for consistency."""
    PlotConfig.apply({
        "font.size": ACM_LABEL_SIZE,
        "axes.titlesize": ACM_TITLE_SIZE,
        "axes.labelsize": ACM_LABEL_SIZE,
        "xtick.labelsize": ACM_TICK_SIZE,
        "ytick.labelsize": ACM_TICK_SIZE,
        "legend.fontsize": ACM_LEGEND_SIZE,
        "axes.linewidth": 2.5,
        "lines.linewidth": 2.5,
        "lines.markersize": 8,
        "xtick.major.width": 2.0,
        "ytick.major.width": 2.0,
        "xtick.major.size": 6,
        "ytick.major.size": 6,
    })

def plot_percentage_sum(metrics_map, max_hops, title, output_path):
    """Plot only the percentage sum aggregation."""
    apply_acm_plot_style()
    _, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.set_title(title, fontsize=ACM_TITLE_SIZE, pad=18)

    hops = range(max_hops + 1)

    # 6-LINE STYLE CONFIGURATION (using Okabe-Ito palette)
    styles = {
        'All Nodes (Avg)':         {'color': PlotConfig.get_color('gray'),            'ls': ':',  'lw': 2, 'alpha': 0.8},
        'All Inverters (Avg)':     {'color': PlotConfig.get_color('blue'),            'ls': '-',  'lw': 2, 'alpha': 0.6},
        'All Loads (Avg)':         {'color': PlotConfig.get_color('bluish_green'),    'ls': '-',  'lw': 2, 'alpha': 0.6},
        'Most Stable Inverter':    {'color': PlotConfig.get_color('blue'),            'ls': '--', 'lw': 3, 'marker': 'o', 'markeredgecolor': PlotConfig.get_color('black'), 'zorder': 9},
        'Least Stable Load':       {'color': PlotConfig.get_color('vermillion'),      'ls': '--', 'lw': 3, 'marker': 'D', 'markeredgecolor': PlotConfig.get_color('black'), 'zorder': 9},
        'Least Stable Component':  {'color': PlotConfig.get_color('reddish_purple'),  'ls': '--', 'lw': 3, 'marker': 'X', 'markeredgecolor': PlotConfig.get_color('black'), 'zorder': 10}
    }

    for name, data in metrics_map.items():
        if name not in styles: continue
        style = styles[name]
        ax.plot(hops, data, label=name, **style)

    ax.set_xlabel(r'$k$-Hop Distance', fontsize=ACM_LABEL_SIZE, labelpad=10)
    ax.set_ylabel(r'Relative Importance (\%)', fontsize=ACM_LABEL_SIZE, labelpad=10)
    ax.grid(True, alpha=0.3, linewidth=1.0)
    ax.set_xticks(hops)
    ax.legend(loc='best', fontsize=ACM_LEGEND_SIZE, framealpha=0.9)

    plt.tight_layout()

    # Save both PNG and SVG versions using PlotConfig
    PlotConfig.save_figure(output_path, dpi=300, formats=('png', 'svg'), verbose=True)
    plt.close()


def plot_all_nodes_by_stability(node_data_list, max_hops, title, output_path, node_type='Load', n_extreme=5):
    """
    Plot mean + std band for all nodes, with N extreme nodes highlighted.

    Args:
        node_data_list: List of tuples (node_idx, stability_value, influence_percentages)
        max_hops: Maximum number of hops
        title: Plot title
        output_path: Where to save the plot
        node_type: 'Load' or 'Inverter' for labeling
        n_extreme: Number of extreme nodes to highlight (default: 5)
    """
    if not node_data_list:
        print(f"  No {node_type} nodes to plot")
        return

    apply_acm_plot_style()
    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    ax.set_title(title, fontsize=ACM_TITLE_SIZE, pad=18)

    hops = np.array(range(max_hops + 1))

    # Sort by stability
    sorted_data = sorted(node_data_list, key=lambda x: x[1])

    # Extract all influence percentages as array for statistics
    all_influence_pcts = np.array([data[2] for data in sorted_data])

    # Compute mean and std
    mean_influence = np.mean(all_influence_pcts, axis=0)
    std_influence = np.std(all_influence_pcts, axis=0)

    # Plot std band
    ax.fill_between(hops, mean_influence - std_influence, mean_influence + std_influence,
                    alpha=0.3, color=PlotConfig.get_color('gray'), label='Mean ± Std (all nodes)')

    # Plot mean line
    ax.plot(hops, mean_influence, color=PlotConfig.get_color('gray'), linewidth=2.5,
            linestyle='-', label=f'Mean (N={len(node_data_list)})')

    # Select extreme nodes based on node type
    if node_type == 'Load':
        # For loads: highlight the N least stable (lowest stability values)
        extreme_nodes = sorted_data[:n_extreme]
        extreme_label = f'{n_extreme} Least Stable Loads'
        cmap = plt.cm.Reds
    else:
        # For inverters: highlight the N most stable (highest stability values)
        extreme_nodes = sorted_data[-n_extreme:]
        extreme_label = f'{n_extreme} Most Stable Inverters'
        cmap = plt.cm.Blues

    # Normalize colors for extreme nodes
    extreme_stabilities = [node[1] for node in extreme_nodes]
    if len(set(extreme_stabilities)) > 1:
        norm = plt.Normalize(vmin=min(extreme_stabilities), vmax=max(extreme_stabilities))
    else:
        norm = plt.Normalize(vmin=extreme_stabilities[0] - 0.1, vmax=extreme_stabilities[0] + 0.1)

    # Plot extreme nodes with distinct styling
    for i, (node_idx, stability, influence_pcts) in enumerate(extreme_nodes):
        color = cmap(0.4 + 0.5 * i / max(1, n_extreme - 1))  # Gradient within the colormap
        ax.plot(hops, influence_pcts, color=color, linewidth=2, alpha=0.9,
                marker='o', markersize=5, markeredgecolor='black', markeredgewidth=0.5,
                label=f'Stability={stability:.3f}' if i < 3 else None)  # Only label first 3 for clarity

    # Add colorbar for extreme nodes
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, label=f'Stability ({extreme_label})')

    cbar.ax.tick_params(labelsize=ACM_TICK_SIZE)
    ax.set_xlabel(r'$k$-Hop Distance', fontsize=ACM_LABEL_SIZE, labelpad=10)
    ax.set_ylabel(r'Relative Importance (\%)', fontsize=ACM_LABEL_SIZE, labelpad=10)
    ax.grid(True, alpha=0.3, linewidth=1.0)
    ax.set_xticks(hops)
    ax.legend(loc='best', fontsize=ACM_LEGEND_SIZE, framealpha=0.9)

    # Add text showing statistics
    stats_text = f'N = {len(node_data_list)} {node_type}s\nHighlighted: {extreme_label}'
    ax.text(0.02, 0.98, stats_text,
            transform=ax.transAxes, fontsize=ACM_ANNOTATION_SIZE, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()

    # Save both PNG and SVG versions using PlotConfig
    PlotConfig.save_figure(output_path, dpi=300, formats=('png', 'svg'), verbose=True)
    plt.close()


def plot_hop_influence_vs_stability_2x2(inverter_data, load_data, extreme_inverters, extreme_loads,
                                        max_hops, title, output_path):
    """
    Create a 2x2 scatter plot showing influence at each hop (0-3) vs stability.
    X-axis: Stability (prediction value), Y-axis: Relative importance (%)

    Args:
        inverter_data: List of tuples (node_idx, stability_value, influence_percentages) for regular inverters
        load_data: List of tuples (node_idx, stability_value, influence_percentages) for regular loads
        extreme_inverters: List of tuples for most stable inverters (one per sample)
        extreme_loads: List of tuples for least stable loads (one per sample)
        max_hops: Maximum number of hops (should be >= 3 for 2x2 plot)
        title: Overall plot title
        output_path: Where to save the plot
    """
    if not inverter_data and not load_data:
        print("  No data to plot for hop influence vs stability")
        return

    apply_acm_plot_style()
    # 1x4 layout for better hop comparison
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(title, fontsize=ACM_TITLE_SIZE, y=1.02)

    # Colors (Okabe-Ito) - semantic meaning:
    # Inverters: warm colors (typically unstable/active)
    # Loads: cool colors (typically stable/passive)
    inverter_color = PlotConfig.get_color('vermillion')        # #D55E00 - warm, suggests instability
    load_color = PlotConfig.get_color('sky_blue')              # #56B4E9 - cool, suggests stability
    extreme_inverter_color = PlotConfig.get_color('bluish_green')  # #009E73 - cool (unusual: stable inverter)
    extreme_load_color = PlotConfig.get_color('orange')            # #E69F00 - warm (unusual: unstable load)

    # Subplot titles with descriptions
    hop_titles = [
        '0-Hop: Self',
        '1-Hop: Direct Neighbors',
        '2-Hop: 2nd Neighbors',
        '3-Hop: 3rd Neighbors'
    ]

    # Track handles for unified legend
    legend_handles = []
    legend_labels = []

    for hop in range(min(4, max_hops + 1)):
        ax = axes[hop]
        ax.set_title(hop_titles[hop], fontsize=ACM_SUBTITLE_SIZE)

        # Plot regular inverter nodes (triangles, vermillion)
        if inverter_data:
            inv_stabilities = [d[1] for d in inverter_data]
            inv_influences = [d[2][hop] for d in inverter_data if len(d[2]) > hop]
            if inv_influences:
                h = ax.scatter(inv_stabilities[:len(inv_influences)], inv_influences,
                              c=inverter_color, alpha=0.6, s=90, marker='^',
                              edgecolors='black', linewidth=0.8)
                if hop == 0:
                    legend_handles.append(h)
                    legend_labels.append('Inverter')

        # Plot regular load nodes (circles, sky blue)
        if load_data:
            load_stabilities = [d[1] for d in load_data]
            load_influences = [d[2][hop] for d in load_data if len(d[2]) > hop]
            if load_influences:
                h = ax.scatter(load_stabilities[:len(load_influences)], load_influences,
                              c=load_color, alpha=0.6, s=90, marker='o',
                              edgecolors='black', linewidth=0.8)
                if hop == 0:
                    legend_handles.append(h)
                    legend_labels.append('Load')

        # Plot extreme inverters - most stable (triangles, teal green, larger with star marker)
        if extreme_inverters:
            ext_inv_stabilities = [d[1] for d in extreme_inverters]
            ext_inv_influences = [d[2][hop] for d in extreme_inverters if len(d[2]) > hop]
            if ext_inv_influences:
                h = ax.scatter(ext_inv_stabilities[:len(ext_inv_influences)], ext_inv_influences,
                              c=extreme_inverter_color, alpha=1.0, s=220, marker='^',
                              edgecolors='black', linewidth=2.0, zorder=10)
                if hop == 0:
                    legend_handles.append(h)
                    legend_labels.append('Most Stable Inverter')

        # Plot extreme loads - least stable (circles, orange, larger)
        if extreme_loads:
            ext_load_stabilities = [d[1] for d in extreme_loads]
            ext_load_influences = [d[2][hop] for d in extreme_loads if len(d[2]) > hop]
            if ext_load_influences:
                h = ax.scatter(ext_load_stabilities[:len(ext_load_influences)], ext_load_influences,
                              c=extreme_load_color, alpha=1.0, s=220, marker='o',
                              edgecolors='black', linewidth=2.0, zorder=10)
                if hop == 0:
                    legend_handles.append(h)
                    legend_labels.append('Least Stable Load')

        ax.set_xlabel('Stability', fontsize=ACM_LABEL_SIZE, labelpad=8)
        if hop == 0:
            ax.set_ylabel(r'Relative Importance (\%)', fontsize=ACM_LABEL_SIZE, labelpad=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 100)
        ax.tick_params(axis='both', labelsize=ACM_TICK_SIZE, width=2, length=6)
        ax.grid(True, alpha=0.2, linewidth=1.0, color='gray')

    # Unified legend outside plot area
    fig.legend(legend_handles, legend_labels, loc='upper center', ncol=4,
               fontsize=ACM_LEGEND_SIZE, framealpha=0.95, bbox_to_anchor=(0.5, 0.98))

    plt.tight_layout(rect=[0, 0, 1, 0.92])  # Leave space for legend at top

    # Save both PNG and SVG versions using PlotConfig
    PlotConfig.save_figure(output_path, dpi=300, formats=('png', 'svg'), verbose=True)
    plt.close()


def plot_neighborhood_composition_grid(inverter_comp_data, load_comp_data, max_hops, title, output_path):
    """
    Create a 2x3 scatter plot showing % of opposite node type in k-hop neighborhood vs stability.
    Row 1: Inverter nodes (showing % Load neighbors)
    Row 2: Load nodes (showing % Inverter neighbors)
    Columns: 1-hop, 2-hop, 3-hop

    Args:
        inverter_comp_data: List of (node_idx, stability, neighborhood_composition) for inverters
        load_comp_data: List of (node_idx, stability, neighborhood_composition) for loads
        max_hops: Maximum number of hops
        title: Overall plot title
        output_path: Where to save the plot
    """
    if not inverter_comp_data and not load_comp_data:
        print("  No data to plot for neighborhood composition")
        return

    apply_acm_plot_style()
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(title, fontsize=ACM_TITLE_SIZE, y=1.02)

    # Colors (Okabe-Ito)
    inverter_color = PlotConfig.get_color('vermillion')
    load_color = PlotConfig.get_color('sky_blue')

    hop_titles = ['1-Hop: Direct', '2-Hop', '3-Hop']

    legend_handles = []
    legend_labels = []

    # Row 0: Inverter nodes showing % Load neighbors
    # Row 1: Load nodes showing % Inverter neighbors
    for row, (node_data, node_color, node_label, pct_key, neighbor_label) in enumerate([
        (inverter_comp_data, inverter_color, 'Inverter', 'pct_loads', 'Load'),
        (load_comp_data, load_color, 'Load', 'pct_inverters', 'Inverter')
    ]):
        for col, hop in enumerate([1, 2, 3]):
            if hop > max_hops:
                continue

            ax = axes[row, col]

            # Set title only for top row
            if row == 0:
                ax.set_title(hop_titles[col], fontsize=ACM_SUBTITLE_SIZE)

            # Set row label on left
            if col == 0:
                ax.set_ylabel(f'{node_label} Nodes\n\\% {neighbor_label} Neighbors', fontsize=ACM_LABEL_SIZE)
            else:
                ax.set_ylabel(f'\\% {neighbor_label} Neighbors', fontsize=ACM_LABEL_SIZE)

            # Plot nodes
            if node_data:
                stabilities = []
                pct_neighbors = []
                for _, stability, neighborhood_comp in node_data:
                    if hop in neighborhood_comp:
                        stabilities.append(stability)
                        pct_neighbors.append(neighborhood_comp[hop][pct_key])

                if stabilities:
                    marker = '^' if row == 0 else 'o'
                    h = ax.scatter(stabilities, pct_neighbors,
                                  c=node_color, alpha=0.6, s=90, marker=marker,
                                  edgecolors='black', linewidth=0.8)
                    if col == 0:
                        legend_handles.append(h)
                        legend_labels.append(node_label)

            ax.set_xlabel('Stability', fontsize=ACM_LABEL_SIZE)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 100)
            ax.tick_params(axis='both', labelsize=ACM_TICK_SIZE, width=2, length=6)
            ax.grid(True, alpha=0.2, linewidth=1.0, color='gray')

    # Unified legend outside plot area
    fig.legend(legend_handles, legend_labels, loc='upper center', ncol=2,
               fontsize=ACM_LEGEND_SIZE, framealpha=0.95, bbox_to_anchor=(0.5, 0.98))

    plt.tight_layout(rect=[0, 0, 1, 0.92])

    # Save both PNG and SVG versions using PlotConfig
    PlotConfig.save_figure(output_path, dpi=300, formats=('png', 'svg'), verbose=True)
    plt.close()


def plot_neighborhood_composition_vs_stability(node_data_list, title, output_path,
                                               source_node_type='Load', neighbor_type='Inverter'):
    """
    Scatter plot: % of neighbor_type nodes in 1-hop neighborhood vs node stability.

    Args:
        node_data_list: List of tuples (node_idx, stability_value, neighborhood_composition)
        title: Plot title
        output_path: Where to save the plot
        source_node_type: Type of nodes being analyzed ('Load' or 'Inverter')
        neighbor_type: Type of neighbors to count ('Inverter' or 'Load')
    """
    if not node_data_list:
        print(f"  No {source_node_type} nodes to plot")
        return

    apply_acm_plot_style()
    # Extract data
    stabilities = []
    pct_neighbors = []

    for node_idx, stability, neighborhood_comp in node_data_list:
        if 1 not in neighborhood_comp:  # Check if 1-hop data exists
            continue

        hop1_data = neighborhood_comp[1]
        if neighbor_type == 'Inverter':
            pct = hop1_data['pct_inverters']
        else:
            pct = hop1_data['pct_loads']

        stabilities.append(stability)
        pct_neighbors.append(pct)

    if not stabilities:
        print(f"  No valid 1-hop neighborhood data for {source_node_type} nodes")
        return

    # Create scatter plot
    fig, ax = plt.subplots(1, 1, figsize=(10, 7))
    ax.set_title(title, fontsize=ACM_TITLE_SIZE, pad=18)

    # Color by stability
    if source_node_type == 'Load':
        cmap = plt.cm.RdYlGn  # Red (unstable) to Green (stable)
    else:
        cmap = plt.cm.RdYlBu  # Red (unstable) to Blue (stable)

    scatter = ax.scatter(pct_neighbors, stabilities, c=stabilities, cmap=cmap,
                        alpha=0.6, s=120, edgecolors='black', linewidth=0.8)

    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax, label='Stability (Prediction Value)')
    cbar.ax.tick_params(labelsize=ACM_TICK_SIZE)

    # Add trend line
    if len(stabilities) > 1:
        z = np.polyfit(pct_neighbors, stabilities, 1)
        p = np.poly1d(z)
        x_trend = np.linspace(min(pct_neighbors), max(pct_neighbors), 100)
        ax.plot(x_trend, p(x_trend), "r--", alpha=0.8, linewidth=2,
                label=f'Trend: y={z[0]:.4f}x+{z[1]:.4f}')

        # Calculate correlation
        correlation = np.corrcoef(pct_neighbors, stabilities)[0, 1]
        ax.text(0.02, 0.98, f'Correlation: {correlation:.3f}',
                transform=ax.transAxes, fontsize=ACM_ANNOTATION_SIZE, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

    ax.set_xlabel(f'\\% {neighbor_type} Nodes in 1-Hop Neighborhood', fontsize=ACM_LABEL_SIZE)
    ax.set_ylabel('Stability (Prediction Value)', fontsize=ACM_LABEL_SIZE)
    ax.grid(True, alpha=0.3, linewidth=1.0)
    ax.legend(loc='best', fontsize=ACM_LEGEND_SIZE)

    # Add sample count
    ax.text(0.98, 0.02, f'N = {len(stabilities)} {source_node_type}s',
            transform=ax.transAxes, fontsize=ACM_ANNOTATION_SIZE,
            horizontalalignment='right', verticalalignment='bottom',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()

    # Save both PNG and SVG versions using PlotConfig
    PlotConfig.save_figure(output_path, dpi=300, formats=('png', 'svg'), verbose=True)
    plt.close()


# ==========================================
# 4. MAIN
# ==========================================

def run_influence_analysis(args) -> None:
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = project_root / "results/influence_6lines"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from {args.checkpoint_path}...")
    trainable_gnn, _ = load_model_for_explanation(args.checkpoint_path, None)
    model = trainable_gnn.NN.model
    test_set = trainable_gnn.test_set

    random.seed(args.random_seed)
    n_samples = min(args.num_samples, len(test_set))
    sample_indices = random.sample(range(len(test_set)), n_samples)
    sample_indices.sort()
    
    print(f"Using Algorithm: {args.algorithm}")
    if args.algorithm == 'GNNExplainer':
        print(f"  - Epochs: {args.gnn_explainer_epochs}")
        print(f"  - LR: {args.gnn_explainer_lr}")
    
    # Global Accumulators for the 6 Categories
    global_data = {
        'all_nodes': [],
        'all_inverters': [],
        'all_loads': [],
        'most_stable_inverters': [],
        'least_stable_loads': [],
        'least_stable_components': []
    }

    # Additional data for individual node plots (if --plot-all-nodes is enabled)
    all_inverter_nodes_data = []  # List of (node_idx, stability, influence_pcts)
    all_load_nodes_data = []      # List of (node_idx, stability, influence_pcts)

    # Data for neighborhood composition analysis (if --plot-neighborhood-composition is enabled)
    all_inverter_comp_data = []  # List of (node_idx, stability, neighborhood_composition)
    all_load_comp_data = []      # List of (node_idx, stability, neighborhood_composition)

    # Data for hop vs stability scatter plots (if --plot-hop-vs-stability is enabled)
    hop_stability_inverter_data = []  # List of (node_idx, stability, influence_pcts) - regular inverters
    hop_stability_load_data = []      # List of (node_idx, stability, influence_pcts) - regular loads
    hop_stability_extreme_inverters = []  # Most stable inverter per sample
    hop_stability_extreme_loads = []      # Least stable load per sample

    # Data for neighborhood composition grid (if --plot-composition-grid is enabled)
    comp_grid_inverter_data = []  # All inverters: (node_idx, stability, neighborhood_composition)
    comp_grid_load_data = []      # All loads
    
    explainer_config = ExplainerConfig(explanation_type='model', node_mask_type='attributes', edge_mask_type=None)
    model_config = ModelConfig(mode='regression', task_level='node', return_type='raw')
    
    # Initialize Algorithms Dictionary
    algorithm_params = {'epochs': args.gnn_explainer_epochs, 'lr': args.gnn_explainer_lr}
    available_algorithms = get_algorithms(algorithm_params)
    
    if args.algorithm not in available_algorithms:
        print(f"Error: {args.algorithm} not supported by DracosExplainer. Available: {list(available_algorithms.keys())}")
        sys.exit(1)
        
    algorithm = available_algorithms[args.algorithm]

    for sample_idx in sample_indices:
        print(f"\n--- Processing Sample {sample_idx} ---")
        data = test_set[sample_idx]
        device = next(model.parameters()).device
        data = data.to(device)

        # 1. Prediction
        model.eval()
        with torch.no_grad():
            try:
                preds = model(data.x, data.edge_index, getattr(data, 'edge_attr', None))
            except TypeError:
                preds = model(data.x, data.edge_index)

        # 2. Identify Extreme Nodes
        extremes = identify_extreme_nodes(data, preds)
        stab_inv = extremes['most_stable_inverter']
        bad_load = extremes['least_stable_load']
        worst_comp = extremes['least_stable_component']

        # 3. Explain Nodes (All + Extremes)
        node_features = data.x.cpu().numpy()
        all_inv = np.where(node_features[:, 0] > 0.5)[0].tolist()
        all_load = np.where(node_features[:, 1] > 0.5)[0].tolist()
        all_nodes = list(set(all_inv + all_load))

        results = explain_nodes(model, data, all_nodes, algorithm, explainer_config, model_config, args.max_hops)

        # 4. Accumulate
        # 1. All Nodes
        global_data['all_nodes'].extend([results[i] for i in all_nodes if i in results])
        # 2. All Inverters
        global_data['all_inverters'].extend([results[i] for i in all_inv if i in results])
        # 3. All Loads
        global_data['all_loads'].extend([results[i] for i in all_load if i in results])
        # 4. Most Stable Inverter
        if stab_inv and stab_inv['index'] in results:
            global_data['most_stable_inverters'].append(results[stab_inv['index']])
        # 5. Least Stable Load
        if bad_load and bad_load['index'] in results:
            global_data['least_stable_loads'].append(results[bad_load['index']])
        # 6. Least Stable Component
        if worst_comp and worst_comp['index'] in results:
            global_data['least_stable_components'].append(results[worst_comp['index']])

        # Generate per-sample stability plots
        if args.plot_all_nodes:
            pred_array = preds.detach().cpu().numpy().flatten()

            # Collect data for this sample
            sample_inverter_data = []
            sample_load_data = []

            # Inverter nodes
            for inv_idx in all_inv:
                if inv_idx in results:
                    influence_pcts = compute_influence_metrics(results, [inv_idx], args.max_hops)
                    if influence_pcts is not None:
                        sample_inverter_data.append((inv_idx, pred_array[inv_idx], influence_pcts))
            # Load nodes
            for load_idx in all_load:
                if load_idx in results:
                    influence_pcts = compute_influence_metrics(results, [load_idx], args.max_hops)
                    if influence_pcts is not None:
                        sample_load_data.append((load_idx, pred_array[load_idx], influence_pcts))

            # Generate per-sample plots
            sample_out = output_dir / f'sample_{sample_idx}'
            sample_out.mkdir(parents=True, exist_ok=True)

            if sample_inverter_data:
                plot_all_nodes_by_stability(
                    sample_inverter_data,
                    args.max_hops,
                    rf"Sample {sample_idx}: Inverter Nodes - $k$-Hop Influence ({args.algorithm})",
                    sample_out / 'inverter_nodes_by_stability.png',
                    node_type='Inverter'
                )

            if sample_load_data:
                plot_all_nodes_by_stability(
                    sample_load_data,
                    args.max_hops,
                    rf"Sample {sample_idx}: Load Nodes - $k$-Hop Influence ({args.algorithm})",
                    sample_out / 'load_nodes_by_stability.png',
                    node_type='Load'
                )

            # Also accumulate for global plots
            all_inverter_nodes_data.extend(sample_inverter_data)
            all_load_nodes_data.extend(sample_load_data)

        # Collect neighborhood composition data
        if args.plot_neighborhood_composition:
            pred_array = preds.detach().cpu().numpy().flatten()
            # Inverter nodes
            for inv_idx in all_inv:
                if inv_idx in results:
                    neighborhood_comp = results[inv_idx]['neighborhood_composition']
                    all_inverter_comp_data.append((inv_idx, pred_array[inv_idx], neighborhood_comp))
            # Load nodes
            for load_idx in all_load:
                if load_idx in results:
                    neighborhood_comp = results[load_idx]['neighborhood_composition']
                    all_load_comp_data.append((load_idx, pred_array[load_idx], neighborhood_comp))

        # Collect data for hop vs stability scatter plots
        if args.plot_hop_vs_stability:
            pred_array = preds.detach().cpu().numpy().flatten()

            # Get extreme node indices for this sample
            extreme_inv_idx = stab_inv['index'] if stab_inv else None
            extreme_load_idx = bad_load['index'] if bad_load else None

            # Inverter nodes (exclude the extreme one)
            for inv_idx in all_inv:
                if inv_idx in results and inv_idx != extreme_inv_idx:
                    influence_pcts = compute_influence_metrics(results, [inv_idx], args.max_hops)
                    if influence_pcts is not None:
                        hop_stability_inverter_data.append((inv_idx, pred_array[inv_idx], influence_pcts))

            # Load nodes (exclude the extreme one)
            for load_idx in all_load:
                if load_idx in results and load_idx != extreme_load_idx:
                    influence_pcts = compute_influence_metrics(results, [load_idx], args.max_hops)
                    if influence_pcts is not None:
                        hop_stability_load_data.append((load_idx, pred_array[load_idx], influence_pcts))

            # Add extreme nodes separately
            if extreme_inv_idx is not None and extreme_inv_idx in results:
                influence_pcts = compute_influence_metrics(results, [extreme_inv_idx], args.max_hops)
                if influence_pcts is not None:
                    hop_stability_extreme_inverters.append((extreme_inv_idx, pred_array[extreme_inv_idx], influence_pcts))

            if extreme_load_idx is not None and extreme_load_idx in results:
                influence_pcts = compute_influence_metrics(results, [extreme_load_idx], args.max_hops)
                if influence_pcts is not None:
                    hop_stability_extreme_loads.append((extreme_load_idx, pred_array[extreme_load_idx], influence_pcts))

        # Collect data for neighborhood composition grid
        if args.plot_composition_grid:
            pred_array = preds.detach().cpu().numpy().flatten()

            # All inverter nodes
            for inv_idx in all_inv:
                if inv_idx in results:
                    neighborhood_comp = results[inv_idx]['neighborhood_composition']
                    comp_grid_inverter_data.append((inv_idx, pred_array[inv_idx], neighborhood_comp))

            # All load nodes
            for load_idx in all_load:
                if load_idx in results:
                    neighborhood_comp = results[load_idx]['neighborhood_composition']
                    comp_grid_load_data.append((load_idx, pred_array[load_idx], neighborhood_comp))

        # 5. Plot Individual Sample (Optional check)
        sample_metrics = {
            'All Nodes (Avg)': compute_influence_metrics(results, all_nodes, args.max_hops),
            'All Inverters (Avg)': compute_influence_metrics(results, all_inv, args.max_hops),
            'All Loads (Avg)': compute_influence_metrics(results, all_load, args.max_hops),
        }
        if stab_inv:
            sample_metrics['Most Stable Inverter'] = compute_influence_metrics(results, [stab_inv['index']], args.max_hops)
        if bad_load:
            sample_metrics['Least Stable Load'] = compute_influence_metrics(results, [bad_load['index']], args.max_hops)
        if worst_comp:
            sample_metrics['Least Stable Component'] = compute_influence_metrics(results, [worst_comp['index']], args.max_hops)
            
        # Filter None
        sample_metrics = {k: v for k, v in sample_metrics.items() if v is not None}
        
        sample_out = output_dir / f'sample_{sample_idx}'
        sample_out.mkdir(parents=True, exist_ok=True)
        plot_percentage_sum(sample_metrics, args.max_hops,
                           rf"$k$-Hop Neighborhood Influence Analysis (Sample {sample_idx}, {args.algorithm})",
                           sample_out / 'influence_percentage_sum.png')


    # --- GLOBAL AGGREGATION ---
    print(f"\n{'='*60}")
    print(f"GLOBAL SUMMARY (N={n_samples})")
    print(f"{'='*60}")
    
    def list_to_metrics(data_list):
        if not data_list: return None
        fake_dict = {i: d for i, d in enumerate(data_list)}
        return compute_influence_metrics(fake_dict, list(range(len(data_list))), args.max_hops)

    global_metrics = {
        'All Nodes (Avg)': list_to_metrics(global_data['all_nodes']),
        'All Inverters (Avg)': list_to_metrics(global_data['all_inverters']),
        'All Loads (Avg)': list_to_metrics(global_data['all_loads']),
        'Most Stable Inverter': list_to_metrics(global_data['most_stable_inverters']),
        'Least Stable Load': list_to_metrics(global_data['least_stable_loads']),
        'Least Stable Component': list_to_metrics(global_data['least_stable_components'])
    }
    
    global_metrics = {k: v for k, v in global_metrics.items() if v is not None}

    plot_percentage_sum(global_metrics, args.max_hops,
                       rf"$k$-Hop Neighborhood Influence Analysis (Global Average, {args.algorithm})",
                       output_dir / 'GLOBAL_INFLUENCE_PERCENTAGE_SUM.png')

    # Generate individual node plots if requested
    if args.plot_all_nodes:
        print(f"\n{'='*60}")
        print(f"GENERATING INDIVIDUAL NODE PLOTS")
        print(f"{'='*60}")

        # Plot all inverter nodes
        if all_inverter_nodes_data:
            print(f"Plotting {len(all_inverter_nodes_data)} inverter nodes...")
            plot_all_nodes_by_stability(
                all_inverter_nodes_data,
                args.max_hops,
                rf"All Inverter Nodes - $k$-Hop Influence (Colored by Stability, {args.algorithm})",
                output_dir / 'ALL_INVERTER_NODES_BY_STABILITY.png',
                node_type='Inverter'
            )
        else:
            print("No inverter nodes to plot")

        # Plot all load nodes
        if all_load_nodes_data:
            print(f"Plotting {len(all_load_nodes_data)} load nodes...")
            plot_all_nodes_by_stability(
                all_load_nodes_data,
                args.max_hops,
                rf"All Load Nodes - $k$-Hop Influence (Colored by Stability, {args.algorithm})",
                output_dir / 'ALL_LOAD_NODES_BY_STABILITY.png',
                node_type='Load'
            )
        else:
            print("No load nodes to plot")

    # Generate neighborhood composition analysis plots if requested
    if args.plot_neighborhood_composition:
        print(f"\n{'='*60}")
        print(f"GENERATING NEIGHBORHOOD COMPOSITION ANALYSIS")
        print(f"{'='*60}")

        # 1. Load nodes with % Inverter neighbors
        if all_load_comp_data:
            print(f"Plotting Load nodes vs % Inverter neighbors...")
            plot_neighborhood_composition_vs_stability(
                all_load_comp_data,
                rf"Load Nodes: Stability vs \\% Inverter Neighbors ({args.algorithm})",
                output_dir / 'LOAD_NODES_VS_PCT_INVERTER_NEIGHBORS.png',
                source_node_type='Load',
                neighbor_type='Inverter'
            )
        else:
            print("No load composition data to plot")

        # 2. Load nodes with % Load neighbors
        if all_load_comp_data:
            print(f"Plotting Load nodes vs % Load neighbors...")
            plot_neighborhood_composition_vs_stability(
                all_load_comp_data,
                rf"Load Nodes: Stability vs \\% Load Neighbors ({args.algorithm})",
                output_dir / 'LOAD_NODES_VS_PCT_LOAD_NEIGHBORS.png',
                source_node_type='Load',
                neighbor_type='Load'
            )
        else:
            print("No load composition data to plot")

        # 3. Inverter nodes with % Inverter neighbors
        if all_inverter_comp_data:
            print(f"Plotting Inverter nodes vs % Inverter neighbors...")
            plot_neighborhood_composition_vs_stability(
                all_inverter_comp_data,
                rf"Inverter Nodes: Stability vs \\% Inverter Neighbors ({args.algorithm})",
                output_dir / 'INVERTER_NODES_VS_PCT_INVERTER_NEIGHBORS.png',
                source_node_type='Inverter',
                neighbor_type='Inverter'
            )
        else:
            print("No inverter composition data to plot")

        # 4. Inverter nodes with % Load neighbors
        if all_inverter_comp_data:
            print(f"Plotting Inverter nodes vs % Load neighbors...")
            plot_neighborhood_composition_vs_stability(
                all_inverter_comp_data,
                rf"Inverter Nodes: Stability vs \\% Load Neighbors ({args.algorithm})",
                output_dir / 'INVERTER_NODES_VS_PCT_LOAD_NEIGHBORS.png',
                source_node_type='Inverter',
                neighbor_type='Load'
            )
        else:
            print("No inverter composition data to plot")

    # Generate hop vs stability 2x2 scatter plot if requested
    if args.plot_hop_vs_stability:
        print(f"\n{'='*60}")
        print(f"GENERATING HOP VS STABILITY SCATTER PLOTS")
        print(f"{'='*60}")

        if hop_stability_inverter_data or hop_stability_load_data:
            print(f"Plotting 2x2 scatter: {len(hop_stability_inverter_data)} inverters, {len(hop_stability_load_data)} loads")
            print(f"  Extremes: {len(hop_stability_extreme_inverters)} most stable inverters, {len(hop_stability_extreme_loads)} least stable loads")
            plot_hop_influence_vs_stability_2x2(
                hop_stability_inverter_data,
                hop_stability_load_data,
                hop_stability_extreme_inverters,
                hop_stability_extreme_loads,
                args.max_hops,
                rf"$k$-hop Influence vs Stability ({args.algorithm})",
                output_dir / 'HOP_INFLUENCE_VS_STABILITY_2x2.png'
            )
        else:
            print("No data to plot for hop vs stability")

    # Generate neighborhood composition grid plot if requested
    if args.plot_composition_grid:
        print(f"\n{'='*60}")
        print(f"GENERATING NEIGHBORHOOD COMPOSITION GRID PLOT")
        print(f"{'='*60}")

        if comp_grid_inverter_data or comp_grid_load_data:
            print(f"Data: {len(comp_grid_inverter_data)} inverters, {len(comp_grid_load_data)} loads")
            print("Plotting: Inverters vs % Load neighbors, Loads vs % Inverter neighbors...")
            plot_neighborhood_composition_grid(
                comp_grid_inverter_data,
                comp_grid_load_data,
                args.max_hops,
                rf"Neighborhood Composition vs Stability ({args.algorithm})",
                output_dir / 'COMPOSITION_GRID.png'
            )
        else:
            print("No data to plot for composition grid")

    print("\nAnalysis Complete.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint-path', required=True)
    parser.add_argument('--num-samples', type=int, default=10)
    parser.add_argument('--max-hops', type=int, default=5)
    parser.add_argument('--random-seed', type=int, default=42)
    parser.add_argument('--output-dir', type=str, default=None)

    parser.add_argument('--algorithm', type=str, default='IntegratedGradients',
                        choices=['IntegratedGradients', 'GNNExplainer', 'ShapleyValueSampling', 'GradientShap'],
                        help='Explanation algorithm to use')

    parser.add_argument('--gnn-explainer-epochs', type=int, default=100,
                        help='Number of epochs for GNNExplainer (default: 100)')
    parser.add_argument('--gnn-explainer-lr', type=float, default=0.01,
                        help='Learning rate for GNNExplainer (default: 0.01)')

    parser.add_argument('--plot-all-nodes', action='store_true',
                        help='Generate additional plots showing all individual nodes colored by stability')
    parser.add_argument('--plot-neighborhood-composition', action='store_true',
                        help='Generate scatter plots showing neighborhood composition vs stability (4 combinations)')
    parser.add_argument('--plot-hop-vs-stability', action='store_true',
                        help='Generate 1x4 scatter plot showing hop influence vs stability for loads and inverters')
    parser.add_argument('--plot-composition-grid', action='store_true',
                        help='Generate 2x3 scatter plots showing %% inverters/loads in k-hop neighborhood vs stability')

    args = parser.parse_args()
    run_influence_analysis(args)


if __name__ == '__main__':
    main()
