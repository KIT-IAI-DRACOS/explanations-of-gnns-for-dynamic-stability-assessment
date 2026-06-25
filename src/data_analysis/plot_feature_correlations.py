#!/usr/bin/env python3
"""
Plot node feature correlations (including with target) for the IEEE39 dataset.

This script creates a publication-quality correlation heatmap showing:
- Correlations between node features (Q, V, θ)
- Correlations between features and the target (Active Power)

Uses Okabe-Ito colorblind-friendly colors and LaTeX fonts.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.plot_config import PlotConfig


def load_ieee39_data(file_path: str, num_samples: int = None):
    """
    Load IEEE39 dataset from HDF5 file.

    Args:
        file_path: Path to input_data.h5
        num_samples: Number of samples to load (None = all)

    Returns:
        Tuple of (node_features, targets, feature_names, target_name)
    """
    all_x = []
    all_y = []

    with h5py.File(file_path, 'r') as f:
        # Get sample keys (numeric keys)
        keys = sorted([k for k in f.keys() if k.isdigit()], key=int)

        if num_samples:
            keys = keys[:num_samples]

        # Detect target key and feature names from the first sample
        first_grp = f[keys[0]]
        target_keys = list(first_grp["targets"].keys())
        n_features = first_grp["node_features"].shape[1]

        if "active-power" in target_keys:
            target_key = "active-power"
            target_name = "Active Power"
            feature_names = ["Reactive Power", "Voltage Magnitude", "Voltage Angle"]
        elif "surv" in target_keys:
            target_key = "surv"
            target_name = "FRT Survival Probability"
            feature_names = ["P", "Q", "NF Parameter", "G_k", "B_k", "B_k_sh",
                             "Is Inverter", "Is Slack", "Is Load"][:n_features]
        else:
            target_key = target_keys[0]
            target_name = target_key
            feature_names = [f"Feature {i}" for i in range(n_features)]

        for k in keys:
            grp = f[k]
            x = grp["node_features"][:]
            y = grp["targets"][target_key][:]
            all_x.append(x)
            all_y.append(y)

    # Stack all data
    all_x = np.concatenate(all_x, axis=0)
    all_y = np.concatenate(all_y, axis=0)

    return all_x, all_y, feature_names, target_name


def plot_correlation_matrix(all_x: np.ndarray, all_y: np.ndarray,
                           feature_names: list, target_name: str,
                           output_path: str = None):
    """
    Create a publication-quality correlation heatmap.

    Args:
        all_x: Node features array [N, num_features]
        all_y: Target array [N]
        feature_names: List of feature names
        target_name: Name of the target variable
        output_path: Path to save the plot (None = show)
    """
    # Apply publication-quality settings
    PlotConfig.apply()

    # Create DataFrame with features and target
    data_matrix = np.column_stack([all_x, all_y.reshape(-1, 1)])
    column_names = feature_names + [target_name]
    df = pd.DataFrame(data_matrix, columns=column_names)

    # Compute correlation matrix
    corr_matrix = df.corr()

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))

    # Create heatmap with Okabe-Ito inspired colormap
    # Blue for positive, Pink for negative correlations
    cmap = sns.diverging_palette(330, 220, s=80, l=55, as_cmap=True)  # Pink to Blue

    # Plot heatmap
    mask = np.zeros_like(corr_matrix, dtype=bool)
    # Optionally mask upper triangle: mask[np.triu_indices_from(mask, k=1)] = True

    heatmap = sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt='.3f',
        cmap=cmap,
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=2,
        cbar_kws={'shrink': 0.8, 'label': 'Correlation'},
        annot_kws={'size': 20, 'weight': 'bold'},
        ax=ax
    )

    # Style adjustments for publication
    ax.set_xticklabels(ax.get_xticklabels(), fontsize=18, rotation=45, ha='right')
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=18, rotation=0)

    # Title
    ax.set_title('Node Feature Correlations (IEEE 39-Bus)', fontsize=24, fontweight='bold', pad=20)

    # Colorbar font size
    cbar = heatmap.collections[0].colorbar
    cbar.ax.tick_params(labelsize=16)
    cbar.ax.set_ylabel('Correlation', fontsize=18)

    plt.tight_layout()

    # Save or show
    if output_path:
        # Save in both PNG and SVG
        plt.savefig(output_path, bbox_inches='tight', dpi=300)
        print(f"Saved: {output_path}")

        # Also save SVG
        svg_path = output_path.replace('.png', '.svg')
        plt.savefig(svg_path, bbox_inches='tight')
        print(f"Saved: {svg_path}")
    else:
        plt.show()

    plt.close()

    return corr_matrix


def plot_pairwise_scatter(all_x: np.ndarray, all_y: np.ndarray,
                         feature_names: list, target_name: str,
                         output_path: str = None, sample_size: int = 2000):
    """
    Create pairwise scatter plots of features vs target.

    Args:
        all_x: Node features array
        all_y: Target array
        feature_names: List of feature names
        target_name: Name of target
        output_path: Path to save plot
        sample_size: Number of points to plot (for performance)
    """
    PlotConfig.apply()

    # Sample data for plotting (too many points = slow)
    if len(all_y) > sample_size:
        indices = np.random.choice(len(all_y), sample_size, replace=False)
        x_sample = all_x[indices]
        y_sample = all_y[indices]
    else:
        x_sample = all_x
        y_sample = all_y

    # Create subplot grid
    n_features = all_x.shape[1]
    fig, axes = plt.subplots(1, n_features, figsize=(5 * n_features, 5))

    # Okabe-Ito blue for scatter points
    scatter_color = PlotConfig.get_color('blue')

    for i, (ax, feat_name) in enumerate(zip(axes, feature_names)):
        ax.scatter(x_sample[:, i], y_sample, alpha=0.3, s=10, c=scatter_color)

        # Add regression line
        z = np.polyfit(x_sample[:, i], y_sample, 1)
        p = np.poly1d(z)
        x_line = np.linspace(x_sample[:, i].min(), x_sample[:, i].max(), 100)
        ax.plot(x_line, p(x_line), color=PlotConfig.get_color('vermillion'),
                linewidth=2, linestyle='--', label='Linear fit')

        # Compute correlation
        corr = np.corrcoef(x_sample[:, i], y_sample)[0, 1]

        ax.set_xlabel(feat_name, fontsize=18)
        ax.set_ylabel(target_name if i == 0 else '', fontsize=18)
        ax.set_title(f'r = {corr:.3f}', fontsize=20, fontweight='bold')
        ax.tick_params(labelsize=14)
        ax.grid(True, alpha=0.3)

    plt.suptitle(f'Feature vs {target_name} Scatter Plots', fontsize=24, fontweight='bold', y=1.02)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, bbox_inches='tight', dpi=300)
        print(f"Saved: {output_path}")
        svg_path = output_path.replace('.png', '.svg')
        plt.savefig(svg_path, bbox_inches='tight')
        print(f"Saved: {svg_path}")
    else:
        plt.show()

    plt.close()


def run_feature_correlation_plots(
    dataset_path: Path | None = None,
    output_dir: Path | None = None,
    num_samples: int | None = None,
    scatter: bool = False,
) -> None:
    dataset_path = dataset_path or (project_root / "data/ieee39_ac_phys_dataset/input_data.h5")
    output_dir = output_dir or (project_root / "results/correlation_plots")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from: {dataset_path}")
    all_x, all_y, feature_names, target_name = load_ieee39_data(
        str(dataset_path), num_samples
    )
    print(f"Loaded {len(all_y)} node-samples")
    print(f"Features: {feature_names}")
    print(f"Target: {target_name}")

    print("\nCreating correlation matrix plot...")
    corr_path = output_dir / "feature_correlation_matrix.png"
    corr_matrix = plot_correlation_matrix(
        all_x, all_y, feature_names, target_name, str(corr_path)
    )

    print("\nCorrelation Matrix:")
    print(corr_matrix.round(3))

    if scatter:
        print("\nCreating scatter plots...")
        scatter_path = output_dir / "feature_target_scatter.png"
        plot_pairwise_scatter(
            all_x, all_y, feature_names, target_name, str(scatter_path)
        )


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Plot IEEE39 feature correlations")
    parser.add_argument("--dataset-path", type=Path,
                        default=project_root / "data/ieee39_ac_phys_dataset/input_data.h5",
                        help="Path to input_data.h5")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory for plots (default: results/correlation_plots)")
    parser.add_argument("--num-samples", type=int, default=None,
                        help="Number of samples to load (default: all)")
    parser.add_argument("--scatter", action="store_true",
                        help="Also create scatter plots")

    args = parser.parse_args()

    run_feature_correlation_plots(
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        scatter=args.scatter,
    )

    print(f"\nAll plots saved to: {output_dir}")


if __name__ == '__main__':
    main()
