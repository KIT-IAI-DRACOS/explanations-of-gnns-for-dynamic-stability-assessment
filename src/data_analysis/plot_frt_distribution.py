#!/usr/bin/env python3
"""
Plot FRT probability distribution by node type (Fig 10).

Creates a 2x3 grid of histograms showing p_frt distribution for:
  Row 1: Load Nodes, Slack Nodes, All Inverter Nodes
  Row 2: Low Inertia Inverters (NF1), Medium Inertia (NF2), High Inertia (NF3)
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

import h5py
import numpy as np
import matplotlib.pyplot as plt
from src.plot_config import PlotConfig

# Normalized τ_P thresholds (Z-score over full dataset, from explanation_runner.py)
_NF1_VAL = -1.9885  # low inertia  (τ_P = 0.5 s)
_NF2_VAL = -0.6403  # medium inertia (τ_P = 1.0 s)
_NF3_VAL = 0.4383   # high inertia  (τ_P = 5.0 s)
_NF_TOL = 1e-3      # slightly looser than 1e-4 to tolerate minor float diffs


def _classify_nodes(features: np.ndarray):
    """Return boolean index arrays for each node category."""
    is_inverter = features[:, 0] == 1
    is_load = features[:, 1] == 1
    is_slack = features[:, 2] == 1
    nf = features[:, 5]
    nf1 = is_inverter & (np.abs(nf - _NF1_VAL) < _NF_TOL)
    nf2 = is_inverter & (np.abs(nf - _NF2_VAL) < _NF_TOL)
    nf3 = is_inverter & (np.abs(nf - _NF3_VAL) < _NF_TOL)
    return is_load, is_slack, is_inverter, nf1, nf2, nf3


def load_frt_data(file_path: str, num_samples: int | None = None):
    """Load p_frt values per node category from FRT-Stability HDF5 file."""
    buckets = {k: [] for k in ("load", "slack", "inverter", "nf1", "nf2", "nf3")}

    with h5py.File(file_path, "r") as f:
        keys = sorted([k for k in f.keys() if k.isdigit()], key=int)
        if num_samples:
            keys = keys[:num_samples]

        for k in keys:
            grp = f[k]
            features = grp["node_features"][:]
            targets = grp["targets"]["surv"][:]

            is_load, is_slack, is_inv, nf1, nf2, nf3 = _classify_nodes(features)

            buckets["load"].append(targets[is_load])
            buckets["slack"].append(targets[is_slack])
            buckets["inverter"].append(targets[is_inv])
            buckets["nf1"].append(targets[nf1])
            buckets["nf2"].append(targets[nf2])
            buckets["nf3"].append(targets[nf3])

    return {k: np.concatenate(v) for k, v in buckets.items()}


def plot_frt_distributions(buckets: dict, output_path: str | Path | None = None):
    """Create 2x3 histogram grid matching paper Fig 10."""
    PlotConfig.apply({"font.size": 11, "axes.labelsize": 11, "axes.titlesize": 12})

    bar_color = PlotConfig.get_color("blue")

    panels = [
        ("load",     "Load Nodes"),
        ("slack",    "Slack Nodes"),
        ("inverter", "Inverter Nodes"),
        ("nf1",      "Low Inertia Inverters"),
        ("nf2",      "Medium Inertia Inverters"),
        ("nf3",      "High Inertia Inverters"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))

    for ax, (key, title) in zip(axes.flat, panels):
        data = buckets[key]
        ax.hist(data, bins=50, color=bar_color, edgecolor="none")
        ax.set_title(title)
        ax.set_xlabel("FRT Probability")
        ax.set_ylabel("Frequency")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        print(f"  {title}: n={len(data):,}, mean={data.mean():.3f}, "
              f"std={data.std():.3f}, min={data.min():.3f}")

    plt.tight_layout()

    if output_path:
        PlotConfig.save_figure(output_path, dpi=300, formats=("png", "svg"))
    else:
        plt.show()

    plt.close()


def run_frt_distribution_plots(
    dataset_path: Path | None = None,
    output_dir: Path | None = None,
    num_samples: int | None = None,
) -> None:
    dataset_path = dataset_path or (project_root / "data/synthetic/input_data.h5")
    output_dir = output_dir or (project_root / "results/frt_distribution")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading FRT data from: {dataset_path}")
    buckets = load_frt_data(str(dataset_path), num_samples)

    print(f"Node counts: " + ", ".join(f"{k}={len(v):,}" for k, v in buckets.items()))

    print("\nCreating FRT distribution plot (Fig 10)...")
    out_path = output_dir / "frt_probability_distribution.png"
    plot_frt_distributions(buckets, out_path)
    print(f"\nSaved to: {output_dir}/")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Plot FRT probability distribution by node type (Fig 10)")
    parser.add_argument("--dataset-path", type=Path,
                        default=project_root / "data/synthetic/input_data.h5")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    args = parser.parse_args()

    run_frt_distribution_plots(
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
    )


if __name__ == "__main__":
    main()
