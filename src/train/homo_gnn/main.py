#!/usr/bin/env python3
"""
Homogeneous GNN Model Training

This module handles training of Graph Neural Networks (GNNs) for the FRT/SNBS dataset.
Supports models like DBGNN, GAT, TAG, GCN with Ray Tune hyperparameter optimization.
"""

import sys
from pathlib import Path

# Add the project root to the path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

# Import from local homo_gnn directory
from .config_builder import build_config
from .argument_parser import parse_args
from .regular_trainer import run_regular_training


def main(args=None):
    """Main entry point for homogeneous GNN model training."""
    print("=" * 60)
    print("HOMOGENEOUS GNN MODEL TRAINING")
    print("=" * 60)
    
    # Parse command line arguments if not provided
    if args is None:
        args = parse_args()
    
    # Add missing attributes if they don't exist (for compatibility with main.py args)
    if not hasattr(args, 'save_best'):
        args.save_best = False
    if not hasattr(args, 'save_last'):
        args.save_last = False
    if not hasattr(args, 'use_ray'):
        args.use_ray = False
    if not hasattr(args, 'use_wandb'):
        args.use_wandb = False
    
    # Add missing wandb attributes for compatibility
    if not hasattr(args, 'wandb_project'):
        args.wandb_project = 'gnn-training'
    if not hasattr(args, 'wandb_entity'):
        args.wandb_entity = None
    if not hasattr(args, 'wandb_run_name'):
        args.wandb_run_name = None
    if not hasattr(args, 'file_name'):
        args.file_name = 'main'

    # Override model type to ensure it's gnn
    args.model_type = 'gnn'
    
    # Setup paths
    script_dir = Path(__file__).parent.parent.parent.parent.absolute()
    regular_dataset_path = script_dir / "data/synthetic/"
    dataset_ieee_path = script_dir / "data/ieee/"
    result_path = script_dir / "results/"
    model_path = script_dir / "models/"
    tmp_dir = str(script_dir) + "/ray/"
    
    # Available synthetic datasets
    synthetic_datasets = {
        "synthetic": script_dir / "data/synthetic/",
        "active-power": script_dir / "data/ieee39_ac_phys_dataset/",

    }

    # Build configuration
    cfg = build_config(args, synthetic_datasets[args.dataset], dataset_ieee_path, model_path)
    # Run training based on mode
    if args.use_ray:
        run_ray_training(cfg, result_path, args, tmp_dir)
    else:
        run_standard_training(cfg, result_path, args)

    print("Homogeneous GNN training completed!")


def run_ray_training(cfg, result_path, args, tmp_dir):
    """Run training with Ray Tune hyperparameter optimization."""
    try:
        import ray
        from .ray_trainer import run_ray_optimization
        from .ray_setup import setup_ray_dashboard, validate_ray_requirements
        
        # Validate Ray requirements
        validate_ray_requirements()
        
        # Setup Ray dashboard
        setup_ray_dashboard(args, tmp_dir)
        
        print(f"Using Ray: {args.use_ray}")
        
        # Disable wandb when using Ray
        if args.use_wandb:
            print("Warning: wandb logging is disabled when using Ray. Ray provides its own experiment tracking.")
            args.use_wandb = False

        # Run Ray optimization
        run_ray_optimization(cfg, result_path, args)
        ray.shutdown()
        
    except ImportError as e:
        print("Ray is not installed or could not be imported. Error message:")
        print(str(e))
        raise RuntimeError("Ray is required for --use-ray but is not installed or failed to import.")
    except Exception as e:
        print("Ray failed to start or crashed. Error message:")
        print(str(e))
        raise RuntimeError("Ray failed, aborting as --use-ray was specified.")


def run_standard_training(cfg, result_path, args):
    """Run standard training without Ray Tune."""
    print("Running without Ray")
    print("Configuration:", cfg)

    # Determine model saving status
    if args.save_models:
        print("Model saving: Enabled (best and last models)")
    elif args.save_best and args.save_last:
        print("Model saving: Enabled (best and last models)")
    elif args.save_best:
        print("Model saving: Enabled (best model only)")
    elif args.save_last:
        print("Model saving: Enabled (last model only)")
    else:
        print("Model saving: Disabled")

    num_seeds = getattr(args, 'num_seeds', 1)
    start_seed = getattr(args, 'seed', 1)
    seeds = list(range(start_seed, start_seed + num_seeds))

    all_seed_results = []
    for s in seeds:
        print(f"\n{'#' * 60}")
        print(f"SEED {s} ({seeds.index(s) + 1}/{len(seeds)})")
        print(f"{'#' * 60}")
        cfg["manual_seed"] = s
        seed_result = run_regular_training(cfg, result_path, args)
        all_seed_results.append(seed_result)

    if len(seeds) > 1:
        _save_multi_seed_summary(all_seed_results, seeds, cfg, result_path, args)


def _save_multi_seed_summary(all_seed_results, seeds, cfg, result_path, args):
    """Aggregate and save mean ± std across seeds."""
    import json
    import numpy as np
    from datetime import datetime

    metric_keys = [
        "best_test_r2", "best_test_inverter_r2", "best_test_load_r2",
        "best_test_weighted_r2", "best_test_mse",
    ]
    # Also aggregate skill scores
    skill_keys = [
        "test_r2_skill", "inverter_r2_skill", "load_r2_skill", "weighted_r2_skill",
    ]

    summary = {}
    for key in metric_keys:
        values = [r[key] for r in all_seed_results if r.get(key) is not None]
        if values:
            summary[key] = {"mean": float(np.mean(values)), "std": float(np.std(values))}

    for key in skill_keys:
        values = [
            r["skill_score_results"]["skill_scores"][key]
            for r in all_seed_results
            if r.get("skill_score_results") and r["skill_score_results"]["skill_scores"].get(key) is not None
        ]
        if values:
            summary[f"skill_{key}"] = {"mean": float(np.mean(values)), "std": float(np.std(values))}

    output = {
        "seeds": seeds,
        "model_name": cfg.get("model_name", "unknown"),
        "dataset": cfg.get("dataset::name", "unknown"),
        "per_seed_results": all_seed_results,
        "summary": summary,
    }

    # Print summary
    print(f"\n{'=' * 60}")
    print(f"MULTI-SEED SUMMARY ({len(seeds)} seeds: {seeds})")
    print(f"{'=' * 60}")
    for key, stats in summary.items():
        print(f"  {key:35s}  {stats['mean']:.4f} ± {stats['std']:.4f}")

    # Save to results directory
    output_dir = result_path / "multi_seed_summaries"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_file = output_dir / f"gnn_multi_seed_summary_{timestamp}.json"

    # Convert numpy types for serialization
    from .result_saver import convert_numpy_types
    output = convert_numpy_types(output)

    with open(out_file, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"Multi-seed summary saved to: {out_file}")


if __name__ == '__main__':
    main()
