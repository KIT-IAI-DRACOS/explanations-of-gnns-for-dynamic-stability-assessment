#!/usr/bin/env python3
"""
Regular Training for GNN Models

This module handles standard training without Ray Tune for Graph Neural Networks.
"""

import os
import json
import csv
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

from .nn_trainable import NNTrainable
from .config_builder import make_serializable
from .experiment_organizer import (
    create_experiment_directory,
    log_to_wandb_only,
    create_comprehensive_metadata
)


def initialize_wandb(args, cfg: Dict[str, Any], result_path: Path = None):
    """Initialize Weights & Biases logging."""
    wandb_run = None
    if args.use_wandb:
        try:
            import wandb
            # Create run name if not provided
            if args.wandb_run_name is None:
                date_time_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
                args.wandb_run_name = f"{cfg['model_name']}_node_{args.file_name}_{date_time_str}"
            
            # Set custom wandb directory to results folder if provided
            if result_path:
                wandb_dir = result_path / "wandb"
                wandb_dir.mkdir(parents=True, exist_ok=True)
            
            # Initialize wandb
            wandb_run = wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                name=args.wandb_run_name,
                config=make_serializable(cfg),
                tags=[cfg['model_name'], 'node', args.target],
                notes=f"Model: {cfg['model_name']}, Task: node, Target: {args.target}",
                dir=str(wandb_dir) if result_path else None
            )
            print(f"Wandb initialized: {wandb_run.name}")
        except ImportError:
            print("Warning: wandb not installed. Install with 'pip install wandb' to enable logging.")
            args.use_wandb = False
        except Exception as e:
            print(f"Warning: Failed to initialize wandb: {e}")
            args.use_wandb = False
    
    return wandb_run


def compute_gnn_skill_scores(trainable, full_results) -> Dict[str, Any]:
    """
    Compute skill scores for the GNN model relative to a Linear Regression baseline.

    Trains an LR model on tabular node features extracted from the GNN data loaders,
    then computes SS = 1 - MSE_gnn / MSE_lr for all nodes, inverter, and load subsets.
    """
    import time
    import torch
    import numpy as np
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score, mean_squared_error

    def extract_tabular_data(loader):
        """Extract node features, targets, and GNN predictions from a PyG DataLoader."""
        all_x, all_y, all_preds = [], [], []
        trainable.NN.model.eval()
        with torch.no_grad():
            for data in loader:
                data = data.to(trainable.NN.device)
                output = torch.squeeze(
                    trainable.NN.model(data.x, data.edge_index, data.edge_attr, data.batch)
                )
                features = data.x
                labels = data.y
                if hasattr(data, 'mask'):
                    mask = data.mask
                    output, labels, features = output[mask], labels[mask], features[mask]
                all_x.append(features.cpu().numpy())
                all_y.append(labels.cpu().numpy())
                all_preds.append(output.cpu().numpy())
        return np.concatenate(all_x), np.concatenate(all_y), np.concatenate(all_preds)

    print("\nComputing skill scores (GNN vs Linear Regression baseline)...")

    # Extract tabular data and GNN predictions
    X_train, y_train, _ = extract_tabular_data(trainable.train_loader)
    X_test, y_test, gnn_preds = extract_tabular_data(trainable.test_loader)

    # Train LR baseline
    baseline_start = time.time()
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    baseline_duration = time.time() - baseline_start

    lr_preds = lr_model.predict(X_test)
    lr_train_preds = lr_model.predict(X_train)

    # Node type masks (binary indicators at columns 0, 1, 2)
    inverter_mask = X_test[:, 0] == 1
    load_mask = X_test[:, 1] == 1

    # Compute metrics per subset: (subset_name, mask_or_none)
    subsets = [
        ("test", None),
        ("inverter", inverter_mask),
        ("load", load_mask),
    ]

    baseline_perf = {
        "train_r2": float(r2_score(y_train, lr_train_preds)),
    }
    gnn_perf = {}
    skill_scores = {}

    # Use best-epoch results for GNN R² values already tracked
    best_result = max(full_results, key=lambda r: r.get("test_r2", float("-inf")))
    gnn_perf["train_r2"] = best_result.get("train_r2", 0)

    for name, mask in subsets:
        yt = y_test[mask] if mask is not None else y_test
        gp = gnn_preds[mask] if mask is not None else gnn_preds
        lp = lr_preds[mask] if mask is not None else lr_preds

        if len(yt) < 2:
            baseline_perf[f"{name}_r2"] = None
            gnn_perf[f"{name}_r2"] = None
            skill_scores[f"{name}_r2_skill"] = None
            continue

        lr_r2 = float(r2_score(yt, lp))
        gnn_r2 = float(r2_score(yt, gp))
        lr_mse = float(mean_squared_error(yt, lp))
        gnn_mse = float(mean_squared_error(yt, gp))

        baseline_perf[f"{name}_r2"] = lr_r2
        gnn_perf[f"{name}_r2"] = gnn_r2
        skill_scores[f"{name}_r2_skill"] = 1.0 - gnn_mse / lr_mse if lr_mse > 0 else None

    # Weighted R² (0.5 * inverter + 0.5 * load)
    inv_r2_b = baseline_perf.get("inverter_r2")
    load_r2_b = baseline_perf.get("load_r2")
    baseline_perf["weighted_r2"] = (
        0.5 * inv_r2_b + 0.5 * load_r2_b
        if inv_r2_b is not None and load_r2_b is not None else None
    )
    inv_r2_g = gnn_perf.get("inverter_r2")
    load_r2_g = gnn_perf.get("load_r2")
    gnn_perf["weighted_r2"] = (
        0.5 * inv_r2_g + 0.5 * load_r2_g
        if inv_r2_g is not None and load_r2_g is not None else None
    )
    # Weighted skill from inverter/load skill scores
    inv_skill = skill_scores.get("inverter_r2_skill")
    load_skill = skill_scores.get("load_r2_skill")
    skill_scores["weighted_r2_skill"] = (
        0.5 * inv_skill + 0.5 * load_skill
        if inv_skill is not None and load_skill is not None else None
    )

    # Also add train_r2_skill (not really meaningful but result_saver expects it)
    skill_scores["train_r2_skill"] = None

    # Slack (minimal data usually, but result_saver expects the keys)
    baseline_perf["slack_r2"] = None
    gnn_perf["slack_r2"] = None
    skill_scores["slack_r2_skill"] = None

    # Print summary
    print(f"  LR baseline trained in {baseline_duration:.2f}s")
    for name, _, in subsets:
        ss = skill_scores.get(f"{name}_r2_skill")
        lr_r2 = baseline_perf.get(f"{name}_r2")
        gnn_r2_val = gnn_perf.get(f"{name}_r2")
        if ss is not None:
            print(f"  {name:10s}  LR R²={lr_r2:.4f}  GNN R²={gnn_r2_val:.4f}  Skill={ss:.4f}")

    return {
        "skill_scores": skill_scores,
        "baseline_performance": baseline_perf,
        "gnn_performance": gnn_perf,
        "baseline_training_duration": baseline_duration,
    }


def run_regular_training(cfg: Dict[str, Any], result_path: Path, args) -> None:
    """Run regular training without Ray Tune."""
    # Initialize wandb if requested
    wandb_run = initialize_wandb(args, cfg, result_path)

    # Determine track_node_types setting
    # For surv: defaults to True unless --no-track-node-types is specified
    # For active-power: always False (command-line flags ignored)
    if args.target == "active-power":
        track_node_types_flag = False
    else:
        # For surv/other targets: True unless explicitly disabled
        track_node_types_flag = not args.no_track_node_types

    # Create trainable
    trainable = NNTrainable(
        cfg,
        use_wandb=args.use_wandb,
        wandb_run=wandb_run,
        save_models=args.save_models,
        save_best=args.save_best,
        save_last=args.save_last,
        track_node_types=track_node_types_flag
    )
    
    # Create structured experiment directory for W&B experiments
    experiment_dir = create_experiment_directory(
        cfg, 
        result_path, 
        experiment_type="wandb",
        dataset_name=args.dataset,
        target=args.target
    )
    
    # Track training start time
    training_start_time = datetime.now()
    
    # Run training
    full_results = trainable.train(num_epochs=cfg["epochs"], checkpoint_dir=experiment_dir)
    
    # Track training end time
    training_end_time = datetime.now()
    
    print("Finished training")

    skill_score_results = compute_gnn_skill_scores(trainable, full_results)

    # Create comprehensive metadata for quick retraining
    best_epoch = 0
    best_test_r2 = float("-inf")
    if full_results:
        best_idx = max(range(len(full_results)), key=lambda i: full_results[i].get("test_r2", float("-inf")))
        best_epoch = best_idx + 1
        best_test_r2 = full_results[best_idx].get("test_r2", 0)
    
    experiment_id = f"run_{training_start_time.strftime('%Y%m%d_%H%M%S')}"
    
    training_metadata = create_comprehensive_metadata(
        config=cfg,
        results=full_results,
        training_start_time=training_start_time,
        training_end_time=training_end_time,
        best_epoch=best_epoch,
        best_test_r2=best_test_r2,
        save_models=args.save_models or args.save_best or args.save_last,
        experiment_id=experiment_id
    )

    # Save results locally with comprehensive data including training duration and per-epoch progress
    from .result_saver import save_training_results_locally
    save_training_results_locally(
        cfg, 
        full_results, 
        skill_score_results, 
        training_metadata, 
        experiment_dir,
        training_start_time,
        training_end_time
    )
    
    # Log everything to W&B with comprehensive metadata
    log_to_wandb_only(cfg, full_results, wandb_run, args.save_models, training_metadata)

    # Return key metrics for multi-seed aggregation
    best_result = max(full_results, key=lambda r: r.get("test_r2", float("-inf"))) if full_results else {}
    return {
        "seed": cfg.get("manual_seed", 1),
        "best_test_r2": best_result.get("test_r2"),
        "best_test_inverter_r2": best_result.get("test_inverter_r2"),
        "best_test_load_r2": best_result.get("test_load_r2"),
        "best_test_weighted_r2": best_result.get("test_weighted_r2"),
        "best_test_mse": best_result.get("test_mse"),
        "skill_score_results": skill_score_results,
    }
