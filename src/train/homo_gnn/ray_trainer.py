#!/usr/bin/env python3
"""
Ray Tune Training for GNN Models

This module handles hyperparameter optimization using Ray Tune for Graph Neural Networks.
"""

import ray
from ray import tune
from ray.tune.schedulers import ASHAScheduler
from pathlib import Path
from typing import Dict, Any

from .ray_trainable import NN_tune_trainable, NaNStopper
from .ray_setup import setup_ray_dashboard, validate_ray_requirements


def run_ray_optimization(cfg: Dict[str, Any], result_path: Path, args) -> None:
    """
    Run Ray Tune hyperparameter optimization for GNN models.
    
    Args:
        cfg: Configuration object
        result_path: Path to save results
        args: Command line arguments
    """
    print("Running Ray Tune hyperparameter optimization...")
    print(f"Configuration: {cfg}")
    print(f"Results will be saved to: {result_path}")
    
    # Validate Ray requirements
    validate_ray_requirements()
    
    # Setup Ray dashboard
    tmp_dir = str(result_path) + "/ray"
    setup_ray_dashboard(args, tmp_dir)
    
    # Define model-specific search spaces
    if cfg["model_name"] == "GAT":
        search_space = {
            "optim::LR": tune.loguniform(1e-4, 1e-1),
            "hidden_channels": tune.choice([64, 128, 256, 304, 512]),
            "num_layers": tune.choice([2, 3]),
            "dropout_n": tune.uniform(0.0, 0.5),
            "dropout_e": tune.uniform(0.0, 0.3),
            "heads": tune.choice([2, 3, 4, 6, 8]),
            "activation_name_n": tune.choice(["ReLU", "ELU", "LeakyReLU", "GELU"]),
            "activation_name_e": tune.choice(["ReLU", "ELU", "LeakyReLU", "GELU"]),
            "optim::scheduler": tune.choice(["ReduceLROnPlateau", "OneCycleLR", "StepLR"]),
            "optim::weight_decay": tune.loguniform(1e-8, 1e-4),
            # StepLR parameters (used when scheduler is StepLR)
            "optim::stepLR_step_size": tune.choice([20, 30, 40, 50]),
            "optim::LR_reduce_factor": tune.uniform(0.1, 0.9),
        }
    elif cfg["model_name"] == "GCN":
        search_space = {
            "optim::LR": tune.loguniform(1e-4, 1e-1),
            "hidden_channels": tune.choice([64, 128, 256, 512]),
            "num_layers": tune.choice([2, 3]),
            "dropout_n": tune.uniform(0.0, 0.5),
            "activation_name_n": tune.choice(["ReLU", "ELU", "LeakyReLU", "GELU"]),
            "optim::scheduler": tune.choice(["ReduceLROnPlateau", "OneCycleLR", "StepLR"]),
            "optim::weight_decay": tune.loguniform(1e-8, 1e-4),
            # StepLR parameters (used when scheduler is StepLR)
            "optim::stepLR_step_size": tune.choice([20, 30, 40, 50]),
            "optim::LR_reduce_factor": tune.uniform(0.1, 0.9),
        }
    elif cfg["model_name"] == "DBGNN":
        search_space = {
            "optim::LR": tune.loguniform(1e-6, 1e-2),  # DBGNN often needs lower LRs
            "DBGNN::hidden_channels_n": tune.choice([64, 120, 256]),  # Removed 512 to reduce memory usage
            "DBGNN::hidden_channels_e": tune.choice([64, 120, 256]),  # Removed 512 to reduce memory usage
            "num_layers": tune.choice([2, 3]),
            "DBGNN::num_steps": tune.choice([10, 20, 30, 50]),
            "dropout_n": tune.uniform(0.0, 0.3),  # DBGNN usually needs lower dropout
            "dropout_e": tune.uniform(0.0, 0.2),
            "activation_name_n": tune.choice(["ReLU", "ELU", "LeakyReLU", "GELU"]),
            "activation_name_e": tune.choice(["ReLU", "ELU", "LeakyReLU", "GELU"]),
            "optim::scheduler": tune.choice(["ReduceLROnPlateau", "OneCycleLR"]),
            "optim::weight_decay": tune.loguniform(1e-8, 1e-4),
            "DBGNN::Δ": tune.loguniform(1e-6, 1e-2),
        }
    else:
        # Default search space
        search_space = {
            "optim::LR": tune.loguniform(1e-4, 1e-1),
            "hidden_channels": tune.choice([64, 128, 256]),
            "num_layers": tune.choice([2, 3, 4]),
            "dropout_n": tune.uniform(0.0, 0.5),
        }
    
    # Update search space with current config values as defaults
    for key, value in cfg.items():
        if key in search_space and isinstance(value, (int, float)):
            # Check if the search space value is a choice parameter by checking its type
            if hasattr(search_space[key], 'values'):
                # For choice parameters, ensure current value is included
                if value not in search_space[key].values:
                    search_space[key] = tune.choice([value] + list(search_space[key].values))
            else:
                # For other parameters, use current value as center
                if hasattr(search_space[key], 'lower') and hasattr(search_space[key], 'upper'):
                    # For loguniform and uniform, adjust range around current value
                    current_val = float(value)
                    if hasattr(search_space[key], 'base'):  # loguniform
                        search_space[key] = tune.loguniform(current_val * 0.1, current_val * 10)
                    else:  # uniform
                        search_space[key] = tune.uniform(max(0, current_val * 0.5), current_val * 2)
    
    # Create the full configuration that includes both the search space and the base config
    # This ensures that all necessary configuration keys are available to the trials
    full_config = cfg.copy()
    full_config.update(search_space)
    
    # Configure ASHA scheduler for early stopping
    scheduler = ASHAScheduler(
        metric="test_r2",  # Optimize for test R²
        mode="max",        # Maximize the metric
        max_t=500,         # Maximum epochs per trial
        grace_period=50,  # Run at least 100 epochs before considering stopping
        reduction_factor=2, # Keep top 50% of trials at each rung
        brackets=1         # Number of brackets (1 for simpler setup)
    )
    
    # Run Ray Tune optimization with ASHA scheduler
    analysis = tune.run(
        NN_tune_trainable,  # Use the actual trainable class
        config=full_config,  # Pass the full configuration
        num_samples=5,  # Reduced trials to prevent memory issues
        resources_per_trial={"cpu": 2, "gpu": 0.2 if args.use_gpu else 0},  # Increase resources to reduce parallelism
        storage_path=str(result_path),
        verbose=1,
        stop=NaNStopper(),  # Stop trials with NaN loss
        scheduler=scheduler,  # Use ASHA for early stopping
        checkpoint_at_end=True,  # Save checkpoints at the end of each trial
    )
    
    print("Ray Tune optimization completed!")
    print(f"Best config: {analysis.get_best_config(metric='test_r2', mode='max')}")
    
    # Save best trial results
    best_trial = analysis.get_best_trial(metric='test_r2', mode='max')
    if best_trial:
        print(f"Best trial: {best_trial.trial_id}")
        print(f"Best test R²: {best_trial.last_result.get('test_r2', 'N/A')}")
        print(f"Best config: {best_trial.config}")
    
    # Shutdown Ray
    ray.shutdown()
