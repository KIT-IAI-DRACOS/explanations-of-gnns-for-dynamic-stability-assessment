"""
Smart experiment organization utilities.

This module provides utilities for organizing experiments with:
- YAML + hashing for Ray experiments
- Full W&B integration for non-Ray experiments
"""

import os
import json
import yaml
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime


def generate_config_hash(config: Dict[str, Any]) -> str:
    """Generate a unique hash from the configuration dictionary."""
    # Create a sorted, serializable version of the config
    def make_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in sorted(obj.items())}
        elif isinstance(obj, list):
            return [make_serializable(item) for item in obj]
        elif isinstance(obj, tuple):
            return tuple(make_serializable(item) for item in obj)
        elif hasattr(obj, '__dict__'):
            return str(obj)
        else:
            return obj
    
    serializable_config = make_serializable(config)
    config_str = json.dumps(serializable_config, sort_keys=True, default=str)
    return hashlib.md5(config_str.encode()).hexdigest()[:12]


def save_config_yaml(config: Dict[str, Any], filepath: Path) -> None:
    """Save configuration as YAML file."""
    def make_yaml_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_yaml_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [make_yaml_serializable(item) for item in obj]
        elif isinstance(obj, tuple):
            return list(make_yaml_serializable(item) for item in obj)
        elif hasattr(obj, '__dict__'):
            return str(obj)
        else:
            return obj
    
    serializable_config = make_yaml_serializable(config)
    with open(filepath, 'w') as f:
        yaml.dump(serializable_config, f, default_flow_style=False, indent=2)


def create_experiment_directory(config: Dict[str, Any], base_path: Path, 
                              experiment_type: str = "ray",
                              dataset_name: str = None,
                              target: str = None) -> Path:
    """Create experiment directory with smart organization."""
    config_hash = generate_config_hash(config)
    
    if experiment_type == "ray":
        # For Ray experiments: save in models directory
        experiment_dir = base_path.parent / "models" / "ray_experiments" / f"model_{config_hash}"
        experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Save config as YAML
        config_path = experiment_dir / "config.yaml"
        save_config_yaml(config, config_path)
        
        print(f"Ray experiment directory created: {experiment_dir}")
        print(f"Config hash: {config_hash}")
        
    else:
        # For non-Ray experiments: structured by dataset/target/model/run
        dataset_name = dataset_name or config.get("dataset::name", "unknown")
        target = target or config.get("target", "unknown")
        model_name = config.get("model_name", "unknown")
        
        # Create structured path: wandb_experiments/dataset/target/homo_gnn_model/run_timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        experiment_dir = (base_path / "wandb_experiments" / dataset_name / target / 
                         f"homo_gnn_{model_name}" / f"run_{timestamp}")
        experiment_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"W&B experiment directory created: {experiment_dir}")
        print(f"Structure: {dataset_name}/{target}/homo_gnn_{model_name}/run_{timestamp}")
    
    return experiment_dir


def save_ray_experiment_results(results: list, checkpoint_path: Optional[Path], 
                               experiment_dir: Path) -> None:
    """Save Ray experiment results and checkpoint."""
    # Save results as CSV
    import csv
    results_path = experiment_dir / "results.csv"
    if results:
        with open(results_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            for result in results:
                writer.writerow(result)
    
    # Save checkpoint if provided
    if checkpoint_path and checkpoint_path.exists():
        checkpoint_dest = experiment_dir / "checkpoint.pt"
        import shutil
        shutil.copy2(checkpoint_path, checkpoint_dest)
        print(f"Checkpoint saved: {checkpoint_dest}")


def log_to_wandb_only(config: Dict[str, Any], results: list, 
                     wandb_run, save_models: bool = False,
                     training_metadata: Optional[Dict[str, Any]] = None) -> None:
    """Log everything to W&B for non-Ray experiments with comprehensive metadata."""
    if wandb_run is not None:
        try:
            import wandb
            
            # Log final metrics
            if results:
                final_metrics = results[-1]
                wandb.log(final_metrics, step=config.get("epochs", len(results)))
            
            # Log comprehensive training metadata for quick retraining
            if training_metadata:
                wandb.log({"training_metadata": training_metadata})
                
                # Create a retraining script with exact parameters
                retrain_script = generate_retrain_script(config, training_metadata)
                wandb.log({"retrain_script": wandb.Html(retrain_script)})
            
            # Log model if saved
            if save_models:
                # The model should be saved by the trainable class
                # W&B will automatically track files in the run directory
                pass
            
            wandb.finish()
            print("W&B logging completed with comprehensive metadata")
            
        except Exception as e:
            print(f"Warning: Failed to log to W&B: {e}")


def generate_retrain_script(config: Dict[str, Any], metadata: Dict[str, Any]) -> str:
    """Generate a retraining script with exact parameters."""
    script_lines = [
        "#!/usr/bin/env python3",
        '"""',
        "Auto-generated retraining script",
        f"Original experiment: {metadata.get('experiment_id', 'unknown')}",
        f"Best test r2: {metadata.get('best_test_r2', 'unknown')}",
        f"Training time: {metadata.get('training_time_human', 'unknown')}",
        '"""',
        "",
        "import subprocess",
        "import sys",
        "",
        "# Exact command to reproduce this experiment",
        f"cmd = [",
        "    'python', 'main.py',",
    ]
    
    # Add key parameters as command line arguments
    key_params = {
        'model_name': '--model-name',
        'hidden_channels': '--hidden-channels', 
        'num_layers': '--num-layers',
        'dropout_n': '--dropout-n',
        'dropout_e': '--dropout-e',
        'optim::LR': '--lr',
        'epochs': '--epochs',
        'train_set::batchsize': '--batch-size',

    }
    
    for param, arg_name in key_params.items():
        if param in config:
            value = config[param]
            if isinstance(value, (int, float, str)):
                script_lines.append(f"    '{arg_name}', '{value}',")
    
    script_lines.extend([
        "]",
        "",
        "# Add model saving if original had it",
        f"if {metadata.get('save_models', False)}:",
        "    cmd.extend(['--save-models'])",
        "",
        "# Execute the command",
        "print('Reproducing experiment with exact parameters...')",
        "print('Command:', ' '.join(cmd))",
        "subprocess.run(cmd)",
    ])
    
    return "\n".join(script_lines)


def create_comprehensive_metadata(config: Dict[str, Any], results: list, 
                                training_start_time: datetime,
                                training_end_time: datetime,
                                best_epoch: int,
                                best_test_r2: float,
                                save_models: bool,
                                experiment_id: str) -> Dict[str, Any]:
    """Create comprehensive metadata for experiment reproduction."""
    
    training_duration = training_end_time - training_start_time
    
    metadata = {
        # Experiment identification
        "experiment_id": experiment_id,
        "config_hash": generate_config_hash(config),
        "timestamp": training_start_time.isoformat(),
        
        # Training performance
        "best_test_r2": best_test_r2,
        "best_epoch": best_epoch,
        "final_test_r2": results[-1].get("test_r2", 0) if results else 0,
        "final_train_r2": results[-1].get("train_r2", 0) if results else 0,
        
        # Training efficiency
        "training_time_seconds": training_duration.total_seconds(),
        "training_time_human": str(training_duration),
        "epochs_trained": len(results),
        "total_epochs": config.get("epochs", 0),
        
        # Model saving
        "save_models": save_models,
        "models_saved": "best_model" if save_models else "none",
        
        # Key hyperparameters for quick reference
        "key_hyperparameters": {
            "model_name": config.get("model_name"),
            "hidden_channels": config.get("hidden_channels"),
            "num_layers": config.get("num_layers"),
            "dropout_n": config.get("dropout_n"),
            "dropout_e": config.get("dropout_e"),
            "learning_rate": config.get("optim::LR"),
            "batch_size": config.get("train_set::batchsize"),
            
        },
        
        # Training trajectory
        "training_trajectory": {
            "initial_test_r2": results[0].get("test_r2", 0) if results else 0,
            "final_test_r2": results[-1].get("test_r2", 0) if results else 0,
            "improvement": (results[-1].get("test_r2", 0) - results[0].get("test_r2", 0)) if results else 0,
            "convergence_epoch": _find_convergence_epoch(results),
        },
        
        # System information
        "system_info": {
            "cuda_available": config.get("cuda", False),
            "manual_seed": config.get("manual_seed"),
        }
    }
    
    return metadata


def _find_convergence_epoch(results: list, patience: int = 10, min_improvement: float = 0.001) -> int:
    """Find the epoch where the model converged (no significant improvement)."""
    if len(results) < patience:
        return len(results)
    
    test_r2_values = [r.get("test_r2", 0) for r in results]
    
    for i in range(patience, len(test_r2_values)):
        recent_values = test_r2_values[i-patience:i]
        if max(recent_values) - min(recent_values) < min_improvement:
            return i - patience
    
    return len(results)


def get_experiment_summary(experiments_dir: Path) -> Dict[str, Any]:
    """Generate a summary of all experiments."""
    summary = {
        "total_experiments": 0,
        "models": {},
        "best_performances": []
    }
    
    if not experiments_dir.exists():
        return summary
    
    for exp_dir in experiments_dir.iterdir():
        if exp_dir.is_dir() and exp_dir.name.startswith("model_"):
            summary["total_experiments"] += 1
            
            # Read config
            config_path = exp_dir / "config.yaml"
            if config_path.exists():
                with open(config_path, 'r') as f:
                    config = yaml.safe_load(f)
                
                model_name = config.get("model_name", "unknown")
                if model_name not in summary["models"]:
                    summary["models"][model_name] = 0
                summary["models"][model_name] += 1
            
            # Read results
            results_path = exp_dir / "results.csv"
            if results_path.exists():
                import pandas as pd
                try:
                    df = pd.read_csv(results_path)
                    if 'test_r2' in df.columns:
                        best_r2 = df['test_r2'].max()
                        best_epoch = df.loc[df['test_r2'].idxmax(), 'epoch'] if 'epoch' in df.columns else None
                        summary["best_performances"].append({
                            "experiment": exp_dir.name,
                            "model": model_name,
                            "best_r2": best_r2,
                            "best_epoch": best_epoch
                        })
                except Exception as e:
                    print(f"Warning: Could not read results from {results_path}: {e}")
    
    # Sort by performance
    summary["best_performances"].sort(key=lambda x: x["best_r2"], reverse=True)
    
    return summary