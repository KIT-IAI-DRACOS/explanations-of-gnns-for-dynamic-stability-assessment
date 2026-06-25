"""
Configuration builder for GNN training with various model types and task configurations.
"""

from pathlib import Path
from typing import Dict, Any


def make_serializable(data: Any) -> Any:
    """Convert data to JSON serializable format."""
    if isinstance(data, dict):
        return {key: make_serializable(value) for key, value in data.items()}
    elif isinstance(data, list):
        return [make_serializable(item) for item in data]
    elif isinstance(data, Path):
        return str(data)
    elif isinstance(data, slice):
        return {"start": data.start, "stop": data.stop, "step": data.step}
    else:
        return data


def build_base_config(args, regular_dataset_path: Path, dataset_ieee_path: Path,
                     result_path: Path) -> Dict[str, Any]:
    """Build the base configuration dictionary."""
    # Determine settings based on dataset/target
    if args.dataset == "active-power" or args.target == "active-power":
        num_node_features = 3
        # Add dummy feature if requested
        if hasattr(args, 'with_dummy') and args.with_dummy:
            num_node_features = 4  # Q, V, θ, + Shuffled Q (Dummy)
        num_edge_features = 2
    else: # Default (surv / synthetic)
        num_node_features = 9  # All node features
        num_edge_features = 5  # All edge features

    # --- Model Specific Hyperparameters (Ternary Logic) ---
    # GAT settings based on Ray Tune Optimization:
    # LR: 0.00078 | Heads: 6 | Dropout N: 0.2499 | Dropout E: 0.1349
    
    cfg = {
        "target": args.target,
        "dataset::path": regular_dataset_path,
        "dataset::ood_path": dataset_ieee_path,
        "result::path": result_path,
        "dataset::name": args.dataset,
        "input_features_edge_dim": num_edge_features,
        "output_features_node_dim": 1,
        "num_classes": 1,
        "pool": True,
        "task": "regression",
        "grid_type": getattr(args, 'grid_type', 'homo'),
        "task_type": "regression",
        "criterion": "MSELoss",
        "list_metrics": ["r2", "MAE", "MSE"],
        
        # Dynamic Learning Rate
        "optim::LR": 0.00078 if args.model_name == "GAT" else (0.00196 if args.model_name in ["GCN", "TAG"] else 1e-05),
        
        "epochs": getattr(args, 'epochs', 100),
        "train_slice": slice(1, 700),
        "valid_slice": slice(701, 850),
        "test_slice": slice(851, 1000),
        "train_set::batchsize": 128, 
        "test_set::batchsize": 500, 
        "valid_set::batchsize": 500, 
        "train_set::shuffle": True,
        "test_set::shuffle": False,
        "valid_set::shuffle": False,
        "model_name": args.model_name,
        "hidden_channels": 64,
        "TAG::K": 3,
        "linear_layer_after_conv": False,
        "ll_after_conv_dim": False,
        
        # Dynamic Heads (GAT uses 6, others 3)
        "heads": 6 if args.model_name == "GAT" else 4,
        
        "add_self_loops": True,
        "GAT::v2": True,
        "cuda": True,
        "manual_seed": getattr(args, 'seed', 1),
        "final_linear_layer": True,
        "final_sigmoid_layer": False,
        "dtype": "float32",
        
        # Dynamic Layers (Fixed inconsistency: DBGNN=2, GAT/GCN=3)
        "num_layers": args.num_layers if getattr(args, 'num_layers', None) is not None else 3,
        
        # Dynamic Activations
        "activation_name_n": "ELU" if args.model_name == "GAT" else ("LeakyReLU" if args.model_name in ["GCN", "TAG"] else "LeakyReLU"),
        "activation_name_e": "GELU" if args.model_name == "GAT" else "ReLU",
        
        # Dynamic Dropout
        "dropout_n": 0.2499 if args.model_name == "GAT" else (0.1276 if args.model_name in ["GCN", "TAG"] else 0.015),
        "dropout_e": 0.1349 if args.model_name == "GAT" else (0.1 if args.model_name in ["GCN", "TAG"] else 0.002),
        
        "DBGNN::dense_after_linDB": False,
        "DBGNN::in_channels_n": num_node_features,
        "DBGNN::out_channels_n": 1,
        "DBGNN::hidden_channels_n": 120,
        "DBGNN::in_channels_e": num_edge_features,
        "DBGNN::hidden_channels_e": 120,
        "DBGNN::num_steps": 30,
        "DBGNN::Δ": 1e-4,
        "DBGNN::scale_features": False,
        "skip_connection_n": True,
        "skip_connection_e": True,
        "optim::optimizer": "adamW",
        "optim::momentum": 0.9,
        
        # Dynamic Weight Decay
        "optim::weight_decay": 9.304067159511859e-08 if args.model_name == "GAT" else (1.2860325179658503e-07 if args.model_name in ["GCN", "TAG"] else 1E-7),
        
        # Dynamic Scheduler
        "optim::scheduler": "StepLR" if args.model_name in ["GAT", "GCN"] else ("OneCycleLR" if args.model_name == "DBGNN" else "ReduceLROnPlateau"),
        
        "optim::anneal_strategy": "cos",
        "optim::div_factor": 25,
        "optim::final_div_factor": 10000,
        "optim::max_LR": 0.01,
        "optim::ReducePlat_patience": 20,
        
        # Dynamic LR Reduce Factor
        "optim::LR_reduce_factor": 0.5945 if args.model_name == "GAT" else (0.5066 if args.model_name in ["GCN", "TAG"] else 0.7),
        
        # Dynamic Step Size
        "optim::stepLR_step_size": 20 if args.model_name == "GAT" else (40 if args.model_name in ["GCN", "TAG"] else 30),
        
        "search_alg": "Optuna",
        "gradient_clipping::grad_norm": True,
        "gradient_clipping::grad_norm::max_norm": 100,
        "gradient_clipping::grad_value": True,
        "gradient_clipping::grad_value::clip_value": 100,
        "eval::threshold": 0.1,
        "bias_zero": True,
        "gnn_task_type": "node",
        "input_features_node_dim": num_node_features,

        # Early stopping configuration
        "early_stopping_patience": 50,
        "min_improvement": 0.001,
        "performance_threshold": 0.65,
        "grace_period": 50,

        # Dummy feature flag for validation
        "with_dummy": getattr(args, 'with_dummy', False),
    }

    return cfg


def apply_task_specific_config(cfg: Dict[str, Any], task_type: str) -> Dict[str, Any]:
    """Apply task-specific configuration updates."""
    # Only support nodal tasks
    if task_type != "node":
        print(f"Warning: Task type '{task_type}' is not supported. Defaulting to 'node' task.")
        task_type = "node"
    
    task_configs = {
        "node": {
            "gnn_task_type": "node", 
            "pool": False
        }
    }
    
    cfg.update(task_configs[task_type])
    
    return cfg


def apply_grid_type_config(cfg: Dict[str, Any], grid_type: str) -> Dict[str, Any]:
    """Apply grid type specific configuration updates."""
    # Only support homogeneous graphs
    if grid_type != "homo":
        print(f"Warning: Grid type '{grid_type}' is not supported. Defaulting to 'homo'.")
        grid_type = "homo"
    
    return cfg


def build_config(args, regular_dataset_path: Path, dataset_ieee_path: Path, 
                result_path: Path) -> Dict[str, Any]:
    """Build complete configuration for training."""
    cfg = build_base_config(args, regular_dataset_path, dataset_ieee_path, result_path)
    cfg = apply_task_specific_config(cfg, "node")  # Always use nodal tasks
    
    # Apply grid type specific configuration
    grid_type = cfg.get("grid_type", "homo")
    cfg = apply_grid_type_config(cfg, grid_type)
    
    return cfg