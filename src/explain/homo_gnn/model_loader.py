"""
Model loading utilities for GNN explanation functionality.
"""

import os
import json
from pathlib import Path
from typing import Tuple, Any, Optional

from src.train.homo_gnn.nn_trainable import NNTrainable


def load_model_for_explanation(checkpoint_path: str, config_path: Optional[str] = None) -> Tuple[NNTrainable, dict]:
    """Load a trained model for explanation.
    
    Args:
        checkpoint_path: Path to the model checkpoint directory
        config_path: Optional path to config file (if not provided, looks for config.json in checkpoint directory)
        
    Returns:
        Tuple of (trainable_gnn, model_config)
    """
    checkpoint_path = Path(checkpoint_path)
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_path}")
    
    # Load configuration
    if config_path is None:
        # First try to find config in the checkpoint directory
        config_path = checkpoint_path / "config.json"
        if not config_path.exists():
            # If not found, try to find it in best_model or last_model subdirectories
            best_model_config = checkpoint_path / "best_model" / "config.json"
            last_model_config = checkpoint_path / "last_model" / "config.json"
            
            if best_model_config.exists():
                config_path = best_model_config
            elif last_model_config.exists():
                config_path = last_model_config
            else:
                raise FileNotFoundError(f"Config file not found in {checkpoint_path} or its subdirectories")
    else:
        config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        model_config = json.load(f)

    # Fix dataset paths if they don't exist (e.g., model trained on different machine)
    project_root = Path(__file__).parent.parent.parent.parent

    def _resolve_path(config_key: str) -> None:
        original_path = model_config.get(config_key)
        if not original_path or os.path.exists(original_path):
            return
        for marker in ["/data/", "data/"]:
            if marker in original_path:
                relative_part = original_path.split(marker)[-1]
                local_path = project_root / "data" / relative_part
                if local_path.exists():
                    model_config[config_key] = str(local_path)
                    print(f"Dataset path resolved ({config_key}): {local_path}")
                    return
        # Fallback: match by directory name
        dataset_name = Path(original_path).name
        local_path = project_root / "data" / dataset_name
        if local_path.exists():
            model_config[config_key] = str(local_path)
            print(f"Dataset path resolved ({config_key}): {local_path}")

    _resolve_path("dataset::path")
    _resolve_path("dataset::ood_path")

    # Convert slice strings back to slice objects
    for slice_key in ["train_slice", "valid_slice", "test_slice"]:
        if slice_key in model_config and isinstance(model_config[slice_key], str):
            slice_str = model_config[slice_key]
            # Handle both "slice(1, 700, None)" and "1:700" formats
            if slice_str.startswith("slice("):
                # Extract the slice arguments from "slice(1, 700, None)"
                slice_args = slice_str[6:-1]  # Remove "slice(" and ")"
                args = [arg.strip() for arg in slice_args.split(",")]
                start = int(args[0]) if args[0] != "None" else None
                stop = int(args[1]) if args[1] != "None" else None
                step = int(args[2]) if len(args) > 2 and args[2] != "None" else None
                model_config[slice_key] = slice(start, stop, step)
            elif ":" in slice_str:
                # Handle "1:700" format
                parts = slice_str.split(":")
                start = int(parts[0]) if parts[0] else None
                stop = int(parts[1]) if parts[1] else None
                model_config[slice_key] = slice(start, stop)
    
    # Create trainable and load model
    trainable_gnn = NNTrainable(model_config, use_wandb=False, wandb_run=None, save_models=False)
    
    # Check if the checkpoint_path itself is already a model directory (contains checkpoint files)
    # Look for model.pt, model checkpoint files, or state dict files in the provided directory
    checkpoint_files = list(checkpoint_path.glob("*.pt")) + list(checkpoint_path.glob("*.pth"))
    state_dict_files = list(checkpoint_path.glob("*_state_dict"))
    
    if checkpoint_files or state_dict_files:
        # The provided path is already a model directory
        trainable_gnn.load_checkpoint(str(checkpoint_path))
        print(f"Loaded model from: {checkpoint_path}")
    else:
        # Look for best_model or last_model subdirectories
        best_model_dir = checkpoint_path / "best_model"
        last_model_dir = checkpoint_path / "last_model"
        
        if best_model_dir.exists():
            trainable_gnn.load_checkpoint(str(best_model_dir))
            print(f"Loaded best model from: {best_model_dir}")
        elif last_model_dir.exists():
            trainable_gnn.load_checkpoint(str(last_model_dir))
            print(f"Loaded last model from: {last_model_dir}")
        else:
            raise FileNotFoundError(f"No model found in checkpoint directory: {checkpoint_path}")
    
    return trainable_gnn, model_config


def validate_model_loaded(trainable_gnn: NNTrainable) -> bool:
    """Validate that the model was loaded successfully.
    
    Args:
        trainable_gnn: The loaded trainable object
        
    Returns:
        True if model is valid, False otherwise
    """
    try:
        model = trainable_gnn.NN.model
        test_set = trainable_gnn.test_set
        
        if model is None:
            print("Error: Model is None")
            return False
        
        if test_set is None or len(test_set) == 0:
            print("Error: Test set is empty or None")
            return False
        
        print(f"Model validation successful:")
        print(f"  - Model type: {type(model).__name__}")
        print(f"  - Test set size: {len(test_set)}")
        
        return True
        
    except Exception as e:
        print(f"Error validating model: {e}")
        return False