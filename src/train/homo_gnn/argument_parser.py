"""
Command line argument parser for GNN training with Ray Tune hyperparameter optimization.
"""

import argparse


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for GNN training configuration."""
    parser = argparse.ArgumentParser(description="Configure and train GNN models (optionally with Ray).")
    
    # Basic training arguments
    parser.add_argument("--use-ray", action="store_true", help="Enable Ray for hyperparameter tuning.")
    parser.add_argument("--use-gpu", action="store_true", help="Use a GPU.")
    parser.add_argument("--file-name", type=str, default="", help="Name of the file to be loaded.")
    parser.add_argument("--target", type=str, default="surv",
                       choices=["surv", "active-power"],
                       help="Target for the model (surv or active-power).")
    parser.add_argument("--dataset", type=str, default="synthetic",
                       choices=["synthetic", "active-power"],
                       help="Dataset to use for training.")
    parser.add_argument("--model-name", type=str, default="GCN", help="Model name: DBGNN, TAG, GAT, GCN.")
    parser.add_argument("--model-type", type=str, default="gnn",
                       choices=["gnn"],
                       help="Model type: gnn (Graph Neural Networks).")

    
    # Training parameters
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--num-layers", type=int, default=None, help="Number of GNN layers (overrides config default).")
    
    # Wandb arguments
    parser.add_argument("--use-wandb", action="store_true", help="Enable Weights & Biases logging.")
    parser.add_argument("--wandb-project", type=str, default="gnn-training", help="Wandb project name.")
    parser.add_argument("--wandb-entity", type=str, default=None, help="Wandb entity/username.")
    parser.add_argument("--wandb-run-name", type=str, default=None, help="Custom run name for wandb.")
    
    # Model saving
    parser.add_argument("--save-models", action="store_true", help="Save model checkpoints (best and last models).")
    parser.add_argument("--save-best", action="store_true", help="Save only the best model checkpoint.")
    parser.add_argument("--save-last", action="store_true", help="Save only the last model checkpoint.")

    # Node type tracking
    parser.add_argument("--track-node-types", action="store_true",
                       help="Track and report separate R² scores for inverter, load, and slack nodes. "
                            "Default: True for 'surv' target, always False for 'active-power' target.")
    parser.add_argument("--no-track-node-types", action="store_true",
                       help="Disable node type tracking for 'surv' target (has no effect on 'active-power').")

    return parser.parse_args() 