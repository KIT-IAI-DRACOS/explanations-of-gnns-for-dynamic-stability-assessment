#!/usr/bin/env python3
"""
Model Evaluation Module

Evaluate trained GNN models from checkpoint directories (e.g., wandb_experiments).
"""

import json
from pathlib import Path
from datetime import datetime

from src.explain.homo_gnn.model_loader import load_model_for_explanation
from .eval import eval_model_regression_with_node_types


def evaluate_model(args):
    """Evaluate a trained model from a checkpoint path.

    Args:
        args: Command line arguments containing:
            - checkpoint_path: Path to model checkpoint directory
            - config_path: Optional path to config file
            - target: Target variable (surv or active-power)
    """
    if not args.checkpoint_path:
        print("ERROR: --checkpoint-path is required for evaluation")
        print("Example: python main.py --eval --model-type homo_gnn --checkpoint-path results/wandb_experiments/synthetic/surv/homo_gnn_DBGNN/run_20260114_204421")
        return

    checkpoint_path = Path(args.checkpoint_path)

    if not checkpoint_path.exists():
        print(f"ERROR: Checkpoint path does not exist: {checkpoint_path}")
        return

    print(f"\n{'='*80}")
    print(f"EVALUATING MODEL")
    print(f"{'='*80}")
    print(f"Checkpoint: {checkpoint_path}")
    print()

    # Load model
    try:
        print("Loading model...")
        trainable, config = load_model_for_explanation(
            str(checkpoint_path),
            args.config_path
        )
        print("Model loaded successfully!")
        print(f"Target: {config.get('target', 'unknown')}")
        print(f"Model: {config.get('model_name', 'unknown')}")
        print()
    except Exception as e:
        print(f"ERROR: Failed to load model: {e}")
        return

    # Determine if we should use node type tracking based on target
    target = config.get("target", "surv")
    use_node_type_tracking = (target != "active-power")

    print(f"{'='*80}")
    print(f"EVALUATION RESULTS")
    print(f"{'='*80}\n")

    # Evaluate on test set
    print("Evaluating on test set...")
    if use_node_type_tracking:
        test_results = eval_model_regression_with_node_types(
            trainable.NN,
            trainable.test_loader,
            trainable.gnn_task_type,
            verbose=True
        )

        print(f"\nTest Set Metrics:")
        print(f"  Overall Loss: {test_results['loss']:.6e}")
        print(f"  Overall R²: {test_results['overall_r2']:.6f}")
        print(f"  Overall MAE: {test_results['overall_mae']:.6f}")
        print(f"  Overall MSE: {test_results['overall_mse']:.6e}")
        print(f"\nNode Type Specific R²:")

        # Display node type R² with proper handling of None values
        inv_r2_str = f"{test_results['inverter_r2']:.6f}" if test_results['inverter_r2'] is not None else "N/A (need ≥2 samples)"
        load_r2_str = f"{test_results['load_r2']:.6f}" if test_results['load_r2'] is not None else "N/A (need ≥2 samples)"
        slack_r2_str = f"{test_results['slack_r2']:.6f}" if test_results['slack_r2'] is not None else "N/A (need ≥2 samples)"
        weighted_r2_str = f"{test_results['weighted_r2']:.6f}" if test_results['weighted_r2'] is not None else "N/A"

        print(f"  Inverter R²: {inv_r2_str}")
        print(f"  Load R²: {load_r2_str}")
        print(f"  Slack R²: {slack_r2_str}")
        print(f"  Weighted R² (0.5*Inv + 0.5*Load): {weighted_r2_str}")

        print(f"\nNode Type Specific Loss (MSE):")
        inv_loss_str = f"{test_results['loss_inverter']:.6e}" if test_results['loss_inverter'] is not None else "N/A"
        load_loss_str = f"{test_results['loss_load']:.6e}" if test_results['loss_load'] is not None else "N/A"
        slack_loss_str = f"{test_results['loss_slack']:.6e}" if test_results['loss_slack'] is not None else "N/A"

        print(f"  Inverter Loss: {inv_loss_str}")
        print(f"  Load Loss: {load_loss_str}")
        print(f"  Slack Loss: {slack_loss_str}")

        print(f"\nSpecial Node Loss Metrics:")
        least_stable_str = f"{test_results['loss_least_stable_load_node']:.6e}" if test_results['loss_least_stable_load_node'] is not None else "N/A"
        most_stable_str = f"{test_results['loss_most_stable_inverter_node']:.6e}" if test_results['loss_most_stable_inverter_node'] is not None else "N/A"

        print(f"  Loss (Least Stable Load Node): {least_stable_str}")
        print(f"  Loss (Most Stable Inverter Node): {most_stable_str}")

        # Print node counts
        if 'node_counts' in test_results:
            print(f"\nNode Type Distribution:")
            print(f"  Inverter nodes: {test_results['node_counts']['inverter']}")
            print(f"  Load nodes: {test_results['node_counts']['load']}")
            print(f"  Slack nodes: {test_results['node_counts']['slack']}")
    else:
        from .eval import eval_model_regression
        loss, r2, mae, mse = eval_model_regression(
            trainable.NN,
            trainable.test_loader,
            trainable.gnn_task_type
        )

        print(f"\nTest Set Metrics:")
        print(f"  Loss: {loss:.6e}")
        print(f"  R²: {r2:.6f}")
        print(f"  MAE: {mae:.6f}")
        print(f"  MSE: {mse:.6e}")

        test_results = {
            'loss': float(loss),
            'overall_r2': float(r2),
            'overall_mae': float(mae),
            'overall_mse': float(mse)
        }

    # Evaluate on validation set
    print(f"\n{'-'*80}")
    print("Evaluating on validation set...")
    if use_node_type_tracking:
        valid_results = eval_model_regression_with_node_types(
            trainable.NN,
            trainable.valid_loader,
            trainable.gnn_task_type,
            verbose=False
        )

        print(f"\nValidation Set Metrics:")
        print(f"  Overall Loss: {valid_results['loss']:.6e}")
        print(f"  Overall R²: {valid_results['overall_r2']:.6f}")
        weighted_str = f"{valid_results['weighted_r2']:.6f}" if valid_results['weighted_r2'] is not None else "N/A"
        print(f"  Weighted R²: {weighted_str}")
    else:
        from .eval import eval_model_regression
        loss, r2, mae, mse = eval_model_regression(
            trainable.NN,
            trainable.valid_loader,
            trainable.gnn_task_type
        )

        print(f"\nValidation Set Metrics:")
        print(f"  Loss: {loss:.6e}")
        print(f"  R²: {r2:.6f}")

    # Evaluate on training set
    print(f"\n{'-'*80}")
    print("Evaluating on training set...")
    if use_node_type_tracking:
        train_results = eval_model_regression_with_node_types(
            trainable.NN,
            trainable.train_loader,
            trainable.gnn_task_type,
            verbose=False
        )

        print(f"\nTraining Set Metrics:")
        print(f"  Overall Loss: {train_results['loss']:.6e}")
        print(f"  Overall R²: {train_results['overall_r2']:.6f}")
        weighted_str = f"{train_results['weighted_r2']:.6f}" if train_results['weighted_r2'] is not None else "N/A"
        print(f"  Weighted R²: {weighted_str}")
    else:
        from .eval import eval_model_regression
        loss, r2, mae, mse = eval_model_regression(
            trainable.NN,
            trainable.train_loader,
            trainable.gnn_task_type
        )

        print(f"\nTraining Set Metrics:")
        print(f"  Loss: {loss:.6e}")
        print(f"  R²: {r2:.6f}")

    # Save evaluation results
    eval_results_dir = checkpoint_path / "evaluation_results"
    eval_results_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    results_file = eval_results_dir / f"eval_results_{timestamp}.json"

    eval_data = {
        "evaluation_timestamp": timestamp,
        "checkpoint_path": str(checkpoint_path),
        "target": target,
        "model_name": config.get('model_name', 'unknown'),
        "test_results": test_results
    }

    with open(results_file, 'w') as f:
        json.dump(eval_data, f, indent=2)

    print(f"\n{'='*80}")
    print(f"Evaluation results saved to: {results_file}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    import sys
    print("This module should be called via main.py:")
    print("  python main.py --eval --model-type homo_gnn --checkpoint-path <path>")
    sys.exit(1)
