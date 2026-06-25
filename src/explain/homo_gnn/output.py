"""
Output and result saving utilities for GNN explanation functionality.
"""

import os
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any


def setup_output_directory(config: Any) -> Path:
    """Setup output directory for explanation results.
    
    Args:
        config: Explanation configuration
        
    Returns:
        Path to the output directory
    """
    if config.output_dir:
        output_dir = Path(config.output_dir)
    else:
        # Always save explanations in results directory
        timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        output_dir = Path("results") / "explanations" / f"explanation_results_{timestamp}"
    
    # Create directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Output directory: {output_dir}")
    return output_dir


def save_results(results: Dict[str, Any], config: Any, output_dir: Path) -> None:
    """Save explanation results to files.
    
    Args:
        results: Dictionary containing explanation results
        config: Explanation configuration
        output_dir: Directory to save results
    """
    # Save main results
    results_path = output_dir / "explanation_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"Results saved to: {results_path}")
    
    # Save configuration
    config_path = output_dir / "explanation_config.json"
    config_dict = {
        "checkpoint_path": config.checkpoint_path,
        "config_path": config.config_path,
        "sample_index": config.sample_index,
        "sample_indices": config.sample_indices,
        "algorithms": config.algorithms,
        "explanation_type": config.explanation_type,
        "node_mask_type": config.node_mask_type,
        "edge_mask_type": config.edge_mask_type,
        "node_selection_mode": config.node_selection_mode,
        "node_indices": config.node_indices,
        "node_types": config.node_types,
        "category": config.category,
        "aggregation": config.aggregation,
        "visualize": config.visualize,
        "compute_metrics": config.compute_metrics,
        "regression_loss": config.regression_loss,
        "loss_threshold": config.loss_threshold,
        "mask_threshold": config.mask_threshold,


    }
    
    with open(config_path, 'w') as f:
        json.dump(config_dict, f, indent=2)
    
    print(f"Configuration saved to: {config_path}")


def print_summary(results: Dict[str, Any], output_dir: Path) -> None:
    """Print a summary of the explanation results.
    
    Args:
        results: Dictionary containing explanation results
        output_dir: Directory where results were saved
    """
    print("\n" + "="*60)
    print("EXPLANATION SUMMARY")
    print("="*60)
    
    total_algorithms = len(results)
    successful_algorithms = sum(1 for r in results.values() if "error" not in r)
    failed_algorithms = total_algorithms - successful_algorithms
    
    print(f"Total algorithms run: {total_algorithms}")
    print(f"Successful: {successful_algorithms}")
    print(f"Failed: {failed_algorithms}")
    print(f"Results saved to: {output_dir}")
    
    if successful_algorithms > 0:
        print("\nAlgorithm Results:")
        for algo_name, result in results.items():
            if "error" in result:
                print(f"  {algo_name}: ERROR - {result['error']}")
            else:
                execution_time = result.get("execution_time", "N/A")
                num_explanations = len(result.get("explanations", {}))
                print(f"  {algo_name}: {num_explanations} explanations in {execution_time:.4f}s")
    
    print("\n" + "="*60) 