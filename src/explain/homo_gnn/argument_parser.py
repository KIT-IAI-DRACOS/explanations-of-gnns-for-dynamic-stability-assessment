"""
Command line argument parser for GNN explanation functionality.
"""

import argparse
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class ExplanationConfig:
    """Configuration class for explanation parameters."""
    # Model and data
    checkpoint_path: str
    config_path: Optional[str] = None
    sample_index: int = 0
    sample_indices: Optional[str] = None
    one_load_node: bool = False
    one_inverter_node: bool = False
    the_most_stable_inverter_node: bool = False
    the_most_unstable_load_node: bool = False
    with_dummy: bool = False
    use_ood_sample: bool = False

    # Algorithm selection
    algorithms: List[str] = None
    
    # Explanation configuration
    # DISABLED: Phenomenon explanation needs to be revisited and updated
    explanation_type: str = "model"  # Only "model" supported, "phenomenon" temporarily disabled
    node_mask_type: str = "attributes"
    edge_mask_type: Optional[str] = None
    
    # Node selection
    node_selection_mode: str = "manual"
    node_indices: Optional[str] = None
    node_types: Optional[List[str]] = None
    category: Optional[str] = None
    aggregation: str = "Max"
    
    # Visualization and output
    visualize: bool = True
    plot_types: Optional[List[str]] = None
    output_dir: Optional[str] = None
    
    # Metrics and evaluation
    compute_metrics: bool = False
    regression_loss: str = "se"
    loss_threshold: Optional[float] = None
    mask_threshold: Optional[float] = None
    
    # GNNExplainer specific hyperparameters
    gnn_explainer_epochs: int = 50
    gnn_explainer_lr: float = 0.01

    # ShapleyValueSampling specific hyperparameters
    shapley_n_samples: int = 10
    shapley_perturbations_per_eval: int = 1

    def __post_init__(self):
        if self.algorithms is None:
            self.algorithms = ["IntegratedGradients"]


def parse_explanation_args() -> ExplanationConfig:
    """Parse command line arguments for explanation functionality."""
    parser = argparse.ArgumentParser(description="Run GNN explanations with command line interface.")
    
    # Model and data arguments
    parser.add_argument("--checkpoint-path", type=str, required=True, 
                       help="Path to the trained model checkpoint directory.")
    parser.add_argument("--config-path", type=str, 
                       help="Path to the model config JSON file. If not provided, will look for config.json in checkpoint directory.")
    parser.add_argument("--sample-index", type=int, default=0, 
                       help="Index of the sample from test set to explain.")
    parser.add_argument("--sample-indices", type=str, 
                       help="Comma-separated list of sample indices to explain (e.g., '0,1,2'). If not provided, will concatenate explanations for all samples.")
    parser.add_argument("--one-load-node", action="store_true", 
                       help="Focus explanation on one representative load node from the sample.")
    parser.add_argument("--one-inverter-node", action="store_true", 
                       help="Focus explanation on one representative inverter node from the sample.")
    parser.add_argument("--the-most-stable-inverter-node", action="store_true",
                       help="Focus explanation on the most stable inverter node from the sample.")
    parser.add_argument("--the-most-unstable-load-node", action="store_true",
                       help="Focus explanation on the most unstable load node from the sample.")
    parser.add_argument("--with-dummy", action="store_true",
                       help="Add shuffled dummy feature to test explanation robustness (active-power only).")
    parser.add_argument("--use-ood-sample", action="store_true",
                       help="Use the IEEE96 OOD sample instead of the test set.")

    # Algorithm selection
    parser.add_argument("--algorithms", type=str, nargs='+',
                       default=["IntegratedGradients"],
                       choices=["DummyExplainer", "GNNExplainer", "AttentionExplainer",
                               "IntegratedGradients", "Saliency", "Deconvolution", "GuidedBackprop",
                               "InputXGradient", "ShapleyValueSampling"],
                       help="Explanation algorithms to run.")
    
    # Explanation configuration
    # DISABLED: Phenomenon explanation needs to be revisited and updated
    parser.add_argument("--explanation-type", type=str, default="model", 
                       choices=["model"],  # "phenomenon" temporarily disabled
                       help="Type of explanation to compute. (Phenomenon explanation needs to be revisited)")
    parser.add_argument("--node-mask-type", type=str, default="attributes", 
                       choices=["attributes", "common_attributes", "object", "none"],
                       help="Type of mask to apply on nodes. Defaults to 'attributes' to generate aggregated feature importance plots.")
    parser.add_argument("--edge-mask-type", type=str, default=None, 
                       choices=["attributes", "common_attributes", "object", "none", None],
                       help="Type of mask to apply on edges. Set to None to skip edge explanation.")
    
    # Node selection
    parser.add_argument("--node-selection-mode", type=str, default="manual", 
                       choices=["manual", "by_node_type", "by_category"],
                       help="Mode for selecting nodes to explain.")
    parser.add_argument("--node-indices", type=str, 
                       help="Comma-separated list of node indices to explain (e.g., '0,1,2').")
    parser.add_argument("--node-types", type=str, nargs='+', 
                       choices=["all_nodes", "inverter", "load", "slack", "low_inertia", "medium_inertia", "high_inertia"],
                       help="Node types to explain (for by_node_type mode).")
    parser.add_argument("--category", type=str, 
                       choices=["all_nodes", "inverter", "load", "slack", "low_inertia", "medium_inertia", "high_inertia"],
                       help="Category to explain (for by_category mode).")
    parser.add_argument("--aggregation", type=str, default="Max", 
                       choices=["Min", "Max"],
                       help="Aggregation method for by_category mode.")
    
    # Visualization and output
    parser.add_argument("--visualize", action="store_true", default=True,
                       help="Enable visualization (always saves both PNG and SVG formats).")
    parser.add_argument("--plot-types", type=str, nargs='+', 
                       choices=["aggregated_node_features", "node_feature_masks", "edge_feature_masks"],
                       help="Types of plots to generate. If not specified, all three plots will be generated.")
    parser.add_argument("--output-dir", type=str, 
                       help="Directory to save results. If not provided, will create timestamped directory.")
    
    # Metrics and evaluation
    parser.add_argument("--compute-metrics", action="store_true", 
                       help="DISABLED: Compute fidelity and characterization metrics. (Metrics need to be updated and revisited)")
    parser.add_argument("--regression-loss", type=str, default="se", 
                       choices=["se", "ae", "interactive"],
                       help="Regression loss type for metrics computation.")
    parser.add_argument("--loss-threshold", type=float, 
                       help="Loss threshold for metrics computation.")
    parser.add_argument("--mask-threshold", type=float, 
                       help="Mask threshold for metrics computation.")
    
    # GNNExplainer specific hyperparameters
    parser.add_argument("--gnn-explainer-epochs", type=int, default=50,
                       help="Number of training epochs for GNNExplainer (default: 50).")
    parser.add_argument("--gnn-explainer-lr", type=float, default=0.01,
                       help="Learning rate for GNNExplainer optimizer (default: 0.01).")

    # ShapleyValueSampling specific hyperparameters
    parser.add_argument("--shapley-n-samples", type=int, default=10,
                       help="Number of feature permutations for ShapleyValueSampling (default: 10). Lower = faster.")
    parser.add_argument("--shapley-perturbations-per-eval", type=int, default=1,
                       help="Batch size for perturbations in ShapleyValueSampling (default: 1). Higher = faster but more memory.")

    args = parser.parse_args()
    
    # Convert to ExplanationConfig
    config = ExplanationConfig(
        checkpoint_path=args.checkpoint_path,
        config_path=args.config_path,
        sample_index=args.sample_index,
        sample_indices=args.sample_indices,
        one_load_node=args.one_load_node,
        one_inverter_node=args.one_inverter_node,
        the_most_stable_inverter_node=args.the_most_stable_inverter_node,
        the_most_unstable_load_node=args.the_most_unstable_load_node,
        with_dummy=args.with_dummy,
        use_ood_sample=args.use_ood_sample,
        algorithms=args.algorithms,
        explanation_type=args.explanation_type,
        node_mask_type=args.node_mask_type,
        edge_mask_type=args.edge_mask_type,
        node_selection_mode=args.node_selection_mode,
        node_indices=args.node_indices,
        node_types=args.node_types,
        category=args.category,
        aggregation=args.aggregation,
        visualize=args.visualize,
        plot_types=args.plot_types,
        output_dir=args.output_dir,
        compute_metrics=args.compute_metrics,
        regression_loss=args.regression_loss,
        loss_threshold=args.loss_threshold,
        mask_threshold=args.mask_threshold,
        gnn_explainer_epochs=args.gnn_explainer_epochs,
        gnn_explainer_lr=args.gnn_explainer_lr,
        shapley_n_samples=args.shapley_n_samples,
        shapley_perturbations_per_eval=args.shapley_perturbations_per_eval,
    )

    return config


def validate_explanation_config(config: ExplanationConfig) -> bool:
    """Validate explanation configuration parameters."""
    if config.node_selection_mode == "by_node_type" and not config.node_types:
        print("Error: --node-types must be specified when using --node-selection-mode by_node_type")
        return False
    
    if config.node_selection_mode == "by_category" and not config.category:
        print("Error: --category must be specified when using --node-selection-mode by_category")
        return False
    
    return True
