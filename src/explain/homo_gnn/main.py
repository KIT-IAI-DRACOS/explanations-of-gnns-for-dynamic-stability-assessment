#!/usr/bin/env python3
"""
Homogeneous GNN Model Explanation

This module handles explanation of Graph Neural Networks (GNNs) using various
explanation algorithms like Integrated Gradients, GNNExplainer.
"""

import sys
from pathlib import Path

# Add the project root to the path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

# Import from local homo_gnn directory
from .explanation_runner import run_explanations
from .output import setup_output_directory, save_results, print_summary
from .model_loader import load_model_for_explanation, validate_model_loaded
from .argument_parser import parse_explanation_args, validate_explanation_config, ExplanationConfig


def main(args=None):
    """Main entry point for homogeneous GNN model explanation."""
    print("=" * 60)
    print("HOMOGENEOUS GNN MODEL EXPLANATION")
    print("=" * 60)
    
    # Parse and validate arguments
    if args is None:
        config = parse_explanation_args()
    else:
        # Create config from CLI args - pass ALL relevant fields
        config = ExplanationConfig(
            checkpoint_path=args.checkpoint_path,
            config_path=args.config_path if hasattr(args, 'config_path') else None,
            sample_index=args.sample_index if hasattr(args, 'sample_index') else 0,
            sample_indices=args.sample_indices if hasattr(args, 'sample_indices') else None,
            node_indices=args.node_indices if hasattr(args, 'node_indices') else None,
            algorithms=args.algorithms if hasattr(args, 'algorithms') else None,
            plot_types=args.plot_types if hasattr(args, 'plot_types') else None,
            node_mask_type=args.node_mask_type if hasattr(args, 'node_mask_type') else 'attributes',
            edge_mask_type=args.edge_mask_type if hasattr(args, 'edge_mask_type') else None,
            node_selection_mode=args.node_selection_mode if hasattr(args, 'node_selection_mode') else 'manual',
            node_types=args.node_types if hasattr(args, 'node_types') else None,
            category=args.category if hasattr(args, 'category') else None,
            aggregation=args.aggregation if hasattr(args, 'aggregation') else 'Max',
            one_load_node=args.one_load_node if hasattr(args, 'one_load_node') else False,
            one_inverter_node=args.one_inverter_node if hasattr(args, 'one_inverter_node') else False,
            the_most_stable_inverter_node=args.the_most_stable_inverter_node if hasattr(args, 'the_most_stable_inverter_node') else False,
            the_most_unstable_load_node=args.the_most_unstable_load_node if hasattr(args, 'the_most_unstable_load_node') else False,
            use_ood_sample=args.use_ood_sample if hasattr(args, 'use_ood_sample') else False,
            output_dir=args.output_dir if hasattr(args, 'output_dir') else None,
            gnn_explainer_epochs=args.gnn_explainer_epochs if hasattr(args, 'gnn_explainer_epochs') else 50,
            gnn_explainer_lr=args.gnn_explainer_lr if hasattr(args, 'gnn_explainer_lr') else 0.001,
            with_dummy=args.with_dummy if hasattr(args, 'with_dummy') else False,
            shapley_n_samples=args.shapley_n_samples if hasattr(args, 'shapley_n_samples') else 25,
            shapley_perturbations_per_eval=args.shapley_perturbations_per_eval if hasattr(args, 'shapley_perturbations_per_eval') else 1,
        )
    
    if not validate_explanation_config(config):
        return
    
    # Setup output directory
    output_dir = setup_output_directory(config)
    
    try:
        # Load model
        print("Loading homogeneous GNN model...")
        trainable_gnn, model_config = load_model_for_explanation(config.checkpoint_path, config.config_path)
        
        # Validate model
        if not validate_model_loaded(trainable_gnn):
            print("Error: Model validation failed")
            return
        
        model = trainable_gnn.NN.model

        if config.use_ood_sample:
            ood_dataset = trainable_gnn.ood_dataset
            if ood_dataset is None or len(ood_dataset) == 0:
                print("Error: OOD dataset (IEEE96) is not available for this model.")
                return
            test_set = ood_dataset
            # Force sample index to 0 — there is only one OOD sample
            config.sample_index = 0
            config.sample_indices = None
            print(f"Using OOD sample (IEEE96). Dataset has {len(test_set)} sample(s).")
        else:
            test_set = trainable_gnn.test_set
            print(f"Model loaded successfully. Test set has {len(test_set)} samples.")

        # Apply dummy feature transformation if requested via CLI OR if model was trained with it
        should_add_dummy = config.with_dummy or model_config.get("with_dummy", False)

        if should_add_dummy:
            target = model_config.get("target", "surv")
            if target != "active-power":
                print("Warning: --with-dummy is only supported for active-power task. Ignoring.")
            else:
                # Check if already applied (during dataset loading from model config)
                expected_features = 4 if model_config.get("with_dummy", False) else 3
                current_features = test_set[0].x.shape[1]

                if current_features == expected_features:
                    print(f"Dummy feature already present (trained with --with-dummy). Feature dimension: {current_features}")
                elif current_features == 3 and config.with_dummy:
                    # CLI flag provided but model wasn't trained with dummy
                    print("Adding shuffled dummy feature to all test samples...")
                    from src.train.homo_gnn.data_transforms import add_shuffled_dummy_feature

                    # Apply transformation to all test samples
                    for idx in range(len(test_set)):
                        test_set.data[idx] = add_shuffled_dummy_feature(test_set.data[idx], feature_index=0)

                    print(f"Dummy feature added. New feature dimension: {test_set[0].x.shape[1]}")
                else:
                    print(f"Feature dimension: {current_features}")

        # Get algorithms for GNN models
        print("Initializing explanation algorithms for GNN models...")
        from src.dracos_explain.dracos_algorithm import get_algorithms

        # Prepare GNNExplainer parameters
        gnn_explainer_params = {
            'epochs': config.gnn_explainer_epochs,
            'lr': config.gnn_explainer_lr,
        }

        # Prepare ShapleyValueSampling parameters
        shapley_params = {
            'n_samples': config.shapley_n_samples,
            'perturbations_per_eval': config.shapley_perturbations_per_eval,
        }

        print(f"GNNExplainer parameters: {gnn_explainer_params}")

        algorithms = get_algorithms(gnn_explainer_params, shapley_params)
        
        # Run explanations
        print("Running explanations...")
        results = run_explanations(model, test_set, algorithms, config, output_dir, model_config)  # Pass model_config
        
        # Save results
        print("Saving results...")
        save_results(results, config, output_dir)
        
        # Print summary
        print_summary(results, output_dir)
        
    except Exception as e:
        print(f"Error during GNN explanation: {e}")
        raise


if __name__ == '__main__':
    main()
