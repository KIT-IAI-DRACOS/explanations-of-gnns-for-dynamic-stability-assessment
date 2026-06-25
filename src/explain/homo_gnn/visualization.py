"""
Visualization utilities for GNN explanation functionality.
"""

import os
import re
from pathlib import Path
from typing import Dict, Any, Optional, List
import torch


def convert_node_types_to_symbols(sample_node_types: List[str]) -> Dict[str, List[int]]:
    """Convert list of node types to dictionary format expected by visualization functions."""
    node_symbols = {
        "load": [],
        "inverter": [],
        "slack": [],
        "low_inertia": [],
        "medium_inertia": [],
        "high_inertia": []
    }
    
    for idx, node_type in enumerate(sample_node_types):
        if node_type == "load":
            node_symbols["load"].append(idx)
        elif node_type == "slack":
            node_symbols["slack"].append(idx)
        elif node_type in ["inverter", "low_inertia", "medium_inertia", "high_inertia"]:
            node_symbols["inverter"].append(idx)
            if node_type in ["low_inertia", "medium_inertia", "high_inertia"]:
                node_symbols[node_type].append(idx)
    
    return node_symbols


def setup_visualization(explanation: Any, config: Any, sample: Any, 
                       sample_node_types: Any, algo_name: str, 
                       sample_idx: int, node_indices_to_explain: Optional[List[int]], 
                       output_dir: Path, model_config: dict) -> Dict[str, Any]:
    """Setup visualization for explanation results."""
    metrics = {}
    
    if config.visualize:
        try:
            viz_metrics = create_visualizations(explanation, config, sample, sample_node_types, 
                                             algo_name, sample_idx, node_indices_to_explain, 
                                             output_dir, model_config)
            metrics.update(viz_metrics)
        except Exception as e:
            print(f"Warning: Failed to create visualization: {e}")
    
    return metrics


def create_visualizations(explanation: Any, config: Any, sample: Any, 
                         sample_node_types: Any, algo_name: str, 
                         sample_idx: int, node_indices_to_explain: Optional[List[int]], 
                         output_dir: Path, model_config: dict) -> Dict[str, Any]:
    """Create visualizations for the explanation."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    model_id = extract_model_id(config.checkpoint_path)
    filename_components = generate_filename_components(
        model_id, algo_name, sample_idx, config, node_indices_to_explain
    )
    
    metrics = {
        "visualization_created": True,
        "algorithm": algo_name,
        "sample_index": sample_idx,
        "nodes_explained": len(node_indices_to_explain) if node_indices_to_explain else "all",
        "output_directory": str(output_dir),
        "files_created": []
    }
    
    plot_types = config.plot_types or ["aggregated_node_features", "node_feature_masks", "edge_feature_masks"]
    
    if (hasattr(explanation, 'node_mask') and explanation.node_mask is not None and 
        "aggregated_node_features" in plot_types):
        feature_files = create_node_features_importances_aggregated_plots(
            explanation, config, sample, sample_node_types, algo_name, sample_idx, 
            output_dir, filename_components, node_indices_to_explain, model_config
        )
        metrics["files_created"].extend(feature_files)
        
    if (hasattr(explanation, 'node_mask') and explanation.node_mask is not None and 
        "node_feature_masks" in plot_types):
        node_files = create_node_feature_masks_plots(
            explanation, config, sample, sample_node_types, algo_name, sample_idx, 
            output_dir, filename_components, node_indices_to_explain
        )
        metrics["files_created"].extend(node_files)
    
    if (hasattr(explanation, 'edge_mask') and explanation.edge_mask is not None and 
        "edge_feature_masks" in plot_types):
        edge_files = create_edge_feature_masks_plots(
            explanation, config, sample, sample_node_types, algo_name, sample_idx, 
            output_dir, filename_components, node_indices_to_explain
        )
        metrics["files_created"].extend(edge_files)
    
    print(f"Created visualizations for {algo_name} on sample {sample_idx}")
    print(f"Files saved to: {output_dir}")
    
    # Save explanation masks
    print(f"Saving explanation masks for {algo_name} on sample {sample_idx}...")
    masks_dir = output_dir / "masks" / algo_name / f"sample_{sample_idx}"
    masks_dir.mkdir(parents=True, exist_ok=True)
    
    if hasattr(explanation, 'node_mask') and explanation.node_mask is not None:
        node_mask_path = masks_dir / "node_mask.pt"
        torch.save(explanation.node_mask, node_mask_path)
        print(f"  Node mask saved to: {node_mask_path}")
        
        node_mask_csv_path = masks_dir / "node_mask.csv"
        import pandas as pd
        if explanation.node_mask.dim() == 2:
            df = pd.DataFrame(explanation.node_mask.detach().numpy())
            df.columns = [f"feature_{i}" for i in range(explanation.node_mask.size(1))]
            df.index = [f"node_{i}" for i in range(explanation.node_mask.size(0))]
        else:
            df = pd.DataFrame(explanation.node_mask.detach().numpy(), columns=['importance'])
            df.index = [f"node_{i}" for i in range(explanation.node_mask.size(0))]
        df.to_csv(node_mask_csv_path)
        print(f"  Node mask CSV saved to: {node_mask_csv_path}")
    
    if hasattr(explanation, 'edge_mask') and explanation.edge_mask is not None:
        edge_mask_path = masks_dir / "edge_mask.pt"
        torch.save(explanation.edge_mask, edge_mask_path)
        print(f"  Edge mask saved to: {edge_mask_path}")
        
        edge_mask_csv_path = masks_dir / "edge_feature_masks.csv"
        import pandas as pd
        df = pd.DataFrame({
            'edge_index': range(explanation.edge_mask.size(0)),
            'importance': explanation.edge_mask.detach().numpy()
        })
        df.to_csv(edge_mask_csv_path, index=False)
        print(f"  Edge mask CSV saved to: {edge_mask_csv_path}")
    
    if hasattr(explanation, 'edge_index') and explanation.edge_index is not None:
        edge_index_path = masks_dir / "edge_index.pt"
        torch.save(explanation.edge_index, edge_index_path)
        print(f"  Edge index saved to: {edge_index_path}")
        
        edge_index_csv_path = masks_dir / "edge_index.csv"
        import pandas as pd
        df = pd.DataFrame({
            'edge_index': range(explanation.edge_index.size(1)),
            'source_node': explanation.edge_index[0].numpy(),
            'target_node': explanation.edge_index[1].numpy()
        })
        df.to_csv(edge_index_csv_path, index=False)
        print(f"  Edge index CSV saved to: {edge_index_csv_path}")
    
    return metrics


def extract_model_id(checkpoint_path: str) -> str:
    """Extract a model ID from the checkpoint path."""
    path_parts = Path(checkpoint_path).parts
    if len(path_parts) > 0:
        model_id = path_parts[-1]
        model_id = re.sub(r'[^a-zA-Z0-9_-]', '_', model_id)
        return model_id
    return "unknown_model"


def generate_filename_components(model_id: str, algo_name: str, sample_idx: int, 
                               config: Any, node_indices_to_explain: Optional[List[int]]) -> Dict[str, str]:
    """Generate components for descriptive filenames."""
    components = {
        "model_id": model_id,
        "algorithm": algo_name,
        "sample": f"sample_{sample_idx}",
        "explanation_type": config.explanation_type,
        "node_mask": config.node_mask_type,
        "edge_mask": config.edge_mask_type or "none"
    }
    
    if config.node_selection_mode == "manual":
        if node_indices_to_explain:
            components["nodes"] = f"nodes_{'-'.join(map(str, node_indices_to_explain))}"
        else:
            components["nodes"] = "all_nodes"
    elif config.node_selection_mode == "by_node_type":
        node_types_str = '-'.join(config.node_types) if config.node_types else "all"
        components["nodes"] = f"types_{node_types_str}"
    elif config.node_selection_mode == "by_category":
        components["nodes"] = f"cat_{config.category}_{config.aggregation}"
    
    return components


def get_feature_names_from_config(model_config: dict, num_features: int = None) -> tuple:
    """Get node and edge feature names based on the model configuration.

    Args:
        model_config: Model configuration dictionary
        num_features: Actual number of node features (to detect dummy features)

    Returns:
        Tuple of (node_features_names, edge_features_names)
    """
    target = model_config.get("target", "surv")

    if target == "active-power":
        # Active power task has 3 node features and 2 edge features
        node_features_names = [
            "Reactive Power",
            "Voltage Magnitude",
            "Voltage Angle",
        ]
        edge_features_names = [
            "Conductance",
            "Susceptance",
        ]

        # If we have more features than expected, it's likely the dummy feature
        if num_features is not None and num_features > len(node_features_names):
            node_features_names = node_features_names + ["Dummy (Shuffled Reactive P.)"]

    else:  # frt task (or default)
        # FRT task has 9 node features and 5 edge features
        node_features_names = [
            "Is Inverter Node",
            "Is Load Node",
            "Is Slack Node",
            "Active Power",
            "Reactive Power",
            "NF Parameter",
            "Aggregated Conductance",
            "Aggregated Susceptance",
            "Aggregated Shunt Susceptance"
        ]
        edge_features_names = [
            "Conductance",
            "Susceptance",
            "Shunt Susceptance",
            "Active Power",
            "Reactive Power"
        ]

    return node_features_names, edge_features_names


def create_node_features_importances_aggregated_plots(explanation: Any, config: Any, sample: Any, 
                                                    sample_node_types: Any, algo_name: str, 
                                                    sample_idx: int, output_dir: Path, 
                                                    filename_components: Dict[str, str],
                                                    node_indices_to_explain: Optional[List[int]],
                                                    model_config: dict) -> List[str]:
    """Create and save aggregated node feature importance visualizations."""
    files_created = []
    
    try:
        feat_labels = None
        if hasattr(explanation, 'node_mask'):
            num_features = explanation.node_mask.size(-1) if explanation.node_mask.dim() > 1 else explanation.node_mask.size(0)

            # Get feature names with the correct number of features
            node_features_names, _ = get_feature_names_from_config(model_config, num_features)

            if len(node_features_names) < num_features:
                feat_labels = list(node_features_names) + [f"Feature_{i}" for i in range(len(node_features_names), num_features)]
            elif len(node_features_names) > num_features:
                feat_labels = node_features_names[:num_features]
            else:
                feat_labels = node_features_names
        else:
            node_features_names, _ = get_feature_names_from_config(model_config)
        
        base_filename = f"node_features_importances_aggregated_{filename_components['model_id']}_{filename_components['algorithm']}_{filename_components['sample']}_{filename_components['nodes']}"

        # Get model name from config for title
        model_name = model_config.get('model_name', None)
        target = model_config.get("target", "surv")
        dataset_label = "IEEE39-AC" if target == "active-power" else "FRT-Stability"
        if model_name:
            model_name = f"{dataset_label} - {model_name}"
        else:
            model_name = dataset_label

        xlim_posneg = None
        xlim_pos = None
        if target == "active-power":
            if node_indices_to_explain and len(node_indices_to_explain) == 1:
                xlim_posneg = (-0.1, 0.1)
                xlim_pos = (0, 0.1)
            else:
                xlim_posneg = (-5, 5)

        png_path = output_dir / f"{base_filename}.png"
        explanation.visualize_feature_importance(
            path=str(png_path),
            feat_labels=feat_labels,
            top_k=None,
            explainer_name=algo_name,
            model_name=model_name,
            xlim_posneg=xlim_posneg,
            xlim_pos=xlim_pos,
        )

        svg_path = output_dir / f"{base_filename}.svg"
        explanation.visualize_feature_importance(
            path=str(svg_path),
            feat_labels=feat_labels,
            top_k=None,
            explainer_name=algo_name,
            model_name=model_name,
            xlim_posneg=xlim_posneg,
            xlim_pos=xlim_pos,
        )
        
        if Path(png_path).exists():
            files_created.append(str(png_path))
        if Path(svg_path).exists():
            files_created.append(str(svg_path))
        
    except Exception as e:
        print(f"Warning: Could not create feature importance bar chart visualization: {e}")
    
    return files_created


def create_node_feature_masks_plots(explanation: Any, config: Any, sample: Any, 
                                   sample_node_types: Any, algo_name: str, 
                                   sample_idx: int, output_dir: Path, 
                                   filename_components: Dict[str, str],
                                   node_indices_to_explain: Optional[List[int]]) -> List[str]:
    """Create and save node feature mask visualizations."""
    files_created = []
    
    try:
        from src.dracos_visualization import plot_graph_with_node_features
        
        base_filename = f"node_feature_masks_{filename_components['model_id']}_{filename_components['algorithm']}_{filename_components['sample']}_{filename_components['nodes']}"
        
        if hasattr(explanation, 'node_mask') and explanation.node_mask is not None:
            png_path = output_dir / f"{base_filename}.png"
            plot_graph_with_node_features(
                edge_index=explanation.edge_index,
                node_features=explanation.node_mask,
                path=str(png_path),
                node_labels=None,
                node_frt=sample.y.tolist() if hasattr(sample, 'y') else None,
                node_symbols=convert_node_types_to_symbols(sample_node_types),
                explainer_name=algo_name,
                algorithm_name=algo_name
            )
            
            svg_path = output_dir / f"{base_filename}.svg"
            plot_graph_with_node_features(
                edge_index=explanation.edge_index,
                node_features=explanation.node_mask,
                path=str(svg_path),
                node_labels=None,
                node_frt=sample.y.tolist() if hasattr(sample, 'y') else None,
                node_symbols=convert_node_types_to_symbols(sample_node_types),
                explainer_name=algo_name,
                algorithm_name=algo_name
            )
            
            if Path(png_path).exists():
                files_created.append(str(png_path))
            if Path(svg_path).exists():
                files_created.append(str(svg_path))
        
    except Exception as e:
        print(f"ERROR: Could not create node feature mask visualization: {e}")
    
    return files_created


def create_edge_feature_masks_plots(explanation: Any, config: Any, sample: Any, 
                                   sample_node_types: Any, algo_name: str, 
                                   sample_idx: int, output_dir: Path, 
                                   filename_components: Dict[str, str],
                                   node_indices_to_explain: Optional[List[int]]) -> List[str]:
    """Create and save edge feature mask visualizations."""
    files_created = []
    
    try:
        from src.dracos_visualization import plot_graph_with_edge_weights

        base_filename = f"edge_feature_masks_{filename_components['model_id']}_{filename_components['algorithm']}_{filename_components['sample']}_{filename_components['nodes']}"
        
        png_path = output_dir / f"{base_filename}.png"
        plot_graph_with_edge_weights(
            edge_index=explanation.edge_index,
            edge_weight=explanation.edge_mask,
            path=str(png_path),
            node_labels=None,
            node_frt=sample.y.tolist() if hasattr(sample, 'y') else None,
            node_symbols=convert_node_types_to_symbols(sample_node_types),
            explainer_name=algo_name
        )
        
        svg_path = output_dir / f"{base_filename}.svg"
        plot_graph_with_edge_weights(
            edge_index=explanation.edge_index,
            edge_weight=explanation.edge_mask,
            path=str(svg_path),
            node_labels=None,
            node_frt=sample.y.tolist() if hasattr(sample, 'y') else None,
            node_symbols=convert_node_types_to_symbols(sample_node_types),
            explainer_name=algo_name
        )
        
        if Path(png_path).exists():
            files_created.append(str(png_path))
        if Path(svg_path).exists():
            files_created.append(str(svg_path))
        
    except Exception as e:
        print(f"Warning: Could not create edge feature mask visualization: {e}")
    
    return files_created
