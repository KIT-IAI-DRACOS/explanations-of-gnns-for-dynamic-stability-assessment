"""
Core explanation execution logic for GNN models.
"""

import time
import torch
from typing import Dict, Any, List, Optional
from pathlib import Path

from .argument_parser import ExplanationConfig
from .node_selection import parse_sample_indices, determine_node_indices_to_explain
from .visualization import setup_visualization


def extract_node_types_from_features(sample, model_config: dict = None) -> List[str]:
    """Extract node types from node features or return generic types for active-power."""
    try:
        # Check if this is an active-power model
        target = model_config.get("target", "surv") if model_config else "surv"

        if target == "active-power":
            # Active-power: ignore node types, return generic labels
            num_nodes = sample.x.shape[0]
            return ["node"] * num_nodes
        
        # FRT task: extract from binary indicators in features
        features = sample.x.cpu().numpy()
        
        if features.shape[1] < 3:
            return ["node"] * features.shape[0]
            
        is_inverter = features[:, 0]
        is_load = features[:, 1]
        is_slack = features[:, 2]
        
        node_types = []
        for i in range(len(features)):
            if is_inverter[i] == 1:
                if features.shape[1] > 5:
                    nf_val = features[i, 5]
                    if abs(nf_val - (-1.9885)) < 1e-6:
                        node_types.append("low_inertia")
                    elif abs(nf_val - (-0.6403)) < 1e-6:
                        node_types.append("medium_inertia")
                    elif abs(nf_val - 0.4383) < 1e-6:
                        node_types.append("high_inertia")
                    else:
                        node_types.append("inverter")
                else:
                    node_types.append("inverter")
            elif is_load[i] == 1:
                node_types.append("load")
            elif is_slack[i] == 1:
                node_types.append("slack")
            else:
                node_types.append("unknown")
        
        return node_types
    except Exception as e:
        print(f"Warning: Could not extract node types: {e}")
        return ["node"] * sample.x.shape[0]


def run_explanations(model: Any, test_set: Any, algorithms: Dict[str, Any], 
                    config: ExplanationConfig, output_dir: Path,
                    model_config: dict) -> Dict[str, Any]:
    """Run explanations for the specified algorithms and samples."""
    from src.dracos_explain import Explainer, ModelConfig
    
    if config.sample_indices:
        sample_indices = parse_sample_indices(config.sample_indices)
    else:
        sample_indices = [config.sample_index]
    
    selected_algorithms = {name: algo for name, algo in algorithms.items() if name in config.algorithms}
    
    node_mask_type = None if config.node_mask_type == "none" else config.node_mask_type
    edge_mask_type = None if config.edge_mask_type == "none" else config.edge_mask_type
    
    results = {}
    
    for algo_name, algorithm in selected_algorithms.items():
        start_time = time.time()
        print(f"Running {algo_name}...")
        
        try:
            explainer = create_explainer(model, algorithm, config, node_mask_type, edge_mask_type)
        except Exception as e:
            results[algo_name] = {"error": str(e)}
            continue
        
        explanations = {}
        for idx in sample_indices:
            try:
                sample = test_set[idx]
                sample_node_types = extract_node_types_from_features(sample, model_config)  # Pass model_config
                
                explanation_result = run_single_explanation(
                    explainer, algorithm, sample, sample_node_types, 
                    config, idx, test_set, output_dir, model_config
                )
                
                if explanation_result:
                    explanations[idx] = explanation_result
                    
            except Exception as e:
                print(f"Error explaining sample {idx}: {e}")
                continue
        
        elapsed_time = time.time() - start_time
        results[algo_name] = {
            "execution_time": elapsed_time,
            "explanations": explanations
        }
        print(f"Completed {algo_name} in {elapsed_time:.4f}s")
    
    return results


def get_algorithm_name(algorithm: Any) -> str:
    """Get the proper name of the algorithm."""
    if hasattr(algorithm, '__class__') and algorithm.__class__.__name__ == 'CaptumExplainer':
        if hasattr(algorithm, 'attribution_method_class'):
            return algorithm.attribution_method_class.__name__
    return algorithm.__class__.__name__


def create_explainer(model: Any, algorithm: Any, config: ExplanationConfig, 
                    node_mask_type: Optional[str], edge_mask_type: Optional[str]) -> Any:
    """Create an explainer instance."""
    from src.dracos_explain import Explainer, ModelConfig
    
    model_cpu = model.cpu()
    model_cpu.eval()
    
    for param in model_cpu.parameters():
        param.requires_grad = False
    
    return Explainer(
        model=model_cpu,
        algorithm=algorithm,
        explanation_type=config.explanation_type,
        model_config=ModelConfig(
            mode="regression",
            task_level="node",
            return_type="raw"
        ),
        node_mask_type=node_mask_type,
        edge_mask_type=edge_mask_type,
    )


def run_single_explanation(explainer: Any, algorithm: Any, sample: Any, 
                          sample_node_types: Any, config: ExplanationConfig, 
                          idx: int, test_set: Any, output_dir: Path,
                          model_config: dict) -> Optional[Dict[str, Any]]:
    """Run explanation for a single sample."""
    
    x = sample.x.cpu().detach().requires_grad_(True)
    edge_index = sample.edge_index.cpu()
    
    kwargs = {"x": x, "edge_index": edge_index}
    
    if hasattr(sample, 'edge_attr') and sample.edge_attr is not None:
        kwargs["edge_attr"] = sample.edge_attr.cpu().detach().requires_grad_(True)
    
    node_indices_to_explain = determine_node_indices_to_explain(config, test_set, idx)
    
    # DEBUG: Print what we're explaining
    print(f"  Sample {idx}: Total nodes = {x.shape[0]}")
    if node_indices_to_explain is not None:
        print(f"  Explaining specific nodes: {node_indices_to_explain}")
        kwargs["index"] = torch.tensor(node_indices_to_explain, device='cpu')
    else:
        print(f"  Explaining ALL nodes (index not set)")
    
    # Get algorithm name for conditional logic
    algo_name = get_algorithm_name(explainer.algorithm)
    print(f"  Algorithm: {algo_name}")
    
    try:
        explanation = explainer(**kwargs)
        
        # DEBUG: Check what was actually explained
        if hasattr(explanation, 'node_mask'):
            print(f"  Result: node_mask shape = {explanation.node_mask.shape}")
            print(f"  Result: node_mask non-zero nodes = {(explanation.node_mask.abs().sum(dim=-1) > 0).sum().item()}")
        
    except Exception as e:
        print(f"Explainer failed: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    explanation_subgraph = explanation.get_explanation_subgraph()
    complement_subgraph = explanation.get_complement_subgraph()
    
    metrics = {}
    try:
        viz_metrics = setup_visualization(
            explanation, config, sample, sample_node_types, 
            algo_name, idx, node_indices_to_explain, 
            output_dir, model_config
        )
        metrics.update(viz_metrics)
    except Exception as e:
        print(f"Visualization failed: {e}")
    
    return {
        "sample": sample,
        "node_types": sample_node_types,
        "explanation_subgraph": explanation_subgraph,
        "complement_subgraph": complement_subgraph,
        "metrics": metrics,
    }