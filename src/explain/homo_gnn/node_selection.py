"""
Node selection utilities for GNN explanation functionality.
"""

from typing import List, Optional, Any


def parse_sample_indices(sample_indices_str: str) -> List[int]:
    """Parse comma-separated sample indices string into a list of integers.
    
    Args:
        sample_indices_str: Comma-separated string of indices (e.g., "0,1,2")
        
    Returns:
        List of integer indices
    """
    if not sample_indices_str:
        return []
    
    try:
        return [int(idx.strip()) for idx in sample_indices_str.split(',')]
    except ValueError as e:
        raise ValueError(f"Invalid sample indices format: {sample_indices_str}. Error: {e}")


def parse_node_indices(node_indices_str: str) -> List[int]:
    """Parse comma-separated node indices string into a list of integers.
    
    Args:
        node_indices_str: Comma-separated string of indices (e.g., "0,1,2")
        
    Returns:
        List of integer indices
    """
    if not node_indices_str:
        return []
    
    try:
        return [int(idx.strip()) for idx in node_indices_str.split(',')]
    except ValueError as e:
        raise ValueError(f"Invalid node indices format: {node_indices_str}. Error: {e}")


def determine_node_indices_to_explain(config: Any, test_set: Any, sample_idx: int) -> Optional[List[int]]:
    """Determine which nodes to explain based on the configuration.
    
    Args:
        config: Explanation configuration
        test_set: Test dataset
        sample_idx: Index of the sample being explained
        
    Returns:
        List of node indices to explain, or None if all nodes should be explained
    """
    # Handle new specific node type options first
    if hasattr(config, 'one_load_node') and config.one_load_node:
        return select_one_node_by_type(test_set, sample_idx, "load")
    
    if hasattr(config, 'one_inverter_node') and config.one_inverter_node:
        return select_one_node_by_type(test_set, sample_idx, "inverter")
    
    if config.node_selection_mode == "manual":
        if config.node_indices:
            return parse_node_indices(config.node_indices)
        else:
            return None  # Explain all nodes
    
    elif config.node_selection_mode == "by_node_type":
        if not config.node_types:
            print("Warning: No node types specified for by_node_type mode. Explaining all nodes.")
            return None
        
        return select_nodes_by_type(test_set, sample_idx, config.node_types)
    
    elif config.node_selection_mode == "by_category":
        if not config.category:
            print("Warning: No category specified for by_category mode. Explaining all nodes.")
            return None
        
        return select_nodes_by_category(test_set, sample_idx, config.category, config.aggregation)
    
    else:
        print(f"Warning: Unknown node selection mode '{config.node_selection_mode}'. Explaining all nodes.")
        return None


def select_nodes_by_type(test_set: Any, sample_idx: int, node_types: List[str]) -> List[int]:
    """Select nodes based on their types.

    Args:
        test_set: Test dataset
        sample_idx: Index of the sample
        node_types: List of node types to select

    Returns:
        List of node indices matching the specified types
    """
    try:
        # Import here to avoid circular dependency
        from .explanation_runner import extract_node_types_from_features

        # Get the sample and extract node types from features
        sample = test_set[sample_idx]
        sample_node_types = extract_node_types_from_features(sample, None)

        selected_indices = []

        for idx, node_type in enumerate(sample_node_types):
            if node_type in node_types or "all_nodes" in node_types:
                selected_indices.append(idx)

        print(f"Selected {len(selected_indices)} nodes of types {node_types} from {len(sample_node_types)} total nodes")
        return selected_indices

    except Exception as e:
        print(f"Error selecting nodes by type: {e}")
        import traceback
        traceback.print_exc()
        return []


def select_one_node_by_type(test_set: Any, sample_idx: int, node_type: str) -> List[int]:
    """Select one representative node of the specified type.
    
    Args:
        test_set: Test dataset
        sample_idx: Index of the sample
        node_type: Type of node to select ("load" or "inverter")
        
    Returns:
        List containing one node index of the specified type
    """
    try:
        # Get the sample and extract node types from features
        sample = test_set[sample_idx]
        features = sample.x.cpu().numpy()
        
        # Extract binary indicators for node types
        is_inverter = features[:, 0]  # Is Inverter Node
        is_load = features[:, 1]      # Is Load Node
        
        if node_type == "load":
            # Find all load nodes and select the first one
            load_indices = [i for i, is_load_val in enumerate(is_load) if is_load_val == 1]
            if load_indices:
                print(f"Selected load node {load_indices[0]} from {len(load_indices)} available load nodes")
                return [load_indices[0]]
        elif node_type == "inverter":
            # Find all inverter nodes and select the first one
            inverter_indices = [i for i, is_inv_val in enumerate(is_inverter) if is_inv_val == 1]
            if inverter_indices:
                print(f"Selected inverter node {inverter_indices[0]} from {len(inverter_indices)} available inverter nodes")
                return [inverter_indices[0]]
        
        print(f"Warning: No {node_type} nodes found in sample {sample_idx}")
        return []
        
    except Exception as e:
        print(f"Error selecting {node_type} node: {e}")
        return []


def select_nodes_by_category(test_set: Any, sample_idx: int, category: str, aggregation: str) -> List[int]:
    """Select nodes based on category and aggregation method.

    Args:
        test_set: Test dataset
        sample_idx: Index of the sample
        category: Category to select
        aggregation: Aggregation method ("Min" or "Max")

    Returns:
        List of node indices for the selected category
    """
    try:
        # Import here to avoid circular dependency
        from .explanation_runner import extract_node_types_from_features

        # Get the sample and extract node types from features
        sample = test_set[sample_idx]
        sample_node_types = extract_node_types_from_features(sample, None)

        selected_indices = []

        # Find nodes matching the category
        for idx, node_type in enumerate(sample_node_types):
            if node_type == category or category == "all_nodes":
                selected_indices.append(idx)

        # Apply aggregation if needed
        if aggregation == "Min" and selected_indices:
            # Select the node with minimum index
            print(f"Selected 1 node (Min) from {len(selected_indices)} nodes in category {category}")
            return [min(selected_indices)]
        elif aggregation == "Max" and selected_indices:
            # Select the node with maximum index
            print(f"Selected 1 node (Max) from {len(selected_indices)} nodes in category {category}")
            return [max(selected_indices)]
        else:
            print(f"Selected {len(selected_indices)} nodes in category {category}")
            return selected_indices

    except Exception as e:
        print(f"Error selecting nodes by category: {e}")
        import traceback
        traceback.print_exc()
        return [] 
    
    """
Node selection utilities for GNN explanation functionality.
"""

from typing import List, Optional, Any


def parse_sample_indices(sample_indices_str: str) -> List[int]:
    """Parse comma-separated sample indices string into a list of integers.
    
    Args:
        sample_indices_str: Comma-separated string of indices (e.g., "0,1,2")
        
    Returns:
        List of integer indices
    """
    if not sample_indices_str:
        return []
    
    try:
        return [int(idx.strip()) for idx in sample_indices_str.split(',')]
    except ValueError as e:
        raise ValueError(f"Invalid sample indices format: {sample_indices_str}. Error: {e}")


def parse_node_indices(node_indices_str: str) -> List[int]:
    """Parse comma-separated node indices string into a list of integers.
    
    Args:
        node_indices_str: Comma-separated string of indices (e.g., "0,1,2")
        
    Returns:
        List of integer indices
    """
    if not node_indices_str:
        return []
    
    try:
        return [int(idx.strip()) for idx in node_indices_str.split(',')]
    except ValueError as e:
        raise ValueError(f"Invalid node indices format: {node_indices_str}. Error: {e}")


def determine_node_indices_to_explain(config: Any, test_set: Any, sample_idx: int) -> Optional[List[int]]:
    """Determine which nodes to explain based on the configuration.
    
    Args:
        config: Explanation configuration
        test_set: Test dataset
        sample_idx: Index of the sample being explained
        
    Returns:
        List of node indices to explain, or None if all nodes should be explained
    """
    # Handle new specific node type options first
    if hasattr(config, 'one_load_node') and config.one_load_node:
        return select_one_node_by_type(test_set, sample_idx, "load")
    
    if hasattr(config, 'one_inverter_node') and config.one_inverter_node:
        return select_one_node_by_type(test_set, sample_idx, "inverter")
    
    if hasattr(config, 'the_most_stable_inverter_node') and config.the_most_stable_inverter_node:
        return select_extreme_stability_nodes(test_set, sample_idx)[:1]  # Return only the most stable inverter
    
    if hasattr(config, 'the_most_unstable_load_node') and config.the_most_unstable_load_node:
        return select_extreme_stability_nodes(test_set, sample_idx)[1:]  # Return only the most unstable load
    
    if config.node_selection_mode == "manual":
        if config.node_indices:
            return parse_node_indices(config.node_indices)
        else:
            return None  # Explain all nodes
    
    elif config.node_selection_mode == "by_node_type":
        if not config.node_types:
            print("Warning: No node types specified for by_node_type mode. Explaining all nodes.")
            return None
        
        return select_nodes_by_type(test_set, sample_idx, config.node_types)
    
    elif config.node_selection_mode == "by_category":
        if not config.category:
            print("Warning: No category specified for by_category mode. Explaining all nodes.")
            return None
        
        return select_nodes_by_category(test_set, sample_idx, config.category, config.aggregation)
    
    else:
        print(f"Warning: Unknown node selection mode '{config.node_selection_mode}'. Explaining all nodes.")
        return None


def select_nodes_by_type(test_set: Any, sample_idx: int, node_types: List[str]) -> List[int]:
    """Select nodes based on their types.

    Args:
        test_set: Test dataset
        sample_idx: Index of the sample
        node_types: List of node types to select

    Returns:
        List of node indices matching the specified types
    """
    try:
        # Import here to avoid circular dependency
        from .explanation_runner import extract_node_types_from_features

        # Get the sample and extract node types from features
        sample = test_set[sample_idx]
        sample_node_types = extract_node_types_from_features(sample, None)

        selected_indices = []

        for idx, node_type in enumerate(sample_node_types):
            if node_type in node_types or "all_nodes" in node_types:
                selected_indices.append(idx)

        print(f"Selected {len(selected_indices)} nodes of types {node_types} from {len(sample_node_types)} total nodes")
        return selected_indices

    except Exception as e:
        print(f"Error selecting nodes by type: {e}")
        import traceback
        traceback.print_exc()
        return []


def select_one_node_by_type(test_set: Any, sample_idx: int, node_type: str) -> List[int]:
    """Select one representative node of the specified type.
    
    Args:
        test_set: Test dataset
        sample_idx: Index of the sample
        node_type: Type of node to select ("load" or "inverter")
        
    Returns:
        List containing one node index of the specified type
    """
    try:
        # Get the sample and extract node types from features
        sample = test_set[sample_idx]
        features = sample.x.cpu().numpy()
        
        # Extract binary indicators for node types
        is_inverter = features[:, 0]  # Is Inverter Node
        is_load = features[:, 1]      # Is Load Node
        
        if node_type == "load":
            # Find all load nodes and select the first one
            load_indices = [i for i, is_load_val in enumerate(is_load) if is_load_val == 1]
            if load_indices:
                print(f"Selected load node {load_indices[0]} from {len(load_indices)} available load nodes")
                return [load_indices[0]]
        elif node_type == "inverter":
            # Find all inverter nodes and select the first one
            inverter_indices = [i for i, is_inv_val in enumerate(is_inverter) if is_inv_val == 1]
            if inverter_indices:
                print(f"Selected inverter node {inverter_indices[0]} from {len(inverter_indices)} available inverter nodes")
                return [inverter_indices[0]]
        
        print(f"Warning: No {node_type} nodes found in sample {sample_idx}")
        return []
        
    except Exception as e:
        print(f"Error selecting {node_type} node: {e}")
        return []


def select_extreme_stability_nodes(test_set: Any, sample_idx: int) -> List[int]:
    """Selects the most stable inverter and the least stable load node.

    This function assumes:
    - Node type 0 (index 0 in features) represents Inverters.
    - Node type 1 (index 1 in features) represents Loads.
    - sample.y contains the stability metric (e.g., frequency deviation).
    - 'Most stable' is defined as the maximum absolute value of the metric.
    - 'Least stable' is defined as the minimum absolute value of the metric.

    Args:
        test_set: The dataset containing the sample.
        sample_idx: The index of the sample to query.

    Returns:
        A list of indices: [most_stable_inverter_idx, least_stable_load_idx].
        If a specific node type is missing from the graph, that entry is omitted.
    """
    try:
        sample = test_set[sample_idx]
        features = sample.x.cpu().numpy()
        
        # Access the stability metric (assuming it is stored in y)
        # If y is on GPU, move to CPU; flatten if it has shape [nodes, 1]
        stability_metric = sample.y.cpu().numpy()
        if stability_metric.ndim > 1:
            stability_metric = stability_metric.flatten()

        # Identify node types based on feature columns
        is_inverter = features[:, 0] == 1
        is_load = features[:, 1] == 1

        selected_indices = []

        # 1. Find Most Stable Inverter (Maximum Absolute Deviation)
        inverter_indices = [i for i, val in enumerate(is_inverter) if val]
        if inverter_indices:
            # Select inverter with the metric closest to 0
            best_inv = max(inverter_indices, key=lambda idx: abs(stability_metric[idx]))
            selected_indices.append(best_inv)
            print(f"Selected most stable inverter: Node {best_inv} (Metric: {stability_metric[best_inv]:.4f})")
        else:
            print(f"Warning: No inverter nodes found in sample {sample_idx}")

        # 2. Find Least Stable Load (Minimum Absolute Deviation)
        load_indices = [i for i, val in enumerate(is_load) if val]
        if load_indices:
            # Select load with the metric closest to 0
            worst_load = min(load_indices, key=lambda idx: abs(stability_metric[idx]))
            selected_indices.append(worst_load)
            print(f"Selected least stable load: Node {worst_load} (Metric: {stability_metric[worst_load]:.4f})")
        else:
            print(f"Warning: No load nodes found in sample {sample_idx}")

        return selected_indices

    except Exception as e:
        print(f"Error selecting extreme stability nodes: {e}")
        return []
