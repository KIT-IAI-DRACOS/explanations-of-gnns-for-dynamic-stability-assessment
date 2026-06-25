"""
Data transformation utilities for adding validation features.

This module provides transformations to add dummy/validation features
to test the robustness of explanation algorithms.
"""

import torch


def add_shuffled_dummy_feature(data, feature_index=0):
    """
    Add a shuffled version of an existing feature as a dummy feature.

    This creates a feature that should have NO importance in explanations
    since it's randomly shuffled across nodes, breaking any relationship
    with the target variable.

    Args:
        data: PyTorch Geometric Data object with node features in data.x
        feature_index: Index of the feature to shuffle (default: 0, which is Q for active-power)

    Returns:
        data: Modified Data object with dummy feature appended
    """
    # Extract the feature to shuffle
    feature_to_shuffle = data.x[:, feature_index].clone()

    # Create shuffled version using random permutation
    num_nodes = feature_to_shuffle.size(0)
    perm_indices = torch.randperm(num_nodes)
    dummy_feature = feature_to_shuffle[perm_indices].unsqueeze(1)

    # Append dummy feature to existing features
    data.x = torch.cat([data.x, dummy_feature], dim=1)

    # Also update full_x if it exists (for consistency)
    if hasattr(data, 'full_x') and data.full_x is not None:
        full_dummy = data.full_x[:, feature_index][perm_indices].unsqueeze(1)
        data.full_x = torch.cat([data.full_x, full_dummy], dim=1)

    return data
