"""
DRACOS Explanation Algorithms
"""

from .base import ExplainerAlgorithm
from .gnn_explainer import GNNExplainer
from .captum_explainer import CaptumExplainer

__all__ = [
    'ExplainerAlgorithm',
    'GNNExplainer',
    'CaptumExplainer',
    'get_algorithms',
]


def get_algorithms(gnn_explainer_params=None, shapley_params=None):
    """Get available explanation algorithms.

    Args:
        gnn_explainer_params: Dictionary with GNNExplainer hyperparameters.
            Expected keys:
            - epochs (int): Number of training epochs (default: 100)
            - lr (float): Learning rate (default: 0.01)
            - edge_size (float): Edge sparsity coefficient (default: 0.005)
            - edge_reduction (str): Edge aggregation method (default: 'sum')
            - node_feat_size (float): Node feature sparsity (default: 1.0)
            - node_feat_reduction (str): Node feature aggregation (default: 'mean')
            - edge_ent (float): Edge entropy coefficient (default: 1.0)
            - node_feat_ent (float): Node feature entropy coefficient (default: 0.1)
        shapley_params: Dictionary with ShapleyValueSampling hyperparameters.
            Expected keys:
            - n_samples (int): Number of feature permutations (default: 25).
                              Lower = faster but less accurate.
            - perturbations_per_eval (int): Batch size for perturbations (default: 1).
                                           Higher = faster but more memory.
    """
    # Build ShapleyValueSampling with optional speed parameters
    if shapley_params:
        print(f"  Initializing ShapleyValueSampling with: {shapley_params}")
        shapley_explainer = CaptumExplainer("ShapleyValueSampling", **shapley_params)
    else:
        shapley_explainer = CaptumExplainer("ShapleyValueSampling")

    algorithms = {
        "IntegratedGradients": CaptumExplainer("IntegratedGradients"),
        "Saliency": CaptumExplainer("Saliency", abs=False),
        "Deconvolution": CaptumExplainer("Deconvolution"),
        "GuidedBackprop": CaptumExplainer("GuidedBackprop"),
        "InputXGradient": CaptumExplainer("InputXGradient"),
        "ShapleyValueSampling": shapley_explainer,
    }

    # Add GNNExplainer with custom parameters if provided
    if gnn_explainer_params:
        # Create a copy to avoid modifying the original dict
        params = gnn_explainer_params.copy()

        # Extract epochs and lr (constructor arguments)
        epochs = params.pop('epochs', 100)
        lr = params.pop('lr', 0.01)

        # Remaining params go into **kwargs which update the coeffs dict
        # These are: edge_size, edge_reduction, node_feat_size, node_feat_reduction, edge_ent, node_feat_ent
        print(f"  Initializing GNNExplainer with:")
        print(f"    - epochs: {epochs}")
        print(f"    - lr: {lr}")
        print(f"    - coeffs: {params}")

        algorithms["GNNExplainer"] = GNNExplainer(epochs=epochs, lr=lr, **params)
    else:
        algorithms["GNNExplainer"] = GNNExplainer()

    return algorithms

