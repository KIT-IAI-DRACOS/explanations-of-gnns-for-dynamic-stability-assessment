import copy
from typing import Dict, List, Optional, Tuple, Union
import pandas as pd

import torch
from torch import Tensor

from torch_geometric.data.data import Data, warn_or_raise
from torch_geometric.data.hetero_data import HeteroData
from src.dracos_explain.config import ThresholdConfig, ThresholdType
from torch_geometric.typing import EdgeType, NodeType
from src.dracos_visualization import plot_graph_with_edge_weights, plot_graph_with_node_features


class ExplanationMixin:
    @property
    def available_explanations(self) -> List[str]:
        """Returns the available explanation masks."""
        return [key for key in self.keys() if key.endswith('_mask')]

    def validate_masks(self, raise_on_error: bool = True) -> bool:
        r"""Validates the correctness of the :class:`Explanation` masks."""
        status = True

        for store in self.node_stores:
            if 'node_mask' not in store:
                continue
            
            print(store.node_mask.size(0)) # rm this later
            print(store.node_mask.size(1)) # rm this later
            if store.node_mask.dim() > 2:
                print(store.node_mask.size(2)) # rm this later
            

            if store.node_mask.dim() != 2:
                status = False
                warn_or_raise(
                    f"Expected a 'node_mask' with two dimensions (got "
                    f"{store.node_mask.dim()} dimensions)", raise_on_error)

            if store.node_mask.size(0) not in {1, store.num_nodes}:
                status = False
                warn_or_raise(
                    f"Expected a 'node_mask' with {store.num_nodes} nodes "
                    f"(got {store.node_mask.size(0)} nodes)", raise_on_error)

            if 'x' in store:
                num_features = store.x.size(-1)
            else:
                num_features = store.node_mask.size(-1)

            if store.node_mask.size(1) not in {1, num_features}:
                status = False
                warn_or_raise(
                    f"Expected a 'node_mask' with {num_features} features ("
                    f"got {store.node_mask.size(1)} features)", raise_on_error)

        for store in self.edge_stores:
            if 'edge_mask' not in store:
                continue

            if store.edge_mask.dim() != 1:
                status = False
                warn_or_raise(
                    f"Expected an 'edge_mask' with one dimension (got "
                    f"{store.edge_mask.dim()} dimensions)", raise_on_error)

            if store.edge_mask.size(0) != store.num_edges:
                status = False
                warn_or_raise(
                    f"Expected an 'edge_mask' with {store.num_edges} edges "
                    f"(got {store.edge_mask.size(0)} edges)", raise_on_error)

        return status

    def _threshold_mask(
        self,
        mask: Optional[Tensor],
        threshold_config: ThresholdConfig,
    ) -> Optional[Tensor]:

        if mask is None:
            return None

        if threshold_config.type == ThresholdType.hard:
            return (mask > threshold_config.value).float()

        if threshold_config.type in [
                ThresholdType.topk,
                ThresholdType.topk_hard,
        ]:
            if threshold_config.value >= mask.numel():
                if threshold_config.type == ThresholdType.topk:
                    return mask
                else:
                    return torch.ones_like(mask)

            value, index = torch.topk(
                mask.flatten(),
                k=threshold_config.value,
            )

            out = torch.zeros_like(mask.flatten())
            if threshold_config.type == ThresholdType.topk:
                out[index] = value
            else:
                out[index] = 1.0
            return out.view(mask.size())

        assert False

    def threshold(
        self,
        *args,
        **kwargs,
    ) -> Union['Explanation', 'HeteroExplanation']:
        """Thresholds the explanation masks according to the thresholding
        method.

        Args:
            *args: Arguments passed to :class:`ThresholdConfig`.
            **kwargs: Keyword arguments passed to :class:`ThresholdConfig`.
        """
        threshold_config = ThresholdConfig.cast(*args, **kwargs)

        if threshold_config is None:
            return self

        # Avoid modification of the original explanation:
        out = copy.copy(self)

        for store in out.node_stores:
            store.node_mask = self._threshold_mask(store.get('node_mask'),
                                                   threshold_config)

        for store in out.edge_stores:
            store.edge_mask = self._threshold_mask(store.get('edge_mask'),
                                                   threshold_config)

        return out


class Explanation(Data, ExplanationMixin):
    r"""Holds all the obtained explanations of a homogeneous graph.

    The explanation object is a :obj:`~torch_geometric.data.Data` object and
    can hold node attributions and edge attributions.
    It can also hold the original graph if needed.

    Args:
        node_mask (Tensor, optional): Node-level mask with shape
            :obj:`[num_nodes, 1]`, :obj:`[1, num_features]` or
            :obj:`[num_nodes, num_features]`. (default: :obj:`None`)
        edge_mask (Tensor, optional): Edge-level mask with shape
            :obj:`[num_edges]`. (default: :obj:`None`)
        **kwargs (optional): Additional attributes.
    """
    def validate(self, raise_on_error: bool = True) -> bool:
        r"""Validates the correctness of the :class:`Explanation` object."""
        status = super().validate(raise_on_error)
        status &= self.validate_masks(raise_on_error)
        return status
    
    def get_explanation_subgraph(self) -> 'Explanation':
        r"""Returns the induced subgraph, in which all nodes and edges with
        zero attribution are masked out.
        """
        node_mask = self.get('node_mask')
        if node_mask is not None:
            node_mask = node_mask.sum(dim=-1) > 0
        edge_mask = self.get('edge_mask')
        if edge_mask is not None:
            edge_mask = edge_mask > 0
        return self._apply_masks(node_mask, edge_mask)

    def get_complement_subgraph(self) -> 'Explanation':
        r"""Returns the induced subgraph, in which all nodes and edges with any
        attribution are masked out.
        """
        node_mask = self.get('node_mask')
        if node_mask is not None:
            node_mask = node_mask.sum(dim=-1) == 0
        edge_mask = self.get('edge_mask')
        if edge_mask is not None:
            edge_mask = edge_mask == 0
        return self._apply_masks(node_mask, edge_mask)

    def _apply_masks(
        self,
        node_mask: Optional[Tensor] = None,
        edge_mask: Optional[Tensor] = None,
    ) -> 'Explanation':
        out = copy.copy(self)

        if edge_mask is not None:
            for key, value in self.items():
                if key == 'edge_index':
                    out.edge_index = value[:, edge_mask]
                elif self.is_edge_attr(key):
                    out[key] = value[edge_mask]

        if node_mask is not None:
            out = out.subgraph(node_mask)

        return out

    def visualize_feature_importance(
        self,
        path: Optional[str] = None,
        feat_labels: Optional[List[str]] = None,
        top_k: Optional[int] = None,
        explainer_name: Optional[str] = None,
        model_name: Optional[str] = None,
        xlim_posneg: Optional[Tuple[float, float]] = None,
        xlim_pos: Optional[Tuple[float, float]] = None,
    ):
        r"""Creates a bar plot of the node feature importances by summing up
        the node mask across all nodes.

        Args:
            path (str, optional): The path to where the plot is saved.
                If set to :obj:`None`, will visualize the plot on-the-fly.
                (default: :obj:`None`)
            feat_labels (List[str], optional): The labels of features.
                (default :obj:`None`)
            top_k (int, optional): Top k features to plot. If :obj:`None`
                plots all features. (default: :obj:`None`)
            model_name (str, optional): Name of the model for the title.
                (default: :obj:`None`)
        """
        node_mask = self.get('node_mask')
        if node_mask is None:
            raise ValueError(f"The attribute 'node_mask' is not available "
                            f"in '{self.__class__.__name__}' "
                            f"(got {self.available_explanations})")
        if node_mask.dim() != 2 or node_mask.size(1) <= 1:
            raise ValueError(f"Cannot compute feature importance for "
                            f"object-level 'node_mask' "
                            f"(got shape {node_mask.size()})")

        if feat_labels is None:
            feat_labels = range(node_mask.size(1))

        # If negative values exist, compute separate positive and negative scores.
        if (node_mask < 0).any():
            pos_score = node_mask.clamp(min=0).sum(dim=0)
            neg_score = node_mask.clamp(max=0).sum(dim=0)
            # Passing a tuple of (positive_score, negative_score) to _visualize_score.
            score = (pos_score, neg_score)
        else:
            score = node_mask.sum(dim=0)

        return _visualize_score(
            score,
            feat_labels,
            path,
            top_k,
            explainer_name,
            model_name,
            xlim_posneg=xlim_posneg,
            xlim_pos=xlim_pos,
        )


    def plot_explanations(
        self,
        path: Optional[str] = None,
        backend: Optional[str] = None,
        node_labels: Optional[List[str]] = None,
        node_frt: Optional[List[str]] = None,
        node_symbols: Optional[Dict[str, pd.Index]] = None,
        explainer_name: Optional[str] = None,
        highlighted_nodes=None,
    ) -> None:
        r"""Visualizes the explanation graph with edge opacity corresponding to
        edge importance.

        Args:
            path (str, optional): The path to where the plot is saved.
                If set to :obj:`None`, will visualize the plot on-the-fly.
                (default: :obj:`None`)
            backend (str, optional): The graph drawing backend to use for
                visualization (:obj:`"graphviz"`, :obj:`"networkx"`).
                If set to :obj:`None`, will use the most appropriate
                visualization backend based on available system packages.
                (default: :obj:`None`)
            node_labels (list[str], optional): The labels/IDs of nodes.
                (default: :obj:`None`)
        """
        edge_mask = self.get('edge_mask')
        node_mask = self.get('node_mask')
        
        if edge_mask is None and node_mask is None:
            raise ValueError(f"Either 'edge_mask' or 'node_mask' must be "
                             f"available in '{self.__class__.__name__}' "
                             f"(got {self.available_explanations})")
        elif node_mask is None:
            plot_graph_with_edge_weights(self.edge_index, self.edge_mask, path, backend, node_labels, node_frt, node_symbols, explainer_name)
        elif edge_mask is None:
            plot_graph_with_node_features(edge_index=self.edge_index, node_features=node_mask,
                                        path=path, node_labels=node_labels, 
                                        node_frt=node_frt, node_symbols=node_symbols, explainer_name=explainer_name, highlighted_nodes=highlighted_nodes)
        else:
            plot_graph_with_edge_weights(self.edge_index, edge_mask, path, backend, node_labels, node_frt, node_symbols, explainer_name)
            plot_graph_with_node_features(edge_index=self.edge_index, node_features=node_mask,
                                        path=path, node_labels=node_labels, 
                                        node_frt=node_frt, node_symbols=node_symbols, explainer_name=explainer_name)
        
        


class HeteroExplanation(HeteroData, ExplanationMixin):
    r"""Holds all the obtained explanations of a heterogeneous graph.

    The explanation object is a :obj:`~torch_geometric.data.HeteroData` object
    and can hold node attributions and edge attributions.
    It can also hold the original graph if needed.
    """
    def validate(self, raise_on_error: bool = True) -> bool:
        r"""Validates the correctness of the :class:`Explanation` object."""
        status = super().validate(raise_on_error)
        status &= self.validate_masks(raise_on_error)
        return status

    def get_explanation_subgraph(self) -> 'HeteroExplanation':
        r"""Returns the induced subgraph, in which all nodes and edges with
        zero attribution are masked out.
        """
        return self._apply_masks(
            node_mask_dict={
                key: mask.sum(dim=-1) > 0
                for key, mask in self.collect('node_mask', True).items()
            },
            edge_mask_dict={
                key: mask > 0
                for key, mask in self.collect('edge_mask', True).items()
            },
        )

    def get_complement_subgraph(self) -> 'HeteroExplanation':
        r"""Returns the induced subgraph, in which all nodes and edges with any
        attribution are masked out.
        """
        return self._apply_masks(
            node_mask_dict={
                key: mask.sum(dim=-1) == 0
                for key, mask in self.collect('node_mask', True).items()
            },
            edge_mask_dict={
                key: mask == 0
                for key, mask in self.collect('edge_mask', True).items()
            },
        )

    def _apply_masks(
        self,
        node_mask_dict: Dict[NodeType, Tensor],
        edge_mask_dict: Dict[EdgeType, Tensor],
    ) -> 'HeteroExplanation':
        out = copy.copy(self)

        for edge_type, edge_mask in edge_mask_dict.items():
            for key, value in self[edge_type].items():
                if key == 'edge_index':
                    out[edge_type].edge_index = value[:, edge_mask]
                elif self[edge_type].is_edge_attr(key):
                    out[edge_type][key] = value[edge_mask]

        return out.subgraph(node_mask_dict)

    def visualize_feature_importance(
        self,
        path: Optional[str] = None,
        feat_labels: Optional[Dict[NodeType, List[str]]] = None,
        top_k: Optional[int] = None,
        xlim_posneg: Optional[Tuple[float, float]] = None,
        xlim_pos: Optional[Tuple[float, float]] = None,
    ):
        r"""Creates a bar plot of the node feature importances by summing up
        node masks across all nodes for each node type.

        Args:
            path (str, optional): The path to where the plot is saved.
                If set to :obj:`None`, will visualize the plot on-the-fly.
                (default: :obj:`None`)
            feat_labels (Dict[NodeType, List[str]], optional): The labels of
                features for each node type. (default :obj:`None`)
            top_k (int, optional): Top k features to plot. If :obj:`None`
                plots all features. (default: :obj:`None`)
        """
        node_mask_dict = self.node_mask_dict
        for node_mask in node_mask_dict.values():
            if node_mask.dim() != 2:
                raise ValueError(f"Cannot compute feature importance for "
                                 f"object-level 'node_mask' "
                                 f"(got shape {node_mask.size()})")

        if feat_labels is None:
            feat_labels = {}
            for node_type, node_mask in node_mask_dict.items():
                feat_labels[node_type] = range(node_mask.size(1))

        score = torch.cat(
            [node_mask.sum(dim=0) for node_mask in node_mask_dict.values()],
            dim=0)

        all_feat_labels = []
        for node_type in node_mask_dict.keys():
            all_feat_labels += [
                f'{node_type}#{label}' for label in feat_labels[node_type]
            ]

        return _visualize_score(
            score,
            all_feat_labels,
            path,
            top_k,
            xlim_posneg=xlim_posneg,
            xlim_pos=xlim_pos,
        )

    def visualize_local_feature_importance(
        self,
        target_node_type: NodeType,
        target_node_idx: int,
        path: Optional[str] = None,
        feat_labels: Optional[Dict[NodeType, List[str]]] = None,
        top_k: Optional[int] = None,
        explainer_name: Optional[str] = None,
    ):
        r"""Creates a bar plot of the LOCAL node feature importances for a specific node.
        
        This method provides better localization by showing feature importances
        for a specific node rather than aggregating across all nodes.

        Args:
            target_node_type (NodeType): The node type to explain
            target_node_idx (int): The specific node index to explain
            path (str, optional): The path to where the plot is saved.
                If set to :obj:`None`, will visualize the plot on-the-fly.
                (default: :obj:`None`)
            feat_labels (Dict[NodeType, List[str]], optional): The labels of
                features for each node type. (default: :obj:`None`)
            top_k (int, optional): Top k features to plot. If :obj:`None`
                plots all features. (default: :obj:`None`)
            explainer_name (str, optional): Name of the explainer for the plot title.
                (default: :obj:`None`)
        """
        node_mask_dict = self.node_mask_dict
        
        # Validate that the target node type exists
        if target_node_type not in node_mask_dict:
            raise ValueError(f"Node type '{target_node_type}' not found in explanation. "
                           f"Available types: {list(node_mask_dict.keys())}")
        
        target_mask = node_mask_dict[target_node_type]
        
        # Validate node index
        if target_node_idx >= target_mask.size(0):
            raise ValueError(f"Node index {target_node_idx} out of range for {target_node_type}. "
                           f"Available indices: 0-{target_mask.size(0)-1}")
        
        # Get feature importance for the specific node
        local_score = target_mask[target_node_idx]  # Shape: [num_features]
        
        # Set up feature labels
        if feat_labels is None:
            feat_labels = {target_node_type: range(target_mask.size(1))}
        elif target_node_type not in feat_labels:
            feat_labels[target_node_type] = range(target_mask.size(1))
        
        # Create labels for this specific node
        local_feat_labels = [
            f'{target_node_type}#{label}' for label in feat_labels[target_node_type]
        ]
        
        # Set explainer name if not provided
        if explainer_name is None:
            explainer_name = f"Local Feature Importance - {target_node_type}[{target_node_idx}]"
        
        return _visualize_score(local_score, local_feat_labels, path, top_k, explainer_name)

    def visualize_node_type_feature_importance(
        self,
        target_node_type: NodeType,
        aggregation_method: str = "mean",
        path: Optional[str] = None,
        feat_labels: Optional[Dict[NodeType, List[str]]] = None,
        top_k: Optional[int] = None,
        explainer_name: Optional[str] = None,
    ):
        r"""Creates a bar plot of feature importances aggregated within a specific node type.
        
        This method provides better localization by aggregating feature importances
        only within the specified node type, rather than across all node types.

        Args:
            target_node_type (NodeType): The node type to analyze
            aggregation_method (str): How to aggregate across nodes of this type.
                Options: "mean", "max", "sum", "median". (default: "mean")
            path (str, optional): The path to where the plot is saved.
                If set to :obj:`None`, will visualize the plot on-the-fly.
                (default: :obj:`None`)
            feat_labels (Dict[NodeType, List[str]], optional): The labels of
                features for each node type. (default: :obj:`None`)
            top_k (int, optional): Top k features to plot. If :obj:`None`
                plots all features. (default: :obj:`None`)
            explainer_name (str, optional): Name of the explainer for the plot title.
                (default: :obj:`None`)
        """
        node_mask_dict = self.node_mask_dict
        
        # Validate that the target node type exists
        if target_node_type not in node_mask_dict:
            raise ValueError(f"Node type '{target_node_type}' not found in explanation. "
                           f"Available types: {list(node_mask_dict.keys())}")
        
        target_mask = node_mask_dict[target_node_type]  # Shape: [num_nodes, num_features]
        
        # Apply aggregation method
        if aggregation_method == "mean":
            aggregated_score = target_mask.mean(dim=0)
        elif aggregation_method == "max":
            aggregated_score = target_mask.max(dim=0)[0]
        elif aggregation_method == "sum":
            aggregated_score = target_mask.sum(dim=0)
        elif aggregation_method == "median":
            aggregated_score = target_mask.median(dim=0)[0]
        else:
            raise ValueError(f"Unknown aggregation method: {aggregation_method}. "
                           f"Supported methods: mean, max, sum, median")
        
        # Set up feature labels
        if feat_labels is None:
            feat_labels = {target_node_type: range(target_mask.size(1))}
        elif target_node_type not in feat_labels:
            feat_labels[target_node_type] = range(target_mask.size(1))
        
        # Create labels for this node type
        type_feat_labels = [
            f'{target_node_type}#{label}' for label in feat_labels[target_node_type]
        ]
        
        # Set explainer name if not provided
        if explainer_name is None:
            explainer_name = f"{target_node_type} Feature Importance ({aggregation_method})"
        
        return _visualize_score(aggregated_score, type_feat_labels, path, top_k, explainer_name)

    def get_local_feature_importance(
        self,
        target_node_type: NodeType,
        target_node_idx: int,
        feat_labels: Optional[Dict[NodeType, List[str]]] = None,
    ) -> Dict[str, float]:
        r"""Returns the local feature importance for a specific node as a dictionary.
        
        This method provides programmatic access to local feature importances
        without visualization.

        Args:
            target_node_type (NodeType): The node type to explain
            target_node_idx (int): The specific node index to explain
            feat_labels (Dict[NodeType, List[str]], optional): The labels of
                features for each node type. (default: :obj:`None`)
                
        Returns:
            Dict[str, float]: Dictionary mapping feature names to importance scores
        """
        node_mask_dict = self.node_mask_dict
        
        # Validate that the target node type exists
        if target_node_type not in node_mask_dict:
            raise ValueError(f"Node type '{target_node_type}' not found in explanation. "
                           f"Available types: {list(node_mask_dict.keys())}")
        
        target_mask = node_mask_dict[target_node_type]
        
        # Validate node index
        if target_node_idx >= target_mask.size(0):
            raise ValueError(f"Node index {target_node_idx} out of range for {target_node_type}. "
                           f"Available indices: 0-{target_mask.size(0)-1}")
        
        # Get feature importance for the specific node
        local_score = target_mask[target_node_idx].detach().cpu().numpy()
        
        # Set up feature labels
        if feat_labels is None:
            feat_labels = {target_node_type: range(target_mask.size(1))}
        elif target_node_type not in feat_labels:
            feat_labels[target_node_type] = range(target_mask.size(1))
        
        # Create feature name to importance mapping
        feature_importance = {}
        for i, label in enumerate(feat_labels[target_node_type]):
            feature_name = f'{target_node_type}#{label}'
            feature_importance[feature_name] = float(local_score[i])
        
        return feature_importance

    def compare_local_vs_global_importance(
        self,
        target_node_type: NodeType,
        target_node_idx: int,
        path: Optional[str] = None,
        feat_labels: Optional[Dict[NodeType, List[str]]] = None,
        top_k: Optional[int] = None,
    ):
        r"""Creates a comparison plot showing local vs global feature importance.
        
        This method helps understand the difference between local (node-specific)
        and global (aggregated) feature importance.

        Args:
            target_node_type (NodeType): The node type to explain
            target_node_idx (int): The specific node index to explain
            path (str, optional): The path to where the plot is saved.
                If set to :obj:`None`, will visualize the plot on-the-fly.
                (default: :obj:`None`)
            feat_labels (Dict[NodeType, List[str]], optional): The labels of
                features for each node type. (default: :obj:`None`)
            top_k (int, optional): Top k features to plot. If :obj:`None`
                plots all features. (default: :obj:`None`)
        """
        import matplotlib.pyplot as plt
        import numpy as np
        
        # Get local importance
        local_importance = self.get_local_feature_importance(
            target_node_type, target_node_idx, feat_labels
        )
        
        # Get global importance (original method)
        node_mask_dict = self.node_mask_dict
        global_score = node_mask_dict[target_node_type].sum(dim=0).detach().cpu().numpy()
        
        # Set up feature labels
        if feat_labels is None:
            feat_labels = {target_node_type: range(node_mask_dict[target_node_type].size(1))}
        elif target_node_type not in feat_labels:
            feat_labels[target_node_type] = range(node_mask_dict[target_node_type].size(1))
        
        # Create comparison data
        feature_names = [f'{target_node_type}#{label}' for label in feat_labels[target_node_type]]
        local_scores = [local_importance[name] for name in feature_names]
        global_scores = global_score.tolist()
        
        # Create DataFrame
        df = pd.DataFrame({
            'Feature': feature_names,
            'Local Importance': local_scores,
            'Global Importance': global_scores
        })
        
        # Sort by local importance
        df = df.sort_values('Local Importance', ascending=True)
        
        if top_k is not None:
            df = df.tail(top_k)
        
        # Create comparison plot
        fig, ax = plt.subplots(figsize=(16, 10))
        
        y_pos = np.arange(len(df))
        width = 0.35
        
        bars1 = ax.barh(y_pos - width/2, df['Local Importance'], width, 
                       label=f'Local ({target_node_type}[{target_node_idx}])', 
                       color=(140 / 255, 180 / 255, 35 / 255))
        bars2 = ax.barh(y_pos + width/2, df['Global Importance'], width, 
                       label=f'Global ({target_node_type} aggregated)', 
                       color=(210 / 255, 50 / 255, 100 / 255))
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df['Feature'], fontsize=14)
        ax.set_xlabel('Feature Importance Score', fontsize=16)
        ax.set_title(f'Local vs Global Feature Importance Comparison\n{target_node_type}[{target_node_idx}]', 
                    fontsize=18, fontweight='bold')
        ax.legend(fontsize=14)
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        ax.bar_label(bars1, label_type='edge', fontsize=12)
        ax.bar_label(bars2, label_type='edge', fontsize=12)
        
        plt.tight_layout()
        if path is not None:
            plt.savefig(path, bbox_inches='tight', dpi=300)
            print(f"Comparison plot saved to {path}")
        else:
            plt.show()
        plt.close()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _visualize_score(
    score,
    labels,
    path=None,
    top_k=None,
    explainer_name=None,
    model_name=None,
    xlim_posneg: Optional[Tuple[float, float]] = None,
    xlim_pos: Optional[Tuple[float, float]] = None,
):
    """
    Visualizes feature importance.
    If score is a tuple, it contains (positive_score, negative_score) to be plotted with separate colors.
    Uses Okabe-Ito colorblind-friendly colors and LaTeX fonts for publication quality.
    """
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np
    from src.plot_config import PlotConfig

    # Apply publication-quality plot settings with LaTeX fonts, tuned for compact plots
    PlotConfig.apply({
        "font.size": 24,
        "axes.titlesize": 24,
        "axes.labelsize": 24,
        "xtick.labelsize": 24,
        "ytick.labelsize": 24,
        "legend.fontsize": 24,
    })

    # Define meaningful feature names for FRT analysis
    feature_names = [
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

    # Map numeric labels to feature names if labels are numeric
    if all(isinstance(label, int) for label in labels):
        mapped_labels = [feature_names[label] if label < len(feature_names) else f"Feature {label}" for label in labels]
    else:
        mapped_labels = labels

    layout = None
    if isinstance(score, tuple):
        # Separate positive and negative scores
        pos_score, neg_score = score
        if len(mapped_labels) != pos_score.numel() or len(mapped_labels) != neg_score.numel():
            raise ValueError("Label count must match score count for both positive and negative components.")

        pos_np = pos_score.detach().cpu().numpy()
        neg_np = neg_score.detach().cpu().numpy()

        # Create DataFrame with both scores and a combined "importance" used for sorting.
        df = pd.DataFrame({'positive': pos_np, 'negative': neg_np}, index=mapped_labels)
        df['importance'] = df['positive'] + np.abs(df['negative'])
        df = df.sort_values('importance', ascending=False)
        if top_k is not None:
            df = df.head(top_k)
        df = df.round(decimals=3)

        # Use Okabe-Ito colorblind-friendly colors
        pos_color = PlotConfig.get_color('blue')  # Blue for positive
        neg_color = PlotConfig.get_color('reddish_purple')  # Pink for negative

        # Compact horizontal bars to match paper-style layout
        fig, ax = plt.subplots(figsize=(12, 6))
        y_positions = np.arange(len(df))
        pos_bars = ax.barh(y_positions, df['positive'], color=pos_color, align='center', label='Positive')
        neg_bars = ax.barh(y_positions, df['negative'], color=neg_color, align='center', label='Negative')
        ax.set_yticks(y_positions)
        ax.set_yticklabels(df.index)

        # Fixed symmetric x-axis limits for comparability
        ax.set_xlim(xlim_posneg if xlim_posneg is not None else [-20, 20])
        ax.invert_yaxis()

        # Clean axis styling
        ax.axvline(0, color=PlotConfig.get_color('gray'), linewidth=1.5)
        for spine in ["left", "bottom"]:
            ax.spines[spine].set_linewidth(1.8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(width=1.8, length=6)

        # Set title with larger font (model name + explainer name)
        title_parts = [p for p in [model_name, explainer_name] if p]
        title = " - ".join(title_parts) if title_parts else "Feature Importance"
        ax.set_title(title, fontweight='bold')
        # Remove y-axis label; no need to write "Feature label"
        ax.set_ylabel("")

        # Subtle grid
        ax.grid(True, axis='x', alpha=0.2)

        # Compact legend inside plot
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), frameon=False)

        # Set x-axis label and tick font sizes
        ax.set_xlabel("Feature Importance Score")
        layout = {"left": 0.42, "right": 0.86, "top": 0.88, "bottom": 0.18}

    else:
        # Single-series (only positive scores) visualization.
        if len(mapped_labels) != score.numel():
            raise ValueError("Mismatch between number of labels and scores.")
        score_np = score.detach().cpu().numpy()
        df = pd.DataFrame({'score': score_np}, index=mapped_labels)
        df = df.sort_values('score', ascending=False)
        df = df.round(decimals=3)
        # Set title with model name + explainer name
        title_parts = [p for p in [model_name, explainer_name] if p]
        title = " - ".join(title_parts) if title_parts else "Feature Importance"

        # Use Okabe-Ito blue for positive values
        pos_color = PlotConfig.get_color('blue')
        fig, ax = plt.subplots(figsize=(10, 6))
        # Fixed x-axis limits for comparability
        xlim = xlim_pos if xlim_pos is not None else (0, 40)
        ax = df.plot(kind='barh', figsize=(6.2, 4.2), title=title, xlim=xlim,
                     legend=False, color=pos_color, ax=ax)
        ax.invert_yaxis()
        ax.set_ylabel("")

        # Set title with moderate font
        ax.set_title(title, fontweight='bold')

        # Clean axis styling
        for spine in ["left", "bottom"]:
            ax.spines[spine].set_linewidth(1.8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(width=1.8, length=6)

        # Subtle grid.
        ax.grid(True, axis='x', alpha=0.2)

        # Set x-axis label
        ax.set_xlabel("Feature Importance Score")
        layout = {"left": 0.42, "right": 0.95, "top": 0.88, "bottom": 0.18}

    if layout:
        plt.subplots_adjust(**layout)
    else:
        plt.tight_layout()
    if path is not None:
        plt.savefig(path, bbox_inches='tight', dpi=300)
        print(f"Figure saved to {path}")
    else:
        # Save as SVG with current date and time, then display the plot.
        current_time = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
        plt.savefig(f"feature_importance_{current_time}.svg", bbox_inches='tight', dpi=300)
        plt.show()
    plt.close()
