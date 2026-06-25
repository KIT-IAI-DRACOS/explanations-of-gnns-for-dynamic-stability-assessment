import inspect
import logging
import warnings
from typing import Any, Dict, Optional, Union

import torch
from torch import Tensor

from src.dracos_explain import Explanation, HeteroExplanation
from src.dracos_explain.dracos_algorithm import ExplainerAlgorithm
from src.dracos_explain.dracos_algorithm.captum import (
    CaptumHeteroModel,
    CaptumModel,
    MaskLevelType,
    convert_captum_output,
    to_captum_input,
)
from src.dracos_explain.config import MaskType, ModelMode, ModelReturnType
from torch_geometric.typing import EdgeType, NodeType


class CaptumExplainer(ExplainerAlgorithm):
    """A `Captum <https://captum.ai>`__-based explainer for identifying compact
    subgraph structures and node features that play a crucial role in the
    predictions made by a GNN.

    This explainer algorithm uses :captum:`null` `Captum <https://captum.ai/>`_
    to compute attributions.

    Currently, the following attribution methods are supported:

    * :class:`captum.attr.IntegratedGradients`
    * :class:`captum.attr.Saliency`
    * :class:`captum.attr.InputXGradient`
    * :class:`captum.attr.Deconvolution`
    * :class:`captum.attr.ShapleyValueSampling`
    * :class:`captum.attr.GuidedBackprop`

    Args:
        attribution_method (Attribution or str): The Captum attribution method
            to use. Can be a string or a :class:`captum.attr` method.
        **kwargs: Additional arguments for the Captum attribution method.
    """
    SUPPORTED_METHODS = [  # TODO: Add support for more methods.
        'IntegratedGradients',
        'Saliency',
        'InputXGradient',
        'Deconvolution',
        'ShapleyValueSampling',
        'GuidedBackprop',
    ]

    def __init__(
        self,
        attribution_method: Union[str, Any],
        **kwargs,
    ):
        super().__init__()

        import captum.attr

        if isinstance(attribution_method, str):
            self.attribution_method_class = getattr(
                captum.attr,
                attribution_method,
            )
        else:
            self.attribution_method_class = attribution_method

        if not self._is_supported_attribution_method():
            raise ValueError(f"{self.__class__.__name__} does not support "
                             f"attribution method "
                             f"{self.attribution_method_class.__name__}")

        if kwargs.get('internal_batch_size', 1) != 1:
            warnings.warn("Overriding 'internal_batch_size' to 1")

        if 'internal_batch_size' in self._get_attribute_parameters():
            kwargs['internal_batch_size'] = 1

        self.kwargs = kwargs

    def _get_mask_type(self) -> MaskLevelType:
        r"""Based on the explainer config, return the mask type."""
        node_mask_type = self.explainer_config.node_mask_type
        edge_mask_type = self.explainer_config.edge_mask_type
        if node_mask_type is not None and edge_mask_type is not None:
            mask_type = MaskLevelType.node_and_edge
        elif node_mask_type is not None:
            mask_type = MaskLevelType.node
        elif edge_mask_type is not None:
            mask_type = MaskLevelType.edge
        else:
            raise ValueError("Neither node mask type nor "
                             "edge mask type is specified.")
        return mask_type

    def _get_attribute_parameters(self) -> Dict[str, Any]:
        r"""Returns the attribute arguments."""
        signature = inspect.signature(self.attribution_method_class.attribute)
        return signature.parameters

    def _needs_baseline(self) -> bool:
        r"""Checks if the method needs a baseline."""
        parameters = self._get_attribute_parameters()
        if 'baselines' in parameters:
            param = parameters['baselines']
            if param.default is inspect.Parameter.empty:
                return True
        return False

    def _is_supported_attribution_method(self) -> bool:
        r"""Returns :obj:`True` if `self.attribution_method` is supported."""
        # This is redundant for now since all supported methods need a baseline
        if self._needs_baseline():
            return False
        elif self.attribution_method_class.__name__ in self.SUPPORTED_METHODS:
            return True
        return False

    def forward(
        self,
        model: torch.nn.Module,
        x: Union[Tensor, Dict[NodeType, Tensor]],
        edge_index: Union[Tensor, Dict[EdgeType, Tensor]],
        *,
        target: Tensor,
        index: Optional[Union[int, Tensor]] = None,
        **kwargs,
    ) -> Union[Explanation, HeteroExplanation]:

        mask_type = self._get_mask_type()

        # ShapleyValueSampling (and potentially other sampling-based methods)
        # cannot handle multiple target nodes at once because they expect
        # model output shape to match input batch size (1).
        # Gradient-based methods like IntegratedGradients work fine with
        # multiple nodes because gradients naturally handle multi-dimensional outputs.
        needs_per_node_loop = self.attribution_method_class.__name__ in [
            'ShapleyValueSampling',
        ]

        if needs_per_node_loop:
            # Determine number of nodes to explain
            if isinstance(x, dict):
                # Heterogeneous: sum all node counts
                num_nodes = sum(v.size(0) for v in x.values())
            else:
                num_nodes = x.size(0)

            # If index is None (all nodes) or multiple nodes, iterate one by one
            if index is None:
                # Explain all nodes - create index for all
                all_indices = torch.arange(num_nodes, device=x.device if not isinstance(x, dict) else next(iter(x.values())).device)
                return self._forward_multiple_nodes(
                    model, x, edge_index, target=target, index=all_indices,
                    mask_type=mask_type, **kwargs
                )
            elif isinstance(index, Tensor) and index.numel() > 1:
                return self._forward_multiple_nodes(
                    model, x, edge_index, target=target, index=index,
                    mask_type=mask_type, **kwargs
                )

        return self._forward_single(
            model, x, edge_index, target=target, index=index,
            mask_type=mask_type, **kwargs
        )

    def _forward_multiple_nodes(
        self,
        model: torch.nn.Module,
        x: Union[Tensor, Dict[NodeType, Tensor]],
        edge_index: Union[Tensor, Dict[EdgeType, Tensor]],
        *,
        target: Tensor,
        index: Tensor,
        mask_type: MaskLevelType,
        **kwargs,
    ) -> Union[Explanation, HeteroExplanation]:
        """Handle explanation for multiple nodes by iterating over each."""
        import time as _time
        node_masks = []
        edge_masks = []
        num_nodes = len(index)

        print_progress = num_nodes > 5
        if print_progress:
            print(f"    ShapleyValueSampling: explaining {num_nodes} nodes one-by-one...", flush=True)

        _loop_start = _time.time()
        for i, node_idx in enumerate(index):
            _node_start = _time.time()
            if print_progress:
                elapsed = _node_start - _loop_start
                if i > 0:
                    eta = elapsed / i * (num_nodes - i)
                    print(f"      [{i + 1}/{num_nodes}] node {node_idx.item()}  "
                          f"(elapsed {elapsed:.0f}s, ETA {eta:.0f}s)", flush=True)
                else:
                    print(f"      [{i + 1}/{num_nodes}] node {node_idx.item()}", flush=True)

            single_idx = node_idx.unsqueeze(0) if node_idx.dim() == 0 else node_idx
            explanation = self._forward_single(
                model, x, edge_index,
                target=target,
                index=single_idx,
                mask_type=mask_type,
                **kwargs
            )
            if isinstance(explanation, Explanation):
                # Use getattr to safely access masks (may not exist as attributes)
                node_mask = getattr(explanation, 'node_mask', None)
                edge_mask = getattr(explanation, 'edge_mask', None)
                if node_mask is not None:
                    node_masks.append(node_mask)
                if edge_mask is not None:
                    edge_masks.append(edge_mask)
            else:
                # HeteroExplanation - just return first for now
                # TODO: proper handling for hetero multi-node
                return explanation

        # Aggregate masks: sum across explained nodes
        if node_masks:
            node_mask = torch.stack(node_masks, dim=0).sum(dim=0)
        else:
            node_mask = None

        if edge_masks:
            edge_mask = torch.stack(edge_masks, dim=0).sum(dim=0)
        else:
            edge_mask = None

        return Explanation(node_mask=node_mask, edge_mask=edge_mask)

    def _forward_single(
        self,
        model: torch.nn.Module,
        x: Union[Tensor, Dict[NodeType, Tensor]],
        edge_index: Union[Tensor, Dict[EdgeType, Tensor]],
        *,
        target: Tensor,
        index: Optional[Union[int, Tensor]],
        mask_type: MaskLevelType,
        **kwargs,
    ) -> Union[Explanation, HeteroExplanation]:
        """Handle explanation for a single node (or all nodes if index is None)."""
        inputs, add_forward_args = to_captum_input(
            x,
            edge_index,
            mask_type,
            *kwargs.values(),
        )

        if isinstance(x, dict):  # Heterogeneous GNN:
            metadata = (list(x.keys()), list(edge_index.keys()))
            captum_model = CaptumHeteroModel(
                model,
                mask_type,
                index,
                metadata,
                self.model_config,
            )
        else:  # Homogeneous GNN:
            metadata = None
            captum_model = CaptumModel(
                model,
                mask_type,
                index,
                self.model_config,
            )

        self.attribution_method_instance = self.attribution_method_class(
            captum_model)

        # In Captum, the target is the class index for which the attribution is
        # computed. Within CaptumModel, we transform the binary classification
        # into a multi-class classification task.
        if self.model_config.mode == ModelMode.regression:
            captum_target = None
        elif index is not None:
            # Get the target for this specific node
            if isinstance(index, int):
                captum_target = target[index]
            elif index.numel() == 1:
                captum_target = target[index.item()]
            else:
                captum_target = target[index]
        else:
            captum_target = target

        attributions = self.attribution_method_instance.attribute(
            inputs=inputs,
            target=captum_target,
            additional_forward_args=add_forward_args,
            **self.kwargs,
        )

        node_mask, edge_mask = convert_captum_output(
            attributions,
            mask_type,
            metadata,
        )

        if self.attribution_method_class.__name__ == 'ShapleyValueSampling':
            # remove leading batch dimension of size 1
            if node_mask is not None and node_mask.ndim == 3 and node_mask.size(0) == 1:
                node_mask = node_mask.squeeze(0)
            if edge_mask is not None and edge_mask.ndim == 3 and edge_mask.size(0) == 1:
                edge_mask = edge_mask.squeeze(0)

        if not isinstance(x, dict):
            return Explanation(node_mask=node_mask, edge_mask=edge_mask)

        explanation = HeteroExplanation()
        explanation.set_value_dict('node_mask', node_mask)
        explanation.set_value_dict('edge_mask', edge_mask)
        return explanation

    def supports(self) -> bool:
        node_mask_type = self.explainer_config.node_mask_type
        if node_mask_type not in [None, MaskType.attributes]:
            logging.error(f"'{self.__class__.__name__}' expects "
                          f"'node_mask_type' to be 'None' or 'attributes' "
                          f"(got '{node_mask_type.value}')")
            return False

        return_type = self.model_config.return_type
        if (self.model_config.mode == ModelMode.binary_classification
                and return_type != ModelReturnType.probs):
            logging.error(f"'{self.__class__.__name__}' expects "
                          f"'return_type' to be 'probs' for binary "
                          f"classification tasks (got '{return_type.value}')")
            return False

        # TODO (ramona) Confirm that output type is valid.
        return True
