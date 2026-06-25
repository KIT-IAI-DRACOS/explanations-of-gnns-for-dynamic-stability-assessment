import torch
import torch.nn as nn
from ..convolutions.dbgnn_conv import DBGNNConv
from torch_geometric.nn import global_mean_pool, global_max_pool, global_add_pool


class DBGNNModel(nn.Module):
    """
    DBGNN-based graph neural network model with configurable layers, pooling, 
    and activation functions.

    Args:
        num_layers (int): Number of DBGNNConv layers.
        in_channels_n (int): Input node feature dimensions.
        out_channels_n (int): Output node feature dimensions.
        hidden_channels_n (int): Hidden node feature dimensions.
        in_channels_e (int): Input edge feature dimensions.
        hidden_channels_e (int): Hidden edge feature dimensions.
        num_classes (int): Number of output classes.
        num_steps (int): Number of update steps.
        activation_name_n (str): Node activation function name.
        activation_name_e (str): Edge activation function name.
        dropout_n_in_lay (float): Dropout rate for node input layers.
        dropout_e_in_lay (float): Dropout rate for edge input layers.
        dropout_n_after_lay (float): Dropout rate after node layers.
        dropout_e_after_lay (float): Dropout rate after edge layers.
        dropout_final (float): Dropout rate for final layer.
        skip_connection_n (bool): Use skip connections for nodes.
        skip_connection_e (bool): Use skip connections for edges.
        Δ (float): Hyperparameter for DBGNNConv.
        dense_after_linDB (int): Dimension of dense layer after LinDB layers.
        final_linear_layer (bool): Add a final linear layer.
        final_sigmoid_layer (bool): Add a final sigmoid layer.
        bias_zero (bool): Initialize biases to zero.
        scale_features (bool): Scale features during training.
    """
    def __init__(
        self,
        num_layers: int,
        in_channels_n: int,
        out_channels_n: int,
        hidden_channels_n: int,
        in_channels_e: int,
        hidden_channels_e: int,
        num_steps: int,
        activation_name_n: str,
        activation_name_e: str,
        dropout_n_in_lay: float,
        dropout_e_in_lay: float,
        dropout_n_after_lay: float,
        dropout_e_after_lay: float,
        dropout_final: float,
        skip_connection_n: bool,
        skip_connection_e: bool,
        Δ: float,
        dense_after_linDB: int,
        pool: bool = False, 
        final_linear_layer: bool = True,
        final_sigmoid_layer: bool = False,
        bias_zero: bool = False,
        scale_features: bool = False,
        graph_task_type: str = "node",
        num_classes: int = 1,  # Always 1 for regression
    ):
        super(DBGNNModel, self).__init__()

        self.final_linear_layer = final_linear_layer
        self.final_sigmoid_layer = final_sigmoid_layer

        self.dbgnn_conv = DBGNNConv(
            in_channels_n=in_channels_n,
            hidden_channels_n=hidden_channels_n,
            out_channels_n=out_channels_n,
            in_channels_e=in_channels_e,
            hidden_channels_e=hidden_channels_e,
            num_layers=num_layers,
            num_steps=num_steps,
            activation_name_n=activation_name_n,
            activation_name_e=activation_name_e,
            dropout_n_in_lay=dropout_n_in_lay,
            dropout_e_in_lay=dropout_e_in_lay,
            dropout_n_after_lay=dropout_n_after_lay,
            dropout_e_after_lay=dropout_e_after_lay,
            dropout_final=dropout_final,
            Δ=Δ,
            skip_connection_n=skip_connection_n,
            skip_connection_e=skip_connection_e,
            dense_after_linDB=dense_after_linDB,
            bias_zero=bias_zero,
            scale_features=scale_features,
        )


        # Final linear layer
        if final_linear_layer:
            self.end_linear = nn.Linear(out_channels_n, num_classes)
            if bias_zero:
                self.end_linear.bias.data.fill_(0)
        else:
            self.end_linear = None

        # Pooling function
        if pool:
            self.pool_fn = global_mean_pool  # Default to mean pooling
        else:
            self.pool_fn = None

        # Final sigmoid layer (disabled for regression)
        self.final_sigmoid = None

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor = None,
        return_intermediate: bool = False,
    ) -> torch.Tensor:
        """
        Forward pass for the DBGNNModel.

        Args:
            x (Tensor): Node features.
            edge_index (Tensor): Edge indices.
            edge_attr (Tensor): Edge attributes.
            batch (Tensor): Batch indices for pooling.
            return_intermediate (bool): Whether to return intermediate results.

        Returns:
            Tensor or (Tensor, list): Output predictions, and optionally intermediate results.
        """
        intermediate_results = [x]
        if return_intermediate:
            x, intermediate_n, intermediate_e = self.dbgnn_conv(x, edge_index, edge_attr, return_intermediate=True)
            intermediate_results.extend(intermediate_n)
        else:
            x = self.dbgnn_conv(x, edge_index, edge_attr)

        # DBGNNConv outputs (out_channels_n, num_nodes) due to transpose
        # We need to transpose it back to (num_nodes, out_channels_n) for proper processing
        x = x.T

        # Pooling
        if self.pool_fn is not None:
            if batch is None:
                raise ValueError("Batch indices required for pooling.")
            x = self.pool_fn(x, batch)

        # Final layers
        if self.end_linear is not None:
            x = self.end_linear(x)


        if return_intermediate:
            return x, intermediate_results
        else:
            return x
