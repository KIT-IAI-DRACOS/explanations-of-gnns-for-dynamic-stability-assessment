import torch
import torch.nn as nn
from torch_geometric.nn import TAGConv
from src.core.building_blocks.activations import Activations

class TAGConvModule(nn.Module):
    """
    A wrapper module for a TAGConv layer with activation and dropout.

    Args:
        input_channels (int): Number of input features.
        hidden_channels (int): Number of output features.
        activation_name (str): Name of the activation function.
        K (int): Number of hops (polynomial order) for TAGConv.
        dropout (float): Dropout probability (0 disables dropout).
        activation_kwargs: Additional keyword arguments for the activation function.
    """
    def __init__(self, input_channels: int, hidden_channels: int, activation_name: str, K: int, dropout: float = 0.0, **activation_kwargs):
        super().__init__()
        self.activation = Activations(activation_name, **activation_kwargs)
        self.conv = TAGConv(input_channels, hidden_channels, K=K)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr=None, batch=None) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x (Tensor): Node features.
            edge_index (Tensor): Edge indices.
            edge_attr (Tensor, optional): Edge attributes (unused).
            batch (Tensor, optional): Batch vector (unused).

        Returns:
            Tensor: Output node features.
        """
        x = self.conv(x.float(), edge_index=edge_index)
        x = self.dropout(x)
        return self.activation(x)
