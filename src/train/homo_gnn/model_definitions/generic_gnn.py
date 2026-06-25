import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GraphConv, GATConv, GATv2Conv, TAGConv, global_mean_pool, global_max_pool, global_add_pool

class GNNModelGeneric(nn.Module):
    """
    Generic Graph Neural Network model (GCN, GAT, GATv2, TAG).
    
    Fixes:
    - Handles num_layers=1 for GAT correctly (no dimension mismatch).
    - Uses concat=False for the last GAT layer to merge heads (keeping dim = hidden_channels).
    - Prevents passing edge_attr to TAG/GCN (which would crash).
    - Properly implements return_intermediate and final_sigmoid.
    """
    def __init__(
        self,
        num_layers,
        in_channels,
        hidden_channels,
        layer_type,
        activation='relu',
        dropout=0.0,
        linear_layer_after_conv=False,
        ll_after_conv_dim=16,
        final_linear_layer=False,
        final_sigmoid_layer=True,
        pool="mean",
        # GAT-specific parameters
        heads=8,
        add_self_loops=True,
        edge_dim=None, # Changed default to None for clarity
        v2=True,       # Defaulting to True per your preference
        # TAG-specific parameters
        K=3,
    ):
        super().__init__()
        
        self.dropout = dropout
        self.linear_layer_after_conv = linear_layer_after_conv
        self.final_linear_layer = final_linear_layer
        self.final_sigmoid_layer = final_sigmoid_layer
        self.layer_type = layer_type.lower()
        self.num_layers = num_layers
        
        # --- Activation ---
        activation = activation.lower()
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'leakyrelu':
            self.activation = nn.LeakyReLU()
        elif activation == 'elu':
            self.activation = nn.ELU()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        else:
            self.activation = nn.ReLU()
        
        # --- Pooling ---
        pool = (pool or "").lower()
        if pool == "mean":
            self.pool_fn = global_mean_pool
        elif pool == "max":
            self.pool_fn = global_max_pool
        elif pool == "sum":
            self.pool_fn = global_add_pool
        elif pool in ("", "none", None, False):
            self.pool_fn = None
        else:
            raise ValueError(f"Unknown pooling method: {pool}")
        
        # --- Layer Construction ---
        self.convlist = nn.ModuleList()
        
        if self.layer_type == 'gcn':
            self.convlist.append(GraphConv(in_channels, hidden_channels))
            for _ in range(1, num_layers):
                self.convlist.append(GraphConv(hidden_channels, hidden_channels))
                
        elif self.layer_type == 'tag':
            self.convlist.append(TAGConv(in_channels, hidden_channels, K=K))
            for _ in range(1, num_layers):
                self.convlist.append(TAGConv(hidden_channels, hidden_channels, K=K))
                
        elif self.layer_type in ['gat', 'gatv2']:
            # Select Class
            GATLayer = GATv2Conv if (v2 or self.layer_type == 'gatv2') else GATConv
            
            # --- Case 1: Single Layer Model ---
            if num_layers == 1:
                self.convlist.append(
                    GATLayer(
                        in_channels,
                        out_channels=hidden_channels,
                        heads=heads,
                        concat=False, # Average heads to ensure output dim is exactly hidden_channels
                        dropout=dropout,
                        add_self_loops=add_self_loops,
                        edge_dim=edge_dim,
                    )
                )
            
            # --- Case 2: Multi-Layer Model ---
            else:
                # 1. Input Layer
                self.convlist.append(
                    GATLayer(
                        in_channels,
                        out_channels=hidden_channels,
                        heads=heads,
                        concat=True, # Stack heads: output is hidden * heads
                        dropout=dropout,
                        add_self_loops=add_self_loops,
                        edge_dim=edge_dim,
                    )
                )
                
                # 2. Hidden Layers (Inputs are hidden*heads)
                for _ in range(1, num_layers - 1):
                    self.convlist.append(
                        GATLayer(
                            hidden_channels * heads,
                            out_channels=hidden_channels,
                            heads=heads,
                            concat=True,
                            dropout=dropout,
                            add_self_loops=add_self_loops,
                            edge_dim=edge_dim,
                        )
                    )
                
                # 3. Final GAT Layer (Inputs are hidden*heads -> Output hidden)
                self.convlist.append(
                    GATLayer(
                        hidden_channels * heads,
                        out_channels=hidden_channels,
                        heads=heads,
                        concat=False, # Average heads to restore dimension to hidden_channels
                        dropout=dropout,
                        add_self_loops=add_self_loops,
                        edge_dim=edge_dim,
                    )
                )

        # --- Post-Conv Layers ---
        if self.linear_layer_after_conv:
            self.ll_after_conv = nn.Linear(hidden_channels, ll_after_conv_dim)
            self._post_conv_dim = ll_after_conv_dim
        else:
            self._post_conv_dim = hidden_channels
        
        # Final Linear
        if self.final_linear_layer:
            self.linear_layer = nn.Linear(self._post_conv_dim, 1)

    def forward(self, x, edge_index=None, edge_attr=None, batch=None, return_intermediate=False):
        intermediate = [x]
        
        for i, conv in enumerate(self.convlist):
            # LOGIC FIX: Only pass edge_attr to GAT/GATv2
            if self.layer_type in ['gat', 'gatv2'] and edge_attr is not None:
                x = conv(x, edge_index, edge_attr)
            else:
                # TAGConv and GCN usually don't support multi-dim edge features in PyG
                x = conv(x, edge_index)
            
            # Apply activation/dropout to all except the very last conv layer? 
            # Usually GNNs apply activation after every hop.
            # If this is the last CONV layer, we still usually apply activation 
            # unless it's the absolute final output of the network (no linear layers).
            # Given your structure has linear layers after, we apply act/dropout here.
            
            if i < self.num_layers - 1:
                x = self.activation(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
            
            intermediate.append(x)
            
        # --- Linear Layer After Conv ---
        if self.linear_layer_after_conv:
            x = self.ll_after_conv(x)
            x = self.activation(x) # Usually want activation here too
            intermediate.append(x)
        
        # --- Pooling ---
        if self.pool_fn is not None:
            if batch is None:
                # Fallback for batchless input (single graph)
                batch = x.new_zeros(x.size(0), dtype=torch.long)
            x = self.pool_fn(x, batch)
            intermediate.append(x)
        
        # --- Final Linear ---
        if self.final_linear_layer:
            x = self.linear_layer(x)
            intermediate.append(x)
            
        # --- Final Sigmoid ---
        if self.final_sigmoid_layer:
            x = torch.sigmoid(x)
            intermediate.append(x)

        if return_intermediate:
            return x, intermediate
        
        return x