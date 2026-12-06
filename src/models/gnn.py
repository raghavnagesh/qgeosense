"""Simple GNN baseline using GCNConv (PyTorch Geometric)."""
from typing import Optional
import torch
import torch.nn as nn

try:
    from torch_geometric.nn import GCNConv
except Exception:
    # allow import failure at analysis time; runtime will need PyG
    GCNConv = None


class GCNBaseline(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 64, out_channels: int = 1):
        super().__init__()
        if GCNConv is None:
            raise ImportError('torch_geometric is required for GCNBaseline')
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.lin = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        # x: [num_nodes, in_channels]
        h = self.conv1(x, edge_index)
        h = torch.relu(h)
        h = self.conv2(h, edge_index)
        h = torch.relu(h)
        out = self.lin(h).squeeze(-1)
        return out
