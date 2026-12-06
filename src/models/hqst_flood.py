"""Classical GRU+GNN fusion model (Classical-ST-Flood).

Architecture per sample (nodes):
- Temporal encoder: GRU applied per-node sequences -> temporal embedding (T_dim)
- Spatial encoder: GCN applied to node static features (or aggregated temporal stats) -> spatial embedding (S_dim)
- Fusion: concat(temporal, spatial) -> MLP -> per-node logit

This file implements `HQSTFlood` as a PyTorch module.
"""
from typing import Optional
import torch
import torch.nn as nn

try:
    from torch_geometric.nn import GCNConv
except Exception:
    GCNConv = None

from src.models.gru import GRUEncoder


class HQSTFlood(nn.Module):
    def __init__(self, seq_feat_dim: int, static_feat_dim: int, temp_hidden: int = 64, gnn_hidden: int = 64, fusion_hidden: int = 64):
        super().__init__()
        if GCNConv is None:
            raise ImportError('torch_geometric is required for HQSTFlood')

        # temporal encoder (GRU per node)
        self.temporal = GRUEncoder(input_dim=seq_feat_dim, hidden_dim=temp_hidden, num_layers=1, bidirectional=False)

        # spatial encoder (GCN)
        self.gcn1 = GCNConv(static_feat_dim, gnn_hidden)
        self.gcn2 = GCNConv(gnn_hidden, gnn_hidden)

        # fusion classifier
        fused_dim = self.temporal.hidden_dim + gnn_hidden
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(fusion_hidden, 1)
        )

    def forward(self, seqs: torch.Tensor, static_x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        seqs: (num_nodes, seq_len, seq_feat_dim)
        static_x: (num_nodes, static_feat_dim)
        edge_index: (2, E) LongTensor

        Returns logits: (num_nodes,)
        """
        # temporal embedding: process all node sequences as a batch
        # GRUEncoder expects input shape (batch, seq_len, input_dim)
        temp_emb = self.temporal(seqs)  # (num_nodes, temp_hidden)

        # spatial embedding via GCN
        h = self.gcn1(static_x, edge_index)
        h = torch.relu(h)
        h = self.gcn2(h, edge_index)
        h = torch.relu(h)  # (num_nodes, gnn_hidden)

        # fuse per-node
        fused = torch.cat([temp_emb, h], dim=1)
        logits = self.fusion(fused).squeeze(-1)
        return logits
