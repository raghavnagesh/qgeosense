"""Fusion model replacing the classical fusion head with a 4-qubit quantum head.

Uses the GRU temporal encoder and a small GCN spatial encoder, then fuses
their embeddings per-node and sends the fusion vector through a `QuantumLayer`.
"""
import torch
import torch.nn as nn
try:
    from src.models.gru import GRUEncoder
except Exception:
    import sys
    project_root = __file__.rsplit('/', 3)[0]
    if project_root not in sys.path:
        sys.path.append(project_root)
    from src.models.gru import GRUEncoder

from torch_geometric.nn import GCNConv
from .quantum_layer import QuantumLayer


class HQSTFloodQuantum(nn.Module):
    def __init__(self, seq_feat_dim: int = 5, static_feat_dim: int = 3, temporal_hidden: int = 64, spatial_hidden: int = 64, n_qubits: int = 4, n_layers: int = 3):
        super().__init__()
        self.temporal_encoder = GRUEncoder(input_dim=seq_feat_dim, hidden_dim=temporal_hidden)

        self.conv1 = GCNConv(static_feat_dim, spatial_hidden)
        self.conv2 = GCNConv(spatial_hidden, spatial_hidden)

        fusion_dim = temporal_hidden + spatial_hidden
        self.quantum_head = QuantumLayer(fusion_dim, n_qubits=n_qubits, n_layers=n_layers)

    def forward(self, seqs, static_x, edge_index):
        # seqs: (num_nodes, seq_len, seq_feat_dim)
        # static_x: (num_nodes, static_feat_dim)
        # edge_index: torch.LongTensor
        t_emb = self.temporal_encoder(seqs)  # expect (num_nodes, temporal_hidden)

        x = torch.relu(self.conv1(static_x, edge_index))
        x = torch.relu(self.conv2(x, edge_index))  # (num_nodes, spatial_hidden)

        fusion = torch.cat([t_emb, x], dim=-1)  # (num_nodes, fusion_dim)
        logits = self.quantum_head(fusion)  # (num_nodes,)
        return logits
