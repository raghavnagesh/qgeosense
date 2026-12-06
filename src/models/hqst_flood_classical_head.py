import torch
import torch.nn as nn
from src.models.gru import GRUEncoder
from torch_geometric.nn import GCNConv


class HQSTFloodClassicalHead(nn.Module):
    def __init__(self, seq_feat_dim: int = 5, static_feat_dim: int = 3, temporal_hidden: int = 32, spatial_hidden: int = 32):
        super().__init__()
        self.temporal_encoder = GRUEncoder(input_dim=seq_feat_dim, hidden_dim=temporal_hidden)

        self.conv1 = GCNConv(static_feat_dim, spatial_hidden)
        self.conv2 = GCNConv(spatial_hidden, spatial_hidden)

        fusion_dim = temporal_hidden + spatial_hidden
        # small MLP head with hidden size 4 (param count similar to quantum head)
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 4),
            nn.ReLU(),
            nn.Linear(4, 1)
        )

    def forward(self, seqs, static_x, edge_index):
        t_emb = self.temporal_encoder(seqs)
        x = torch.relu(self.conv1(static_x, edge_index))
        x = torch.relu(self.conv2(x, edge_index))
        fusion = torch.cat([t_emb, x], dim=-1)
        logits = self.head(fusion).squeeze(-1)
        return logits
