"""GRU temporal encoder and classifier for per-node sequences."""
from typing import Tuple
import torch
import torch.nn as nn


class GRUEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 1, bidirectional: bool = False, dropout: float = 0.0):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout, bidirectional=bidirectional)
        self.hidden_dim = hidden_dim * (2 if bidirectional else 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_dim)
        out, h = self.gru(x)  # out: (batch, seq_len, hidden*dirs)
        # use last time-step output as embedding
        emb = out[:, -1, :]
        return emb


class GRUClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 1, bidirectional: bool = False, dropout: float = 0.1):
        super().__init__()
        self.encoder = GRUEncoder(input_dim, hidden_dim, num_layers=num_layers, bidirectional=bidirectional, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.Linear(self.encoder.hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.encoder(x)
        logits = self.classifier(emb).squeeze(-1)
        return logits
