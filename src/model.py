"""Neural network model: entity embeddings + MLP for tabular regression.

Entity embeddings (Guo & Berkhahn, 2016) let the network learn a dense
representation for every categorical level, which is the standard deep-learning
approach for tabular data and a meaningful upgrade over one-hot + MLP.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .config import Config


class EmbeddingMLP(nn.Module):
    def __init__(
        self,
        n_numeric: int,
        cardinalities: list[int],
        cfg: Config,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(card, min(cfg.max_emb_dim, max(1, (card + 1) // 2)))
                for card in cardinalities
            ]
        )
        emb_dim = sum(e.embedding_dim for e in self.embeddings)
        self.emb_dropout = nn.Dropout(cfg.emb_dropout)

        self.num_bn = nn.BatchNorm1d(n_numeric) if n_numeric > 0 else None

        layers: list[nn.Module] = []
        in_dim = n_numeric + emb_dim
        for hidden in cfg.hidden_dims:
            layers += [
                nn.Linear(in_dim, hidden),
                nn.BatchNorm1d(hidden),
                nn.ReLU(),
                nn.Dropout(cfg.dropout),
            ]
            in_dim = hidden
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        if self.num_bn is not None:
            x_num = self.num_bn(x_num)
        parts = [x_num] + [
            emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)
        ]
        x = torch.cat(parts, dim=1)
        return self.mlp(self.emb_dropout(x)).squeeze(-1)
