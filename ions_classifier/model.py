from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .config import IonsModelConfig


class SafeBatchNorm1d(nn.BatchNorm1d):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and x.dim() >= 2 and x.size(0) <= 1:
            return F.batch_norm(
                x,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                training=False,
                momentum=0.0,
                eps=self.eps,
            )
        return super().forward(x)


class MLPClassifier(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, config: IonsModelConfig):
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim, dropout in zip(config.hidden_dims, config.dropouts, strict=True):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if config.use_batch_norm:
                layers.append(SafeBatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.output_head = nn.Linear(prev_dim, output_dim)

    def forward_to_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward_from_embeddings_to_logits(self, emb: torch.Tensor) -> torch.Tensor:
        return self.output_head(emb)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_to_embeddings(x)
        return self.forward_from_embeddings_to_logits(x)
