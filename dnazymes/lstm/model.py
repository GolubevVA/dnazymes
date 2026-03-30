from __future__ import annotations

import torch
from torch import nn

from .config import LSTMModelConfig


class LSTMLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, config: LSTMModelConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(vocab_size, config.emb_dim, padding_idx=0)
        self.recurrent = nn.LSTM(
            input_size=config.emb_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.output_head = nn.Linear(config.hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.embedding(x)
        hidden, _ = self.recurrent(hidden)
        return self.output_head(hidden)
