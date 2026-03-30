from __future__ import annotations

import inspect

import torch
from torch import nn

from .config import TransformerModelConfig


class TransformerLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, config: TransformerModelConfig, *, pad_token_id: int = 0):
        super().__init__()
        if config.emb_dim % config.num_heads != 0:
            raise ValueError("emb_dim must be divisible by num_heads for the transformer model.")

        self.config = config
        self.pad_token_id = pad_token_id
        self.token_embedding = nn.Embedding(vocab_size, config.emb_dim, padding_idx=pad_token_id)
        self.position_embedding = nn.Embedding(config.max_len, config.emb_dim)
        self.dropout = nn.Dropout(config.dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.emb_dim,
            nhead=config.num_heads,
            dim_feedforward=config.ff_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        encoder_kwargs = {"num_layers": config.num_layers}
        transformer_encoder_signature = inspect.signature(nn.TransformerEncoder)
        if "enable_nested_tensor" in transformer_encoder_signature.parameters:
            encoder_kwargs["enable_nested_tensor"] = False
        if "mask_check" in transformer_encoder_signature.parameters:
            encoder_kwargs["mask_check"] = False
        self.encoder = nn.TransformerEncoder(encoder_layer, **encoder_kwargs)
        self.final_norm = nn.LayerNorm(config.emb_dim)
        self.output_head = nn.Linear(config.emb_dim, vocab_size)

    def _build_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = x.shape
        if seq_len > self.config.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds configured max_len={self.config.max_len}.")

        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, seq_len)
        hidden = self.token_embedding(x) + self.position_embedding(positions)
        hidden = self.dropout(hidden)

        causal_mask = self._build_causal_mask(seq_len, x.device)
        padding_mask = x.eq(self.pad_token_id)
        hidden = self.encoder(hidden, mask=causal_mask, src_key_padding_mask=padding_mask)
        hidden = self.final_norm(hidden)
        return self.output_head(hidden)
