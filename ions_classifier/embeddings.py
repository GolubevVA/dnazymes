from __future__ import annotations

import warnings

import torch
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

from .config import HyenaEmbeddingConfig


class HyenaDNAEmbedder:
    def __init__(self, config: HyenaEmbeddingConfig, *, device: str):
        self.config = config
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(config.checkpoint, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(config.checkpoint, trust_remote_code=True).to(device)
        self.model.eval()
        warnings.filterwarnings(
            "ignore",
            message=r"An output with one or more elements was resized.*",
            category=UserWarning,
        )

    @torch.no_grad()
    def embed_meanpool(self, batch_sequences: list[str]) -> torch.Tensor:
        tokenized = self.tokenizer(batch_sequences, return_tensors="pt", padding=True, truncation=True)
        tokenized = {key: value.to(self.device) for key, value in tokenized.items()}
        outputs = self.model(**tokenized)
        hidden = outputs.last_hidden_state
        attention_mask = tokenized.get("attention_mask")
        if attention_mask is None:
            pooled = hidden.mean(dim=1)
        else:
            attention_mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * attention_mask).sum(dim=1) / attention_mask.sum(dim=1).clamp(min=1.0)
        return pooled.detach().to(torch.float32).cpu()

    def embed_sequences(
        self,
        sequences: list[str],
        *,
        batch_size: int | None = None,
        show_progress: bool = False,
        desc: str | None = None,
    ) -> torch.Tensor:
        effective_batch_size = int(batch_size or self.config.batch_size)
        outputs: list[torch.Tensor] = []
        ranges = range(0, len(sequences), effective_batch_size)
        iterator = tqdm(ranges, desc=desc or "Embedding", leave=False) if show_progress else ranges
        for start in iterator:
            batch = sequences[start : start + effective_batch_size]
            outputs.append(self.embed_meanpool(batch))
        if not outputs:
            return torch.empty((0, 0), dtype=torch.float32)
        return torch.cat(outputs, dim=0)
