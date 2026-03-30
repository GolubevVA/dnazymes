from __future__ import annotations

import torch
from torch import nn

from .data.datasets import SequenceTokenizer


@torch.no_grad()
def sample_sequence(
    model: nn.Module,
    tokenizer: SequenceTokenizer,
    *,
    device: str,
    max_len: int,
    temperature: float = 1.0,
    top_k: int | None = 10,
) -> str:
    model.eval()
    x = torch.tensor([[tokenizer.bos_token_id]], dtype=torch.long, device=device)
    sampled_token_ids: list[int] = []

    for _ in range(max_len):
        logits = model(x)[:, -1, :]
        logits = logits / max(1e-6, float(temperature))

        if top_k is not None:
            values, indices = torch.topk(logits, k=min(top_k, logits.size(-1)))
            probabilities = torch.softmax(values, dim=-1)
            next_token_id = indices[0, torch.multinomial(probabilities[0], 1)].item()
        else:
            probabilities = torch.softmax(logits, dim=-1)
            next_token_id = torch.multinomial(probabilities[0], 1).item()

        if next_token_id == tokenizer.eos_token_id:
            break
        sampled_token_ids.append(next_token_id)
        x = torch.cat([x, torch.tensor([[next_token_id]], dtype=torch.long, device=device)], dim=1)

    return tokenizer.decode(sampled_token_ids)
