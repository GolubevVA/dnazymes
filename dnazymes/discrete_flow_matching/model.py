from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import DiscreteFlowMatchingFlowConfig, DiscreteFlowMatchingModelConfig


class GaussianFourierProjection(nn.Module):
    def __init__(self, embed_dim: int, scale: float = 30.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(embed_dim // 2) * scale, requires_grad=False)

    def forward(self, t: Tensor) -> Tensor:
        projected = t[:, None] * self.weight[None, :] * 2 * math.pi
        return torch.cat([torch.sin(projected), torch.cos(projected)], dim=-1)


class Dense(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(x)


class StochasticDepth(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.drop_prob <= 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0:
            mask = mask / keep_prob
        return x * mask


class Rotary(nn.Module):
    def __init__(self, dim: int, base: int = 10_000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.seq_len_cached: int | None = None
        self.cos_cached: Tensor | None = None
        self.sin_cached: Tensor | None = None

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        seq_len = x.shape[1]
        if seq_len != self.seq_len_cached or self.cos_cached is None or self.sin_cached is None:
            self.seq_len_cached = seq_len
            positions = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
            freqs = torch.einsum("i,j->ij", positions, self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1).to(x.device)
            cos = emb.cos()[None, :, None, None, :]
            sin = emb.sin()[None, :, None, None, :]
            self.cos_cached = cos.repeat(1, 1, 3, 1, 1)
            self.sin_cached = sin.repeat(1, 1, 3, 1, 1)
            self.cos_cached[:, :, 2, :, :].fill_(1.0)
            self.sin_cached[:, :, 2, :, :].fill_(0.0)
        return self.cos_cached, self.sin_cached


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    cos = cos[0, :, 0, 0, : cos.shape[-1] // 2]
    sin = sin[0, :, 0, 0, : sin.shape[-1] // 2]
    cos = torch.repeat_interleave(cos, 2, dim=-1)[:, None, :]
    sin = torch.repeat_interleave(sin, 2, dim=-1)[:, None, :]
    ro_dim = cos.shape[-1]
    return x[..., :ro_dim] * cos + _rotate_half(x[..., :ro_dim]) * sin


class LayerNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones([dim]))
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        x = F.layer_norm(x.float(), [self.dim])
        return x.to(self.weight.dtype) * self.weight[None, None, :]


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    @staticmethod
    def timestep_embedding(time: Tensor, dim: int, max_period: int = 10_000) -> Tensor:
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=time.device) / half)
        args = time[:, None].float() * freqs[None, :]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, time: Tensor) -> Tensor:
        return self.mlp(self.timestep_embedding(time, self.frequency_embedding_size))


class DDiTBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, cond_dim: int, mlp_ratio: int = 4, dropout: float = 0.1):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        self.n_heads = n_heads
        self.dim = dim
        self.dropout = dropout
        self.head_dim = dim // n_heads
        self.norm1 = LayerNorm(dim)
        self.qw = nn.Linear(dim, dim, bias=False)
        self.kw = nn.Linear(dim, dim, bias=False)
        self.vw = nn.Linear(dim, dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.norm2 = LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_ratio * dim, dim),
        )
        self.ada_ln = nn.Linear(cond_dim, 6 * dim)
        nn.init.zeros_(self.ada_ln.weight)
        nn.init.zeros_(self.ada_ln.bias)

    def forward(self, x: Tensor, rotary_cos_sin: tuple[Tensor, Tensor], c: Tensor) -> Tensor:
        batch_size, seq_len = x.shape[:2]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada_ln(c)[:, None].chunk(6, dim=2)

        x_skip = x
        x_mod = self.norm1(x) * (1 + scale_msa) + shift_msa
        q = self.qw(x_mod).view(batch_size, seq_len, self.n_heads, self.head_dim)
        k = self.kw(x_mod).view(batch_size, seq_len, self.n_heads, self.head_dim)
        v = self.vw(x_mod).view(batch_size, seq_len, self.n_heads, self.head_dim)
        cos, sin = rotary_cos_sin
        q = apply_rotary_emb(q.float(), cos.float(), sin.float()).to(x.dtype)
        k = apply_rotary_emb(k.float(), cos.float(), sin.float()).to(x.dtype)
        q, k, v = (item.transpose(1, 2) for item in (q, k, v))
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).contiguous().view(batch_size, seq_len, self.dim)
        x = x_skip + gate_msa * F.dropout(self.attn_out(attn), p=self.dropout, training=self.training)
        x_mod = self.norm2(x) * (1 + scale_mlp) + shift_mlp
        x = x + gate_mlp * F.dropout(self.mlp(x_mod), p=self.dropout, training=self.training)
        return x


class DDiTFinalLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int, cond_dim: int):
        super().__init__()
        self.norm = LayerNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, out_channels)
        self.ada_ln = nn.Linear(cond_dim, 2 * hidden_size)
        nn.init.zeros_(self.ada_ln.weight)
        nn.init.zeros_(self.ada_ln.bias)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        shift, scale = self.ada_ln(c)[:, None].chunk(2, dim=2)
        return self.linear(self.norm(x) * (1 + scale) + shift)


class TransformerDenoiser(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, cond_dim: int, n_heads: int, n_blocks: int, dropout: float):
        super().__init__()
        self.vocab_embed = nn.Embedding(vocab_size, hidden_size)
        self.time_embedding = TimestepEmbedder(hidden_size=cond_dim)
        self.rotary = Rotary(dim=hidden_size // n_heads)
        self.blocks = nn.ModuleList(
            [DDiTBlock(dim=hidden_size, n_heads=n_heads, cond_dim=cond_dim, dropout=dropout) for _ in range(n_blocks)]
        )
        self.output_layer = DDiTFinalLayer(hidden_size=hidden_size, out_channels=vocab_size, cond_dim=cond_dim)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        hidden = self.vocab_embed(x)
        cond = F.silu(self.time_embedding(t))
        rotary_cos_sin = self.rotary(hidden)
        for block in self.blocks:
            hidden = block(hidden, rotary_cos_sin, cond)
        return self.output_layer(hidden, cond)


def _build_cnn_dilation_schedule(*, num_layers: int, dilation_growth: int, max_dilation: int) -> tuple[int, ...]:
    dilations: list[int] = []
    current = 1
    for _ in range(num_layers):
        dilations.append(current)
        current = min(max_dilation, current * dilation_growth)
    return tuple(dilations)


class CNNFlowDenoiser(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int,
        num_cnn_stacks: int,
        dropout: float,
        kernel_size: int,
        dilation_growth: int,
        max_dilation: int,
        stochastic_depth_prob: float,
        time_embed_scale: float,
    ):
        super().__init__()
        self.alphabet_size = vocab_size
        stem_padding = (kernel_size - 1) // 2
        self.linear = nn.Conv1d(vocab_size, hidden_dim, kernel_size=kernel_size, padding=stem_padding)
        self.time_embedder = nn.Sequential(
            GaussianFourierProjection(embed_dim=hidden_dim, scale=time_embed_scale),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.dilations = _build_cnn_dilation_schedule(
            num_layers=5,
            dilation_growth=dilation_growth,
            max_dilation=max_dilation,
        )
        self.num_layers = len(self.dilations) * num_cnn_stacks
        base_layers = [
            nn.Conv1d(
                hidden_dim,
                hidden_dim,
                kernel_size=kernel_size,
                dilation=dilation,
                padding=((kernel_size - 1) // 2) * dilation,
            )
            for dilation in self.dilations
        ]
        self.convs = nn.ModuleList([copy.deepcopy(layer) for layer in base_layers for _ in range(num_cnn_stacks)])
        self.time_layers = nn.ModuleList([Dense(hidden_dim, hidden_dim) for _ in range(self.num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(self.num_layers)])
        drop_probs = torch.linspace(0.0, stochastic_depth_prob, steps=self.num_layers).tolist()
        self.stochastic_depth = nn.ModuleList([StochasticDepth(drop_prob=prob) for prob in drop_probs])
        self.final_conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, vocab_size, kernel_size=1),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        if x.ndim == 3:
            encoded = x
        else:
            encoded = F.one_hot(x.long(), num_classes=self.alphabet_size).float()
        time_emb = F.relu(self.time_embedder(t))
        feat = F.relu(self.linear(encoded.permute(0, 2, 1)))
        for index in range(self.num_layers):
            hidden = self.dropout(feat)
            hidden = hidden + self.time_layers[index](time_emb)[:, :, None]
            hidden = self.norms[index](hidden.permute(0, 2, 1))
            hidden = F.relu(self.convs[index](hidden.permute(0, 2, 1)))
            if hidden.shape == feat.shape:
                feat = feat + self.stochastic_depth[index](hidden)
            else:
                feat = hidden
        return self.final_conv(feat).permute(0, 2, 1)


@dataclass(frozen=True)
class ModelBundle:
    model: nn.Module
    vocabulary_size: int
    mask_token_id: int | None


def build_denoiser(
    *,
    base_vocab_size: int,
    model_config: DiscreteFlowMatchingModelConfig,
    flow_config: DiscreteFlowMatchingFlowConfig,
) -> ModelBundle:
    extra_token = 1 if flow_config.source_distribution == "mask" else 0
    total_vocab_size = base_vocab_size + extra_token
    mask_token_id = base_vocab_size if extra_token else None

    if model_config.denoiser == "cnn":
        model = CNNFlowDenoiser(
            vocab_size=total_vocab_size,
            hidden_dim=model_config.cnn_hidden_dim,
            num_cnn_stacks=model_config.cnn_num_stacks,
            dropout=model_config.dropout,
            kernel_size=model_config.cnn_kernel_size,
            dilation_growth=model_config.cnn_dilation_growth,
            max_dilation=model_config.cnn_max_dilation,
            stochastic_depth_prob=model_config.cnn_stochastic_depth_prob,
            time_embed_scale=model_config.cnn_time_embed_scale,
        )
    elif model_config.denoiser == "transformer":
        model = TransformerDenoiser(
            vocab_size=total_vocab_size,
            hidden_size=model_config.transformer_hidden_size,
            cond_dim=model_config.transformer_cond_dim,
            n_heads=model_config.transformer_n_heads,
            n_blocks=model_config.transformer_n_blocks,
            dropout=model_config.dropout,
        )
    else:
        raise ValueError(f"Unsupported denoiser: {model_config.denoiser}")

    return ModelBundle(model=model, vocabulary_size=total_vocab_size, mask_token_id=mask_token_id)
