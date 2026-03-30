from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from external.ddsm import GaussianFourierProjection

from .config import DDSMModelConfig


def _num_groups(num_channels: int) -> int:
	for candidate in (32, 16, 8, 4, 2, 1):
		if num_channels % candidate == 0:
			return candidate
	return 1


class Dense(nn.Module):
	def __init__(self, input_dim: int, output_dim: int):
		super().__init__()
		self.dense = nn.Linear(input_dim, output_dim)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.dense(x)[..., None]


class DDSMScoreNet(nn.Module):
	def __init__(self, num_categories: int, config: DDSMModelConfig):
		super().__init__()
		if len(config.channels) < 3:
			raise ValueError("DDSMScoreNet expects at least 3 channel levels.")

		self.num_categories = num_categories
		self.config = config
		self.embed = nn.Sequential(
			GaussianFourierProjection(embed_dim=config.embed_dim),
			nn.Linear(config.embed_dim, config.embed_dim),
		)

		channels = config.channels
		self.conv1 = nn.Conv1d(num_categories, channels[0], kernel_size=3, padding=1, bias=False)
		self.dense1 = Dense(config.embed_dim, channels[0])
		self.norm1 = nn.GroupNorm(_num_groups(channels[0]), channels[0])

		self.down_convs = nn.ModuleList()
		self.down_denses = nn.ModuleList()
		self.down_norms = nn.ModuleList()
		for index in range(1, len(channels)):
			self.down_convs.append(nn.Conv1d(channels[index - 1], channels[index], kernel_size=3, stride=2, padding=1, bias=False))
			self.down_denses.append(Dense(config.embed_dim, channels[index]))
			self.down_norms.append(nn.GroupNorm(_num_groups(channels[index]), channels[index]))

		self.up_convs = nn.ModuleList()
		self.up_denses = nn.ModuleList()
		self.up_norms = nn.ModuleList()
		reversed_channels = list(reversed(channels))
		for index in range(len(reversed_channels) - 1):
			in_channels = reversed_channels[index] + reversed_channels[index + 1]
			out_channels = reversed_channels[index + 1]
			self.up_convs.append(nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, bias=False))
			self.up_denses.append(Dense(config.embed_dim, out_channels))
			self.up_norms.append(nn.GroupNorm(_num_groups(out_channels), out_channels))

		self.dropout = nn.Dropout(config.dropout)
		self.output_conv = nn.Conv1d(channels[0], num_categories, kernel_size=1)

	@staticmethod
	def _act(x: torch.Tensor) -> torch.Tensor:
		return x * torch.sigmoid(x)

	def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
		hidden = x.permute(0, 2, 1)
		embed = self._act(self.embed(t / self.config.max_time))

		skips: list[torch.Tensor] = []
		h = self.conv1(hidden)
		h = self._act(self.norm1(h + self.dense1(embed)))
		skips.append(h)

		for conv, dense, norm in zip(self.down_convs, self.down_denses, self.down_norms, strict=True):
			h = conv(h)
			h = self._act(norm(h + dense(embed)))
			skips.append(h)

		h = skips.pop()
		for conv, dense, norm in zip(self.up_convs, self.up_denses, self.up_norms, strict=True):
			skip = skips.pop()
			h = F.interpolate(h, size=skip.shape[-1], mode="nearest")
			h = torch.cat([h, skip], dim=1)
			h = conv(h)
			h = self.dropout(self._act(norm(h + dense(embed))))

		h = self.output_conv(h)
		h = h.permute(0, 2, 1)
		h = h - h.mean(dim=-1, keepdim=True)
		return h
