from __future__ import annotations

from typing import Dict, List

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, pool_size: int) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=pool_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Baseline1DCNN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        channels: List[int],
        kernel_sizes: List[int],
        pool_sizes: List[int],
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if not (len(channels) == len(kernel_sizes) == len(pool_sizes)):
            raise ValueError("channels, kernel_sizes, and pool_sizes must share the same length")

        blocks = []
        last_channels = in_channels
        for out_channels, kernel_size, pool_size in zip(channels, kernel_sizes, pool_sizes):
            blocks.append(ConvBlock(last_channels, out_channels, kernel_size, pool_size))
            last_channels = out_channels
        self.features = nn.ModuleList(blocks)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(16),
            nn.Flatten(),
            nn.Linear(last_channels * 16, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feature_maps = []
        for block in self.features:
            x = block(x)
            feature_maps.append(x)
        logits = self.head(x)
        return {"logits": logits, "feature_maps": feature_maps}
