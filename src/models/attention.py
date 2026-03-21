from __future__ import annotations

from typing import Dict, List

import torch
from torch import nn

from src.models.baseline import ConvBlock


class TemporalAttention(nn.Module):
    def __init__(self, in_features: int, attention_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(in_features, attention_dim)
        self.score = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        seq = x.transpose(1, 2)
        energy = torch.tanh(self.proj(seq))
        weights = torch.softmax(self.score(energy).squeeze(-1), dim=-1)
        context = torch.sum(seq * weights.unsqueeze(-1), dim=1)
        return {"context": context, "weights": weights}


class Attention1DCNN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        channels: List[int],
        kernel_sizes: List[int],
        pool_sizes: List[int],
        hidden_dim: int,
        dropout: float,
        attention_dim: int,
        rr_feature_dim: int = 0,
        rr_hidden_dim: int = 16,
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
        self.attention = TemporalAttention(last_channels, attention_dim)
        self.waveform_head = nn.Sequential(
            nn.Linear(last_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.rr_feature_dim = rr_feature_dim
        if rr_feature_dim > 0:
            self.rr_encoder = nn.Sequential(
                nn.Linear(rr_feature_dim, rr_hidden_dim),
                nn.ReLU(inplace=True),
            )
            classifier_in = hidden_dim + rr_hidden_dim
        else:
            self.rr_encoder = None
            classifier_in = hidden_dim
        self.classifier = nn.Linear(classifier_in, num_classes)

    def forward(self, x: torch.Tensor, rr_features: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        feature_maps = []
        for block in self.features:
            x = block(x)
            feature_maps.append(x)
        attention_out = self.attention(x)
        waveform_embedding = self.waveform_head(attention_out["context"])
        combined_embedding = waveform_embedding
        if self.rr_encoder is not None:
            if rr_features is None:
                raise ValueError("RR features are required for this model configuration")
            rr_embedding = self.rr_encoder(rr_features)
            combined_embedding = torch.cat([waveform_embedding, rr_embedding], dim=1)
        logits = self.classifier(combined_embedding)
        return {
            "logits": logits,
            "feature_maps": feature_maps,
            "attention_weights": attention_out["weights"],
        }
