"""Masked SAR orbit aggregation and optical-guided residual fusion."""

from __future__ import annotations

import math

import torch
from torch import nn

from .adaptive_temporal import masked_softmax


class DualOrbitAggregation(nn.Module):
    """Select between two independently aligned radar tracks at each anchor."""

    def __init__(self, channels, radius=20.0):
        super().__init__()
        self.radius = radius
        self.scores = nn.ModuleList(
            nn.Sequential(nn.Linear(channels + 2, 32), nn.SiLU(), nn.Linear(32, 1))
            for _ in range(2)
        )
        for scorer in self.scores:
            nn.init.zeros_(scorer[-1].weight)
            nn.init.zeros_(scorer[-1].bias)

    def forward(self, ascending, descending):
        scores = []
        for values, scorer in zip((ascending, descending), self.scores):
            scaled_distance = values["nearest"] / self.radius
            quality = torch.stack((values["count"].float().log1p(), scaled_distance), dim=-1)
            summary = torch.cat((values["features"].mean(dim=(-1, -2)).float(), quality), dim=-1)
            scores.append(scorer(summary).squeeze(-1).float() - scaled_distance)

        available = torch.stack((ascending["present"], descending["present"]), dim=-1)
        beta = masked_softmax(torch.stack(scores, dim=-1), available)
        beta_a, beta_d = beta.unbind(dim=-1)
        features = (
            beta_a[:, :, None, None, None] * ascending["features"]
            + beta_d[:, :, None, None, None] * descending["features"]
        )
        support = beta_a * ascending["support"] + beta_d * descending["support"]
        return features, beta, support, available.any(dim=-1)


class OpticalSARResidual(nn.Module):
    """Fuse pooled 2D optical and radar features with explicit missing routes."""

    def __init__(self, channels):
        super().__init__()
        inputs = 2 * channels + 2
        hidden = max(1, channels // 4)
        self.gate = nn.Sequential(
            nn.Conv2d(inputs, hidden, 1),
            nn.GroupNorm(math.gcd(4, hidden), hidden),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 1),
            nn.Sigmoid(),
        )
        self.delta = nn.Sequential(
            nn.Conv2d(inputs, channels, 1),
            nn.GroupNorm(math.gcd(8, channels), channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.alpha_logit = nn.Parameter(torch.tensor(math.log(0.2 / 0.8)))
        with torch.no_grad():
            self.delta[-1].weight.mul_(0.1)
            self.delta[-1].bias.zero_()
            self.gate[-2].weight.zero_()
            self.gate[-2].bias.zero_()

    @property
    def alpha(self):
        return 0.5 * self.alpha_logit.sigmoid()

    def forward(self, fo, fr, qo, qr, has_o, has_r, *, return_gate_mean=False):
        height, width = fo.shape[-2:]
        quality = torch.stack((qo, qr), dim=1).to(fo.dtype)
        quality = quality[:, :, None, None].expand(-1, -1, height, width)
        inputs = torch.cat((fo, fr, quality), dim=1)
        gate = self.gate(inputs)
        both = fo + self.alpha * gate * self.delta(inputs)
        optical = has_o[:, None, None, None]
        radar = has_r[:, None, None, None]
        fused = torch.where(optical & radar, both, torch.where(optical, fo, torch.where(radar, fr, 0.0)))

        if return_gate_mean:
            both_present = has_o & has_r
            with torch.no_grad():
                gate_per_item = gate.float().mean(dim=(1, 2, 3))
                gate_mean = (gate_per_item * both_present).sum() / both_present.sum().clamp_min(1)
            return fused, gate_mean
        return fused
