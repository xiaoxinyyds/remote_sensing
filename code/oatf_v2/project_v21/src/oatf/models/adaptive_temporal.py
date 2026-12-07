"""Local content-aware pooling from observed frames to calendar anchors."""

from __future__ import annotations

import math

import torch
from torch import nn


def masked_softmax(scores, valid, dim=-1):
    """Return FP32 weights and leave empty slices at zero."""
    has_observation = valid.any(dim=dim, keepdim=True)
    masked = scores.float().masked_fill(~valid, float("-inf"))
    safe_scores = torch.where(has_observation, masked, 0.0)
    return safe_scores.softmax(dim=dim).masked_fill(~valid, 0.0)


class AdaptiveTemporalAggregator(nn.Module):
    """Pool bottleneck frames within a fixed number of days of each anchor."""

    def __init__(self, channels=128, anchors=24, dim=32, start=0.0, end=460.0,
                 radius=20.0, sigma=10.0):
        super().__init__()
        if isinstance(anchors, bool) or not isinstance(anchors, int) or anchors < 1:
            raise ValueError("anchor_count must be a positive integer")
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError("content_dim must be a positive integer")
        if not all(math.isfinite(value) for value in (start, end, radius, sigma)):
            raise ValueError("Anchor dates, radius and distance scale must be finite")
        if end <= start or sigma <= 0:
            raise ValueError("The anchor range must be increasing and the distance scale positive")
        spacing = (end - start) / anchors
        if radius < spacing / 2:
            raise ValueError("The local radius must cover the gaps between consecutive anchors")

        self.key = nn.Linear(channels, dim)
        self.query = nn.Parameter(torch.zeros(anchors, dim))
        self.register_buffer("anchor_days", start + (torch.arange(anchors, dtype=torch.float32) + 0.5) * spacing)
        self.radius = radius
        self.sigma = sigma
        self.score_scale = math.sqrt(dim)

    def forward(self, x, dates, observed):
        dates = dates.float().masked_fill(~observed, 0.0)
        distance = (dates[:, None, :] - self.anchor_days[None, :, None]).abs()
        valid = observed[:, None, :] & (distance <= self.radius)
        if bool((observed & ~valid.any(dim=1)).any()):
            raise ValueError("A valid acquisition date is not covered by the configured V2.1 anchor windows")

        with torch.autocast(device_type=x.device.type, enabled=False):
            frames = x.float().masked_fill(~observed[:, :, None, None, None], 0.0)
            keys = self.key(frames.mean(dim=(-1, -2)))
            scores = torch.einsum("kd,btd->bkt", self.query.float(), keys) / self.score_scale
            weights = masked_softmax(scores - distance / self.sigma, valid)
            features = torch.einsum("bkt,btchw->bkchw", weights, frames)

        count = valid.sum(dim=-1)
        nearest = distance.masked_fill(~valid, self.radius).amin(dim=-1)
        support = torch.exp(-nearest / self.sigma) * (-torch.expm1(-count.float()))
        return {
            "features": features, "weights": weights, "present": count > 0,
            "count": count, "nearest": nearest, "support": support,
        }
