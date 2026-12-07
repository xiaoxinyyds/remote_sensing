"""Mask-aware L-TAE adapted from the official U-TAE temporal encoder (MIT).

Original author: Vivien Sainte Fare Garnot (github.com/VSainteuf), 2021.
References: utae-paps/src/backbones/ltae.py and positional_encoding.py.
The learned per-head query, channel-grouped values, 1D projection, sinusoidal
dates, MLP/BatchNorm/dropout and output GroupNorm follow the original design.
Padding is additionally excluded from temporal GroupNorm statistics.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class PositionalEncoder(nn.Module):
    def __init__(self, channels, n_head, period=1000):
        super().__init__()
        dimension = channels // n_head
        indices = torch.arange(dimension, dtype=torch.float32)
        self.register_buffer("denom", torch.pow(float(period), 2 * torch.div(indices, 2, rounding_mode="floor") / dimension))
        self.n_head = n_head

    def forward(self, positions):
        angles = positions.float().unsqueeze(-1) / self.denom
        encoded = torch.empty_like(angles)
        encoded[..., 0::2] = torch.sin(angles[..., 0::2])
        encoded[..., 1::2] = torch.cos(angles[..., 1::2])
        return encoded.repeat(1, 1, self.n_head)


class MaskedTemporalGroupNorm(nn.Module):
    """GroupNorm across channels AND time, with padding removed from moments."""

    def __init__(self, channels, groups, epsilon=1e-5):
        super().__init__()
        self.channels = channels
        self.groups = groups
        self.epsilon = epsilon
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x, valid):
        # x: pixels x time x channel; valid: pixels x time.
        count, time, channels = x.shape
        with torch.autocast(device_type=x.device.type, enabled=False):
            grouped = x.float().transpose(1, 2).reshape(count, self.groups, channels // self.groups, time)
            mask = valid[:, None, None, :]
            denominator = valid.sum(dim=1).float()[:, None, None, None] * (channels // self.groups)
            if bool((denominator <= 0).any()):
                raise ValueError("All-missing rows must be routed around temporal attention")
            clean = torch.where(mask, grouped, 0.0)
            mean = clean.sum((2, 3), keepdim=True) / denominator
            variance = torch.where(mask, (clean - mean).square(), 0.0).sum((2, 3), keepdim=True) / denominator
            normalized = (clean - mean) * torch.rsqrt(variance + self.epsilon)
            normalized = normalized.reshape(count, channels, time).transpose(1, 2)
            normalized = normalized * self.weight.float() + self.bias.float()
            normalized = torch.where(valid[:, :, None], normalized, 0.0)
        return normalized.to(x.dtype)


class LTAE2d(nn.Module):
    def __init__(self, in_channels=128, n_head=16, d_k=4, d_model=256,
                 dropout=0.2, attention_dropout=0.1):
        super().__init__()
        self.in_channels = in_channels
        self.n_head = n_head
        self.d_k = d_k
        self.d_model = d_model
        self.in_norm = MaskedTemporalGroupNorm(in_channels, n_head)
        self.inconv = nn.Conv1d(in_channels, d_model, 1)
        self.positional_encoder = PositionalEncoder(d_model, n_head)
        self.query = nn.Parameter(torch.zeros(n_head, d_k))
        nn.init.normal_(self.query, std=math.sqrt(2.0 / d_k))
        self.key = nn.Linear(d_model, n_head * d_k)
        nn.init.normal_(self.key.weight, std=math.sqrt(2.0 / d_k))
        self.attention_dropout = nn.Dropout(attention_dropout)
        self.mlp = nn.Sequential(nn.Linear(d_model, in_channels),
                                 nn.BatchNorm1d(in_channels), nn.ReLU())
        self.dropout = nn.Dropout(dropout)
        self.out_norm = nn.GroupNorm(n_head, in_channels)

    def forward(self, x, positions, valid, *, return_pre_dropout_attention=False):
        batch, time, channels, height, width = x.shape
        pixels = batch * height * width
        mask = valid[:, None, None, :].expand(batch, height, width, time).reshape(pixels, time)
        sequence = x.permute(0, 3, 4, 1, 2).reshape(pixels, time, channels)
        sequence = self.in_norm(sequence, mask)
        sequence = self.inconv(sequence.transpose(1, 2)).transpose(1, 2)
        date_encoding = self.positional_encoder(positions).to(sequence.dtype)
        date_encoding = date_encoding[:, None, None].expand(batch, height, width, time, self.d_model).reshape(pixels, time, self.d_model)
        sequence = sequence + date_encoding
        keys = self.key(sequence).reshape(pixels, time, self.n_head, self.d_k)
        with torch.autocast(device_type=x.device.type, enabled=False):
            scores = torch.einsum("hd,nthd->nht", self.query.float(), keys.float()) / math.sqrt(self.d_k)
            scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
            probabilities = torch.softmax(scores, dim=-1)
            weights = self.attention_dropout(probabilities)
        values = sequence.reshape(pixels, time, self.n_head, self.d_model // self.n_head)
        output = torch.einsum("nht,nthd->nhd", weights.to(values.dtype), values).reshape(pixels, self.d_model)
        output = self.out_norm(self.dropout(self.mlp(output)))
        output = output.reshape(batch, height, width, channels).permute(0, 3, 1, 2)
        returned_weights = probabilities if return_pre_dropout_attention else weights
        attention = returned_weights.reshape(batch, height, width, self.n_head, time).permute(3, 0, 4, 1, 2)
        return output, attention
