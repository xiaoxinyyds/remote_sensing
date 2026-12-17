"""Spatial blocks adapted from the MIT-licensed official U-TAE implementation.

Original author: Vivien Sainte Fare Garnot (github.com/VSainteuf), 2021.
Reference: utae-paps/src/backbones/utae.py (ConvLayer, DownConvBlock,
UpConvBlock). 与项目 B1/B2 工程中已验证的版本一致（oatf-net/src/oatf/
models/spatial.py 原样复用）。
"""

from __future__ import annotations

import math

import torch
from torch import nn


def conv_layer(widths, *, norm="group", kernel_size=3, stride=1, padding=1,
               padding_mode="reflect"):
    layers = []
    for first, last in zip(widths, widths[1:]):
        layers.append(nn.Conv2d(first, last, kernel_size, stride=stride,
                                padding=padding, padding_mode=padding_mode))
        if norm == "group":
            layers.append(nn.GroupNorm(math.gcd(4, last), last))
        elif norm == "batch":
            layers.append(nn.BatchNorm2d(last))
        else:
            raise ValueError("Spatial normalization must be group or batch")
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class DownConvBlock(nn.Module):
    """Official stride-down convolution followed by a residual pair."""

    def __init__(self, d_in, d_out, *, padding_mode="reflect"):
        super().__init__()
        self.down = conv_layer([d_in, d_in], kernel_size=4, stride=2, padding=1,
                               padding_mode=padding_mode)
        self.conv1 = conv_layer([d_in, d_out], padding_mode=padding_mode)
        self.conv2 = conv_layer([d_out, d_out], padding_mode=padding_mode)

    def forward(self, x):
        x = self.conv1(self.down(x))
        return x + self.conv2(x)


class UpConvBlock(nn.Module):
    """Official transposed-convolution decoder and temporally pooled skip."""

    def __init__(self, d_in, d_out, d_skip, *, padding_mode="reflect"):
        super().__init__()
        self.skip_conv = nn.Sequential(nn.Conv2d(d_skip, d_skip, 1),
                                       nn.BatchNorm2d(d_skip), nn.ReLU())
        self.up = nn.Sequential(nn.ConvTranspose2d(d_in, d_out, 4, stride=2, padding=1),
                                nn.BatchNorm2d(d_out), nn.ReLU())
        self.conv1 = conv_layer([d_out + d_skip, d_out], norm="batch", padding_mode=padding_mode)
        self.conv2 = conv_layer([d_out, d_out], norm="batch", padding_mode=padding_mode)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            raise ValueError("Input H/W must be divisible by the encoder downsampling factor")
        x = self.conv1(torch.cat([x, self.skip_conv(skip)], dim=1))
        return x + self.conv2(x)
