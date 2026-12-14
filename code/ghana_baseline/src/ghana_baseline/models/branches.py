"""UTAE 分支（空间编码 -> L-TAE -> 注意力池化 skip -> 解码）。

与项目 B1 工程中已验证的 UTAEBranch 一致（oatf-net/src/oatf/models/
late_fusion.py），仅将类别数等约束外移到融合层，便于不同数据集复用。
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .spatial import DownConvBlock, UpConvBlock, conv_layer
from .temporal import LTAE2d


class UTAEBranch(nn.Module):
    """An independent official-style U-TAE branch returning decoded features."""

    def __init__(self, input_channels, config):
        super().__init__()
        encoder, decoder = config["encoder_widths"], config["decoder_widths"]
        self.encoder_widths = tuple(encoder)
        self.decoder_widths = tuple(decoder)
        self.n_head = config["n_head"]
        self.frame_chunk_size = config["frame_chunk_size"]
        self.checkpoint_spatial = config["checkpoint_spatial"]
        self.output_channels = decoder[0]
        self.input_channels = input_channels
        padding = config["padding_mode"]
        self.in_conv = conv_layer([input_channels, encoder[0], encoder[0]], padding_mode=padding)
        self.down_blocks = nn.ModuleList(DownConvBlock(a, b, padding_mode=padding) for a, b in zip(encoder, encoder[1:]))
        self.temporal_encoder = LTAE2d(encoder[-1], config["n_head"], config["d_k"], config["d_model"],
                                      config["temporal_dropout"], config["attention_dropout"])
        self.up_blocks = nn.ModuleList(UpConvBlock(decoder[i], decoder[i - 1], encoder[i - 1], padding_mode=padding)
                                       for i in range(len(encoder) - 1, 0, -1))

    def _encode_chunk(self, frames):
        x = self.in_conv(frames)
        features = [x]
        for block in self.down_blocks:
            x = block(x)
            features.append(x)
        return tuple(features)

    def _spatial_encode(self, frames):
        step = self.frame_chunk_size or len(frames)
        chunks = [[] for _ in self.encoder_widths]
        for start in range(0, len(frames), step):
            part = frames[start:start + step]
            if self.checkpoint_spatial and self.training and torch.is_grad_enabled():
                features = checkpoint(self._encode_chunk, part, use_reentrant=False)
            else:
                features = self._encode_chunk(part)
            for storage, feature in zip(chunks, features):
                storage.append(feature)
        return [torch.cat(storage, dim=0) if len(storage) > 1 else storage[0] for storage in chunks]

    def _aggregate_skip(self, frames, attention, flat_indices, batch, time):
        count, channels, height, width = frames.shape
        heads, _, _, base_h, base_w = attention.shape
        flattened = attention.permute(1, 2, 0, 3, 4).reshape(batch * time, heads, base_h, base_w)
        result = frames.new_zeros(batch, channels, height, width)
        step = self.frame_chunk_size or count
        for start in range(0, count, step):
            indices = flat_indices[start:start + step]
            weights = flattened.index_select(0, indices)
            if weights.shape[-2:] != (height, width):
                weights = F.interpolate(weights, size=(height, width), mode="bilinear", align_corners=False)
            grouped = frames[start:start + step].reshape(len(indices), heads, channels // heads, height, width)
            weighted = (grouped * weights.to(grouped.dtype)[:, :, None]).reshape(len(indices), channels, height, width)
            result = result.index_add(0, torch.div(indices, time, rounding_mode="floor"), weighted)
        return result

    def forward(self, images, dates, valid):
        batch, time, channels, height, width = images.shape
        if channels != self.input_channels:
            raise ValueError(f"Expected {self.input_channels} channels, got {channels}")
        factor = 2 ** (len(self.encoder_widths) - 1)
        if height % factor or width % factor or min(height, width) < factor * 2:
            raise ValueError(f"Spatial dimensions must be divisible by {factor}")
        if dates.shape != (batch, time) or valid.shape != (batch, time) or valid.dtype != torch.bool:
            raise ValueError("Dates/explicit valid mask must have shape [B,T]")
        if not bool(valid.any()):
            raise ValueError("至少需要一个有效时相")
        flat_valid = valid.reshape(-1).nonzero(as_tuple=False).flatten()
        flattened = images.reshape(batch * time, channels, height, width)
        frames = flattened if len(flat_valid) == batch * time else flattened.index_select(0, flat_valid)
        features = self._spatial_encode(frames)
        bottom = features[-1]
        encoded = bottom.new_zeros(batch * time, *bottom.shape[1:]).index_copy(0, flat_valid, bottom)
        encoded = encoded.reshape(batch, time, *bottom.shape[1:])
        out, attention = self.temporal_encoder(encoded, dates, valid)
        for index, up in enumerate(self.up_blocks):
            skip = self._aggregate_skip(features[-(index + 2)], attention, flat_valid, batch, time)
            out = up(out, skip)
        return out
