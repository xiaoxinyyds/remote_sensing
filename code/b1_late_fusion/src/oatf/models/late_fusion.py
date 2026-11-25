"""Adapted three-branch U-TAE Late Fusion baseline; not a literal paper replica.

Author of the underlying U-TAE spatial/L-TAE design: Vivien Sainte Fare Garnot,
github.com/VSainteuf (MIT, 2021). The local implementation preserves its
CNN -> L-TAE -> attention-pooled skip -> decoder structure, while explicitly
handling padding, absent modalities, mixed precision and checkpointing.
"""

from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .spatial import DownConvBlock, UpConvBlock, conv_layer
from .temporal import LTAE2d


DEFAULT_CONFIG = {
    "encoder_widths": [64, 64, 64, 128], "decoder_widths": [32, 32, 64, 128],
    "n_head": 16, "d_model": 256, "d_k": 4, "num_classes": 19,
    "frame_chunk_size": 8, "checkpoint_spatial": True,
    # L-TAE hidden-feature/attention dropout only. These do NOT delete dates,
    # discard image frames or activate the artificial missingness generator.
    "temporal_dropout": 0.2, "attention_dropout": 0.1, "padding_mode": "reflect",
}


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
        # Encoder contains GroupNorm only; it is safe to recompute during backward.
        self.in_conv = conv_layer([input_channels, encoder[0], encoder[0]], padding_mode=padding)
        self.down_blocks = nn.ModuleList(DownConvBlock(a, b, padding_mode=padding) for a, b in zip(encoder, encoder[1:]))
        self.temporal_encoder = LTAE2d(encoder[-1], config["n_head"], config["d_k"], config["d_model"],
                                      config["temporal_dropout"], config["attention_dropout"])
        self.up_blocks = nn.ModuleList(UpConvBlock(decoder[i], decoder[i - 1], encoder[i - 1], padding_mode=padding)
                                       for i in range(len(encoder) - 1, 0, -1))
        self.missing_token = nn.Parameter(torch.zeros(1, decoder[0], 1, 1))
        nn.init.normal_(self.missing_token, std=0.02)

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
        """Official grouped-attention temporal pooling, applied to valid frames.

        Only a frame chunk of high-resolution attention is materialized at a
        time; padded high-resolution feature tensors are never constructed.
        """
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

    def _observed_forward(self, images, dates, valid):
        batch, time, channels, height, width = images.shape
        flat_valid = valid.reshape(-1).nonzero(as_tuple=False).flatten()
        flattened = images.reshape(batch * time, channels, height, width)
        frames = flattened if len(flat_valid) == batch * time else flattened.index_select(0, flat_valid)
        features = self._spatial_encode(frames)
        bottom = features[-1]
        # Dense padding exists only at the small bottleneck resolution.
        encoded = bottom.new_zeros(batch * time, *bottom.shape[1:]).index_copy(0, flat_valid, bottom)
        encoded = encoded.reshape(batch, time, *bottom.shape[1:])
        out, attention = self.temporal_encoder(encoded, dates, valid)
        for index, up in enumerate(self.up_blocks):
            skip = self._aggregate_skip(features[-(index + 2)], attention, flat_valid, batch, time)
            out = up(out, skip)
        return out

    def forward(self, images, dates, valid, present):
        batch, time, channels, height, width = images.shape
        if channels != self.input_channels:
            raise ValueError(f"Expected {self.input_channels} channels, got {channels}")
        factor = 2 ** (len(self.encoder_widths) - 1)
        if height % factor or width % factor or min(height, width) < factor * 2:
            raise ValueError(f"Spatial dimensions must be divisible by {factor} and at least {factor * 2}")
        if dates.shape != (batch, time) or valid.shape != (batch, time) or valid.dtype != torch.bool:
            raise ValueError("Dates/explicit valid mask must have shape [B,T]")
        if present.shape != (batch,) or present.dtype != torch.bool or not torch.equal(present, valid.any(dim=1)):
            raise ValueError("modality_present must equal explicit valid_mask.any(T)")
        rows = present.nonzero(as_tuple=False).flatten()
        missing = self.missing_token.expand(batch, -1, height, width)
        if len(rows) == 0:
            return missing
        if len(rows) == batch:
            return self._observed_forward(images, dates, valid)
        observed = self._observed_forward(images.index_select(0, rows), dates.index_select(0, rows), valid.index_select(0, rows))
        return missing.index_copy(0, rows, observed)


class LateFusion(nn.Module):
    """Three independent U-TAEs -> concatenate -> 1x1 fusion -> 19 logits."""

    def __init__(self, config: dict | None = None):
        super().__init__()
        resolved = copy.deepcopy(DEFAULT_CONFIG)
        if config is not None:
            resolved.update(copy.deepcopy(config))
            if "dropout" in config and "temporal_dropout" not in config:
                resolved["temporal_dropout"] = config["dropout"]
        self.config = resolved
        encoder, decoder = resolved["encoder_widths"], resolved["decoder_widths"]
        if len(encoder) != len(decoder) or len(encoder) < 2 or encoder[-1] != decoder[-1]:
            raise ValueError("Encoder/decoder widths must have matching depth and bottleneck width")
        if any(isinstance(c, bool) or not isinstance(c, int) or c < 1 for c in encoder + decoder):
            raise ValueError("All layer widths must be positive integers")
        head = resolved["n_head"]
        if not isinstance(head, int) or head < 1 or any(c % head for c in encoder) or resolved["d_model"] % head:
            raise ValueError("Each encoder width and d_model must be divisible by n_head")
        chunk = resolved["frame_chunk_size"]
        if chunk is not None and (isinstance(chunk, bool) or not isinstance(chunk, int) or chunk <= 0):
            raise ValueError("frame_chunk_size must be None or a positive integer")
        if resolved["num_classes"] != 19:
            raise ValueError("The unified PASTIS-R protocol requires 19 output classes")
        self.branches = nn.ModuleDict({"s2": UTAEBranch(10, resolved), "s1a": UTAEBranch(3, resolved),
                                      "s1d": UTAEBranch(3, resolved)})
        width = decoder[0]
        self.fusion = nn.Sequential(nn.Conv2d(3 * width, width, 1), nn.ReLU())
        self.segmentation_head = nn.Conv2d(width, resolved["num_classes"], 1)

    def forward(self, batch: dict, return_features=False):
        present = batch["modality_present"]
        if present.ndim != 2 or present.shape[1] != 3 or present.dtype != torch.bool:
            raise ValueError("modality_present must be bool [B,3] in S2/S1A/S1D order")
        features = {}
        spatial_shape = None
        for index, (key, branch) in enumerate(self.branches.items()):
            image = batch[key]
            if image.ndim != 5 or image.shape[0] != present.shape[0]:
                raise ValueError(f"{key} must be [B,T,C,H,W]")
            if spatial_shape is None:
                spatial_shape = image.shape[-2:]
            elif image.shape[-2:] != spatial_shape:
                raise ValueError("Three branches must cover the same spatial patch")
            features[key] = branch(image, batch[f"dates_{key}"], batch[f"mask_{key}"], present[:, index])
        fused = self.fusion(torch.cat(list(features.values()), dim=1))
        result = {"logits": self.segmentation_head(fused)}
        if return_features:
            result["branch_features"] = features
        return result
