"""Paired B2/M1 prototypes: joint anchor attention and one shared decoder.

The product G*A maps anchor-pooling weights back to original-frame skip
weights. It is not a linear attribution of the full nonlinear network.
"""

from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .ct_align import AnchorCrossAttention
from .spatial import DownConvBlock, UpConvBlock, conv_layer
from .temporal import LTAE2d


MODALITY_CHANNELS = {"s2": 10, "s1a": 3, "s1d": 3}
DEFAULT_CONFIG = {
    "variant": "b2", "encoder_widths": [16, 16, 32, 32],
    "decoder_widths": [16, 16, 16, 32], "n_head": 4, "d_model": 64,
    "d_k": 4, "num_classes": 19, "frame_chunk_size": 8,
    "checkpoint_spatial": True, "temporal_dropout": 0.2,
    "attention_dropout": 0.1, "anchor_count": 12,
    "time_window": [0.0, 460.0], "pixel_chunk_size": 64,
    "time_bias_hidden": 16, "alignment_dropout": 0.0,
    "padding_mode": "reflect",
}


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def chain_frame_attention(anchor_attention, temporal_attention):
    """Compose A[head,B,K,T,h,w] and G[head,B,K,h,w] into W[head,B,T,h,w]."""
    if anchor_attention.ndim != 6 or temporal_attention.ndim != 5:
        raise ValueError("Expected anchor attention [head,B,K,T,h,w] and temporal attention [head,B,K,h,w]")
    if anchor_attention.shape[:3] + anchor_attention.shape[-2:] != temporal_attention.shape:
        raise ValueError("Anchor and temporal attention dimensions differ")
    dtype = torch.float64 if anchor_attention.dtype == torch.float64 or temporal_attention.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=anchor_attention.device.type, enabled=False):
        return torch.einsum("nbkyx,nbktyx->nbtyx", temporal_attention.to(dtype), anchor_attention.to(dtype))


def pool_valid_frames(frames, attention, flat_indices, *, batch, time, chunk_size=8):
    """Grouped U-TAE skip pooling without dense high-resolution padding."""
    if frames.ndim != 4 or attention.ndim != 5:
        raise ValueError("Expected frames [N,C,H,W] and attention [head,B,T,h,w]")
    count, channels, height, width = frames.shape
    heads, att_batch, att_time, base_h, base_w = attention.shape
    if (att_batch, att_time) != (batch, time) or channels % heads:
        raise ValueError("Frame attention grid/channels do not match the spatial frames")
    if flat_indices.dtype != torch.int64 or flat_indices.shape != (count,):
        raise ValueError("flat_indices must pair each valid frame with its original [B,T] position")
    if count and bool(((flat_indices < 0) | (flat_indices >= batch * time)).any()):
        raise ValueError("A frame index is outside the original [B,T] grid")
    result = frames.new_zeros(batch, channels, height, width)
    if count == 0:
        return result
    step = count if chunk_size is None else chunk_size
    _positive_int(step, "chunk_size")
    flattened = attention.permute(1, 2, 0, 3, 4).reshape(batch * time, heads, base_h, base_w)
    for first in range(0, count, step):
        indices = flat_indices[first:first + step]
        weights = flattened.index_select(0, indices)
        if weights.shape[-2:] != (height, width):
            weights = F.interpolate(weights, size=(height, width), mode="bilinear", align_corners=False)
        grouped = frames[first:first + step].reshape(len(indices), heads, channels // heads, height, width)
        weighted = (grouped * weights.to(grouped.dtype)[:, :, None]).reshape(len(indices), channels, height, width)
        result = result.index_add(0, torch.div(indices, time, rounding_mode="floor"), weighted)
    return result


class SpatialSequenceEncoder(nn.Module):
    """Independent per-modality CNN applied only to explicitly valid frames."""
    def __init__(self, input_channels, config):
        super().__init__()
        self.widths = tuple(config["encoder_widths"])
        self.chunk_size = config["frame_chunk_size"]
        self.checkpoint_spatial = config["checkpoint_spatial"]
        padding = config["padding_mode"]
        self.in_conv = conv_layer([input_channels, self.widths[0], self.widths[0]], padding_mode=padding)
        self.down_blocks = nn.ModuleList(DownConvBlock(first, last, padding_mode=padding)
                                        for first, last in zip(self.widths, self.widths[1:]))

    def _encode_chunk(self, images):
        x = self.in_conv(images)
        features = [x]
        for block in self.down_blocks:
            x = block(x)
            features.append(x)
        return tuple(features)

    def forward(self, images, valid):
        batch, time, channels, height, width = images.shape
        indices = valid.reshape(-1).nonzero(as_tuple=False).flatten()
        frames = images.reshape(batch * time, channels, height, width).index_select(0, indices)
        if len(indices) == 0:
            # CUDA GroupNorm may return FP32 even while convolutions autocast
            # to FP16. Use a fixed FP32 interface, never guessed autocast dtype.
            features = [images.new_empty((0, n, height // 2**level, width // 2**level), dtype=torch.float32)
                        for level, n in enumerate(self.widths)]
        else:
            if not bool(torch.isfinite(frames).all()):
                raise ValueError("A valid image observation contains NaN or Inf")
            chunks = [[] for _ in self.widths]
            step = self.chunk_size or len(indices)
            for first in range(0, len(indices), step):
                part = frames[first:first + step]
                if self.checkpoint_spatial and self.training and torch.is_grad_enabled():
                    encoded = checkpoint(self._encode_chunk, part, use_reentrant=False)
                else:
                    encoded = self._encode_chunk(part)
                for storage, value in zip(chunks, encoded):
                    storage.append(value)
            # Retain each valid-frame skip's actual CNN dtype; forcing every
            # high-resolution temporal feature to FP32 would waste AMP memory.
            features = [torch.cat(values, dim=0) if len(values) > 1 else values[0] for values in chunks]
        bottom = features[-1].float()
        dense = bottom.new_zeros((batch * time, *bottom.shape[1:]))
        if len(indices):
            dense = dense.index_copy(0, indices, bottom)
        return {"bottom": dense.reshape(batch, time, *bottom.shape[1:]),
                "features": features, "flat_indices": indices, "batch": batch, "time": time}


class CrossModalSegmenter(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        resolved = copy.deepcopy(DEFAULT_CONFIG)
        if config is not None:
            unknown = set(config) - set(resolved)
            if unknown:
                raise ValueError("Unknown model configuration fields: " + ", ".join(sorted(unknown)))
            resolved.update(copy.deepcopy(config))
        self._validate_config(resolved)
        self.config = resolved
        encoder, decoder = resolved["encoder_widths"], resolved["decoder_widths"]
        self.factor = 2 ** (len(encoder) - 1)
        self.encoders = nn.ModuleDict({key: SpatialSequenceEncoder(channels, resolved)
                                       for key, channels in MODALITY_CHANNELS.items()})
        self.alignment = AnchorCrossAttention(
            channels=encoder[-1], n_head=resolved["n_head"], n_anchors=resolved["anchor_count"],
            window=resolved["time_window"], relative_time_bias=resolved["variant"] == "m1",
            time_bias_hidden=resolved["time_bias_hidden"], pixel_chunk_size=resolved["pixel_chunk_size"],
            attention_dropout=resolved["alignment_dropout"],
        )
        self.temporal_encoder = LTAE2d(encoder[-1], resolved["n_head"], resolved["d_k"], resolved["d_model"],
                                      resolved["temporal_dropout"], resolved["attention_dropout"])
        self.up_blocks = nn.ModuleList(UpConvBlock(decoder[level], decoder[level - 1], encoder[level - 1],
                                                  padding_mode=resolved["padding_mode"])
                                       for level in range(len(encoder) - 1, 0, -1))
        self.segmentation_head = nn.Conv2d(decoder[0], resolved["num_classes"], 1)

    @staticmethod
    def _validate_config(config):
        if config["variant"] not in ("b2", "m1"):
            raise ValueError("variant must be b2 or m1")
        encoder, decoder = config["encoder_widths"], config["decoder_widths"]
        if not isinstance(encoder, (list, tuple)) or not isinstance(decoder, (list, tuple)) or len(encoder) < 2 or len(encoder) != len(decoder):
            raise ValueError("Encoder/decoder widths require matching depth of at least two")
        for width in list(encoder) + list(decoder):
            _positive_int(width, "layer width")
        if encoder[-1] != decoder[-1]:
            raise ValueError("Encoder and decoder bottleneck widths must match")
        for key in ("n_head", "d_model", "d_k", "anchor_count", "pixel_chunk_size", "time_bias_hidden"):
            _positive_int(config[key], key)
        if any(width % config["n_head"] for width in encoder) or config["d_model"] % config["n_head"]:
            raise ValueError("All encoder widths and d_model must be divisible by n_head")
        if config["frame_chunk_size"] is not None:
            _positive_int(config["frame_chunk_size"], "frame_chunk_size")
        if not isinstance(config["checkpoint_spatial"], bool):
            raise ValueError("checkpoint_spatial must be boolean")
        if config["num_classes"] != 19:
            raise ValueError("The unified PASTIS-R task uses 19 output classes")
        for name in ("temporal_dropout", "attention_dropout", "alignment_dropout"):
            value = config[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value < 1:
                raise ValueError(f"{name} must be finite and in [0,1)")
        window = config["time_window"]
        if not isinstance(window, (list, tuple)) or len(window) != 2 or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in window) or window[0] >= window[1]:
            raise ValueError("time_window requires finite increasing day offsets")
        if config["padding_mode"] not in ("reflect", "replicate", "zeros", "circular"):
            raise ValueError("Unsupported spatial padding_mode")

    def _validate_batch(self, batch):
        present = batch["modality_present"]
        if present.ndim != 2 or present.shape[1] != 3 or present.dtype != torch.bool or present.shape[0] < 1:
            raise ValueError("modality_present must be bool [B,3] in S2/S1A/S1D order")
        spatial_shape, device = None, None
        for position, (key, channels) in enumerate(MODALITY_CHANNELS.items()):
            image, dates, valid = batch[key], batch[f"dates_{key}"], batch[f"mask_{key}"]
            if image.ndim != 5 or image.shape[0] != present.shape[0] or image.shape[1] < 1 or image.shape[2] != channels or not image.dtype.is_floating_point:
                raise ValueError(f"{key} must be floating [B,T>=1,{channels},H,W]")
            if spatial_shape is None:
                spatial_shape, device = image.shape[-2:], image.device
            if image.shape[-2:] != spatial_shape or image.device != device:
                raise ValueError("Modalities must share the same spatial grid and device")
            if dates.shape != image.shape[:2] or valid.shape != image.shape[:2] or valid.dtype != torch.bool:
                raise ValueError(f"{key}: dates and bool mask must have shape [B,T]")
            if dates.device != device or valid.device != device or present.device != device:
                raise ValueError("Images, dates, masks and modality_present must share one device")
            if not torch.equal(present[:, position], valid.any(dim=1)):
                raise ValueError(f"{key}: modality_present disagrees with mask.any(T)")
            if not bool(torch.isfinite(dates[valid]).all()):
                raise ValueError(f"{key}: a valid acquisition date is not finite")
            for row in range(len(valid)):
                observed = dates[row][valid[row]]
                if len(observed) > 1 and bool((observed[1:] < observed[:-1]).any()):
                    raise ValueError(f"{key}: valid acquisition dates must be nondecreasing")
        if any(size % self.factor for size in spatial_shape) or min(spatial_shape) < self.factor * 2:
            raise ValueError(f"H/W must be divisible by {self.factor} and at least {self.factor * 2}")

    def forward(self, batch, return_aux=False):
        self._validate_batch(batch)
        encoded = {key: encoder(batch[key], batch[f"mask_{key}"]) for key, encoder in self.encoders.items()}
        alignment = self.alignment(
            {key: value["bottom"] for key, value in encoded.items()},
            {key: batch[f"dates_{key}"] for key in self.encoders},
            {key: batch[f"mask_{key}"] for key in self.encoders}, return_attention=True,
        )
        aligned = alignment["aligned"]
        rows = alignment["has_observations"].nonzero(as_tuple=False).flatten()
        batch_size, anchors, channels, height, width = aligned.shape
        # Keep the core's learned missing token on the end-to-end loss path.
        # Empty rows bypass ordinary all-masked temporal attention entirely.
        # Attention projections can return FP16 while LTAE's output GroupNorm
        # returns FP32 on CUDA. The shared decoder/fallback boundary is FP32.
        out = aligned.float().mean(dim=1)
        temporal_attention = torch.zeros((self.config["n_head"], batch_size, anchors, height, width),
                                         device=aligned.device, dtype=torch.float32)
        if len(rows):
            positions = alignment["anchor_dates"][None].expand(len(rows), -1)
            anchor_mask = torch.ones((len(rows), anchors), dtype=torch.bool, device=aligned.device)
            observed_out, observed_attention = self.temporal_encoder(aligned.index_select(0, rows), positions, anchor_mask)
            out = out.index_copy(0, rows, observed_out.to(out.dtype))
            temporal_attention = temporal_attention.index_copy(1, rows, observed_attention.to(temporal_attention.dtype))
        frame_attention = chain_frame_attention(alignment["attention"], temporal_attention)
        for decoder_index, up in enumerate(self.up_blocks):
            level = len(self.config["encoder_widths"]) - decoder_index - 2
            pooled = []
            for key, value in encoded.items():
                first, last = alignment["modality_slices"][key]
                pooled.append(pool_valid_frames(
                    value["features"][level], frame_attention[:, :, first:last], value["flat_indices"],
                    batch=value["batch"], time=value["time"], chunk_size=self.config["frame_chunk_size"],
                ))
            out = up(out, pooled[0] + pooled[1] + pooled[2])
        result = {"logits": self.segmentation_head(out)}
        if return_aux:
            result["aux"] = {
                "anchor_features": aligned, "anchor_attention": alignment["attention"],
                "temporal_attention": temporal_attention, "frame_attention": frame_attention,
                "anchor_dates": alignment["anchor_dates"], "modality_slices": alignment["modality_slices"],
                "has_observations": alignment["has_observations"],
            }
        return result
