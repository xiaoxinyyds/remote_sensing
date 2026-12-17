"""Paired anchor-query cross-attention for the B2/M1 segmentation prototypes.

Inputs are three dictionaries with fixed keys ``s2``, ``s1a``, ``s1d``:
``features[m]`` is [B,T_m,C,h,w], ``dates[m]`` and boolean ``masks[m]`` are
[B,T_m]. Every modality keeps its own original dates; temporal axes are merely
concatenated into a shared memory. True in masks means a real observation.

At every spatial pixel p, fixed seasonal midpoint anchors tau_k produce queries:

    Q_k = Wq(learned_query_k + PE(tau_k))
    K_i = Wk(F_i(p) + PE(t_i) + modality_embedding_i)
    V_i = Wv(F_i(p) + PE(t_i) + modality_embedding_i)
    A_ki = softmax_i(Q_k K_i / sqrt(C/head) + b_h((t_i-tau_k)/window_days))
    aligned_k(p) = Wo(concat_heads(sum_i A_ki V_i))

B2 disables b_h completely. M1 adds exactly this relative-day bias; both register
the same MLP for strict state_dict pairing, and its final layer is zero-initialized
so paired initial outputs agree. In B2 its parameters are frozen and never called.

All score/softmax operations use FP32. Padding features/dates are removed before
projections, including NaN padding. An all-missing sample returns a learned spatial
token at every anchor and zero attention. Pixel chunks retain the ENTIRE temporal
memory, so chunk size changes memory consumption rather than temporal context.
"""

from __future__ import annotations

import math
from numbers import Integral, Real

import torch
from torch import nn


MODALITIES = ("s2", "s1a", "s1d")


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


class AnchorCrossAttention(nn.Module):
    """Map asynchronous three-modality observations to K shared seasonal anchors.

    Returns ``aligned`` [B,K,C,h,w], ``attention`` [head,B,K,T_total,h,w]
    (None if return_attention=False), ``key_mask`` and sanitized ``key_dates``
    [B,T_total], ``modality_slices`` with [start,end) offsets,
    ``has_observations`` [B], and the fixed ``anchor_dates`` [K].

    ``attention`` is the weight actually multiplied by V: when nonzero dropout
    is configured during training its per-query sum need not equal one.
    ``key_mask`` remains the authority for valid observation positions; day0
    can be a real date and no image-content test is used for validity.
    """

    def __init__(self, channels, n_head=4, n_anchors=12, window=(0.0, 460.0),
                 relative_time_bias=False, time_bias_hidden=16,
                 pixel_chunk_size=64, attention_dropout=0.0):
        super().__init__()
        self.channels = _positive_integer(channels, "channels")
        self.n_head = _positive_integer(n_head, "n_head")
        self.n_anchors = _positive_integer(n_anchors, "n_anchors")
        self.time_bias_hidden = _positive_integer(time_bias_hidden, "time_bias_hidden")
        if self.channels % self.n_head:
            raise ValueError("channels must be divisible by n_head")
        if not isinstance(relative_time_bias, bool):
            raise ValueError("relative_time_bias must be boolean")
        if pixel_chunk_size is not None:
            pixel_chunk_size = _positive_integer(pixel_chunk_size, "pixel_chunk_size")
        self.pixel_chunk_size = pixel_chunk_size
        if not isinstance(window, (tuple, list)) or len(window) != 2:
            raise ValueError("window must contain finite start/end day offsets")
        if any(isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) for x in window):
            raise ValueError("window must contain finite numeric day offsets")
        self.window = (float(window[0]), float(window[1]))
        self.window_days = self.window[1] - self.window[0]
        if self.window_days <= 0:
            raise ValueError("window end must be greater than start")
        if isinstance(attention_dropout, bool) or not isinstance(attention_dropout, Real) or not 0 <= attention_dropout < 1:
            raise ValueError("attention_dropout must satisfy 0 <= p < 1")
        self.relative_time_bias = relative_time_bias
        self.head_dim = self.channels // self.n_head
        anchors = self.window[0] + (torch.arange(self.n_anchors, dtype=torch.float32) + 0.5) * (self.window_days / self.n_anchors)
        self.register_buffer("anchor_dates", anchors)
        frequency = torch.pow(1000.0, 2 * torch.div(torch.arange(self.channels, dtype=torch.float32), 2, rounding_mode="floor") / self.channels)
        self.register_buffer("position_denominator", frequency)
        self.anchor_queries = nn.Parameter(torch.empty(self.n_anchors, self.channels))
        self.modality_embedding = nn.Parameter(torch.empty(len(MODALITIES), self.channels))
        self.missing_token = nn.Parameter(torch.empty(1, 1, self.channels))
        nn.init.normal_(self.anchor_queries, std=0.02)
        nn.init.normal_(self.modality_embedding, std=0.02)
        nn.init.normal_(self.missing_token, std=0.02)
        self.q_proj = nn.Linear(self.channels, self.channels)
        self.k_proj = nn.Linear(self.channels, self.channels)
        self.v_proj = nn.Linear(self.channels, self.channels)
        self.out_proj = nn.Linear(self.channels, self.channels)
        self.time_bias_mlp = nn.Sequential(nn.Linear(1, self.time_bias_hidden), nn.SiLU(),
                                           nn.Linear(self.time_bias_hidden, self.n_head))
        nn.init.zeros_(self.time_bias_mlp[-1].weight)
        nn.init.zeros_(self.time_bias_mlp[-1].bias)
        if not self.relative_time_bias:
            self.time_bias_mlp.requires_grad_(False)
        self.attention_dropout = nn.Dropout(float(attention_dropout))

    def _position_encoding(self, dates, dtype):
        angles = dates.to(self.position_denominator.dtype).unsqueeze(-1) / self.position_denominator
        encoding = torch.empty_like(angles)
        encoding[..., 0::2] = torch.sin(angles[..., 0::2])
        encoding[..., 1::2] = torch.cos(angles[..., 1::2])
        return encoding.to(dtype)

    def _prepare_memory(self, features, dates, masks):
        for name, values in (("features", features), ("dates", dates), ("masks", masks)):
            if not isinstance(values, dict) or set(values) != set(MODALITIES):
                raise ValueError(f"{name} must be a dict with s2, s1a and s1d keys")
        reference = features["s2"]
        if not isinstance(reference, torch.Tensor) or reference.ndim != 5:
            raise ValueError("Each feature tensor must have shape [B,T,C,h,w]")
        batch, _, channels, height, width = reference.shape
        if batch < 1 or height < 1 or width < 1 or channels != self.channels or not reference.is_floating_point():
            raise ValueError("Invalid batch/spatial/channel dimensions or feature dtype")
        memories, key_dates, key_masks, slices = [], [], [], {}
        start = 0
        for index, modality in enumerate(MODALITIES):
            feature, day, valid = features[modality], dates[modality], masks[modality]
            if not isinstance(feature, torch.Tensor) or feature.ndim != 5:
                raise ValueError(f"{modality}: feature tensor must be [B,T,C,h,w]")
            count = feature.shape[1]
            if feature.shape != (batch, count, channels, height, width) or feature.dtype != reference.dtype or feature.device != reference.device:
                raise ValueError("All modalities must share B/C/h/w, feature dtype and device")
            if not isinstance(day, torch.Tensor) or not isinstance(valid, torch.Tensor) or day.shape != (batch, count) or valid.shape != (batch, count):
                raise ValueError(f"{modality}: dates and masks must have shape [B,T]")
            if valid.dtype != torch.bool or valid.device != reference.device or day.device != reference.device:
                raise ValueError("Masks must be bool and all inputs must share a device")
            if day.is_complex() or day.dtype == torch.bool:
                raise ValueError("Dates must be real numeric day offsets")
            clean = torch.where(valid[:, :, None, None, None], feature, 0.0)
            clean_days = torch.where(valid, day, 0).to(self.anchor_dates.dtype)
            if not bool(torch.isfinite(clean).all()) or not bool(torch.isfinite(clean_days).all()):
                raise ValueError("Real observations contain NaN/Inf features or dates")
            position = self._position_encoding(clean_days, clean.dtype)
            embedding = self.modality_embedding[index].to(clean.dtype)
            memory = clean + (position + embedding)[..., None, None]
            # Mask a second time so invalid frames do not retain PE, embedding,
            # or gradients to the modality embedding through a padded position.
            memory = torch.where(valid[:, :, None, None, None], memory, 0.0)
            memories.append(memory)
            key_dates.append(clean_days)
            key_masks.append(valid)
            slices[modality] = (start, start + count)
            start += count
        return (torch.cat(memories, dim=1), torch.cat(key_dates, dim=1),
                torch.cat(key_masks, dim=1), slices)

    def forward(self, features, dates, masks, return_attention=True, additive_bias=None):
        memory, key_dates, key_mask, modality_slices = self._prepare_memory(features, dates, masks)
        batch, time, channels, height, width = memory.shape
        # Optional observation/orbit prior from nextstage.py. It is a logit
        # bias [B,K,T], shared by heads and spatial pixels, never a rescaling
        # of the image values. None preserves the original B2/M1 code path.
        if additive_bias is not None:
            if (not isinstance(additive_bias, torch.Tensor)
                    or additive_bias.shape != (batch, self.n_anchors, time)
                    or additive_bias.device != memory.device
                    or not additive_bias.is_floating_point()
                    or not bool(torch.isfinite(additive_bias).all())):
                raise ValueError("additive_bias must be finite floating [B,K,T] on the feature device")
        has_observations = key_mask.any(dim=1)
        base = {"key_mask": key_mask, "key_dates": key_dates, "modality_slices": modality_slices,
                "has_observations": has_observations, "anchor_dates": self.anchor_dates}
        if time == 0:
            aligned = self.missing_token.expand(batch, self.n_anchors, channels)[:, :, :, None, None].expand(batch, self.n_anchors, channels, height, width)
            attention = memory.new_zeros(self.n_head, batch, self.n_anchors, 0, height, width, dtype=torch.float32) if return_attention else None
            return {"aligned": aligned, "attention": attention, **base}
        query = self.anchor_queries + self._position_encoding(self.anchor_dates, self.anchor_queries.dtype)
        query = self.q_proj(query).reshape(self.n_anchors, self.n_head, self.head_dim).permute(1, 0, 2)
        relative_bias = None
        if self.relative_time_bias:
            delta = (key_dates[:, None, :] - self.anchor_dates[None, :, None]) / self.window_days
            relative_bias = self.time_bias_mlp(delta[..., None].to(self.time_bias_mlp[0].weight.dtype)).permute(0, 3, 1, 2)
        flat = memory.permute(0, 3, 4, 1, 2).reshape(batch * height * width, time, channels)
        pixel_batch = torch.div(torch.arange(batch * height * width, device=memory.device), height * width, rounding_mode="floor")
        step = self.pixel_chunk_size or len(flat)
        outputs, attention_chunks = [], []
        for begin in range(0, len(flat), step):
            chunk = flat[begin:begin + step]
            rows = pixel_batch[begin:begin + step]
            valid = key_mask.index_select(0, rows)
            present = has_observations.index_select(0, rows)
            keys = self.k_proj(chunk).reshape(len(chunk), time, self.n_head, self.head_dim).permute(0, 2, 1, 3)
            values = self.v_proj(chunk).reshape(len(chunk), time, self.n_head, self.head_dim).permute(0, 2, 1, 3)
            with torch.autocast(device_type=memory.device.type, enabled=False):
                scores = torch.einsum("hkd,phtd->phkt", query.float(), keys.float()) / math.sqrt(self.head_dim)
                if relative_bias is not None:
                    scores = scores + relative_bias.index_select(0, rows).float()
                if additive_bias is not None:
                    scores = scores + additive_bias.index_select(0, rows)[:, None].float()
                scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
                safe_scores = torch.where(present[:, None, None, None], scores, 0.0)
                weights = torch.softmax(safe_scores, dim=-1)
                weights = torch.where(valid[:, None, None, :], weights, 0.0)
                weights = self.attention_dropout(weights)
            aligned = torch.einsum("phkt,phtd->phkd", weights.to(values.dtype), values)
            aligned = aligned.permute(0, 2, 1, 3).reshape(len(chunk), self.n_anchors, channels)
            aligned = self.out_proj(aligned)
            aligned = torch.where(present[:, None, None], aligned, self.missing_token.to(aligned.dtype))
            outputs.append(aligned)
            if return_attention:
                attention_chunks.append(weights)
        aligned = torch.cat(outputs, dim=0).reshape(batch, height, width, self.n_anchors, channels).permute(0, 3, 4, 1, 2)
        attention = None
        if return_attention:
            attention = torch.cat(attention_chunks, dim=0).reshape(batch, height, width, self.n_head, self.n_anchors, time).permute(3, 0, 4, 5, 1, 2)
        return {"aligned": aligned, "attention": attention, **base}


class NaiveCrossAttention(AnchorCrossAttention):
    """B2: absolute-date, modality-aware standard anchor cross-attention."""

    def __init__(self, *args, **kwargs):
        kwargs["relative_time_bias"] = False
        super().__init__(*args, **kwargs)


class CTAlign(AnchorCrossAttention):
    """M1: B2 plus a learned per-head real relative-time logit bias."""

    def __init__(self, *args, **kwargs):
        kwargs["relative_time_bias"] = True
        super().__init__(*args, **kwargs)
