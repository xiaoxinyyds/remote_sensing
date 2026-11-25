"""B2-based observation-gap and shared-SAR/orbit experiments.

The old B2 model is returned literally when both modules are disabled. M2
adds bounded, input-visible reliability priors to the existing attention.
M3 shares the SAR CNN and optionally adds orbit-specific low-resolution
corrections plus an ascending/descending prior. Both priors travel through
the same attention used for temporal aggregation and decoder skip pooling.

The shared SAR module is registered only once, as ``encoders.s1a``. The
``encoder_for`` method also returns it for s1d. Consequently shared-SAR
checkpoints intentionally have no ``encoders.s1d.*`` copy. These experiments
start from scratch; a three-independent-encoder B2 checkpoint is not a
drop-in warm start for shared SAR.
"""
from __future__ import annotations

import copy
import math
from numbers import Real

import torch
from torch import nn

from .fusion_segmenter import CrossModalSegmenter, MODALITY_CHANNELS, chain_frame_attention, pool_valid_frames

MODALITIES = tuple(MODALITY_CHANNELS)
MODULE_DEFAULTS = {
    "gate_mode": "none", "sar_mode": "independent", "gate_hidden": 32,
    "adapter_ratio": 8, "gate_logit_bound": 2.0,
}


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _module_config(config):
    modules = copy.deepcopy(MODULE_DEFAULTS)
    extra = config.get("modules", {})
    if not isinstance(extra, dict) or set(extra) - set(modules):
        raise ValueError("Unknown or invalid next-stage module configuration")
    modules.update(extra)
    if modules["gate_mode"] not in ("none", "features", "gap"):
        raise ValueError("gate_mode must be none, features or gap")
    if modules["sar_mode"] not in ("independent", "shared", "orbit"):
        raise ValueError("sar_mode must be independent, shared or orbit")
    _positive_int(modules["gate_hidden"], "gate_hidden")
    _positive_int(modules["adapter_ratio"], "adapter_ratio")
    bound = modules["gate_logit_bound"]
    if isinstance(bound, bool) or not isinstance(bound, Real) or not math.isfinite(bound) or bound <= 0:
        raise ValueError("gate_logit_bound must be a finite positive number")
    return modules


def visible_gap_features(dates, valid, anchors, window):
    """Return [B,K,4] from CURRENT dates/mask only.

    Entries are log1p(count)/log(129), boundary-inclusive largest gap divided
    by the fixed window length, nearest visible observation per anchor divided
    by that length, and presence. Missing rows have count0/gap1/nearest1/
    present0. No original count or deleted date is accepted by this function.
    Padding dates may be NaN and do not contribute.
    """
    if dates.ndim != 2 or valid.shape != dates.shape or valid.dtype != torch.bool:
        raise ValueError("dates and bool mask must be [B,T]")
    if anchors.ndim != 1 or len(anchors) < 1 or dates.shape[1] < 1:
        raise ValueError("At least one anchor and a masked placeholder slot are required")
    start, end = map(float, window)
    duration = end - start
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Observation window must be finite and increasing")
    with torch.autocast(device_type=dates.device.type, enabled=False):
        days = torch.where(valid, dates, 0).float()
        if not bool(torch.isfinite(days).all()):
            raise ValueError("A current visible date is not finite")
        if bool((((days < start) | (days > end)) & valid).any()):
            raise ValueError("Visible dates must be within the fixed observation window")
        count = valid.sum(1)
        present = count > 0
        ordered = days.masked_fill(~valid, float("inf")).sort(1).values
        if dates.shape[1] > 1:
            pair_valid = torch.isfinite(ordered[:, 1:]) & torch.isfinite(ordered[:, :-1])
            internal = torch.where(pair_valid, ordered[:, 1:] - ordered[:, :-1], 0).amax(1)
        else:
            internal = days.new_zeros(len(days))
        first = days.masked_fill(~valid, float("inf")).amin(1)
        last = days.masked_fill(~valid, float("-inf")).amax(1)
        first_gap = torch.where(present, first - start, duration)
        last_gap = torch.where(present, end - last, duration)
        maximum = torch.maximum(internal, torch.maximum(first_gap, last_gap))
        distance = (anchors.float()[None, :, None] - days[:, None, :]).abs()
        nearest = distance.masked_fill(~valid[:, None], float("inf")).amin(2)
        nearest = torch.where(present[:, None], nearest, duration)
        n_anchor = len(anchors)
        features = torch.stack([
            (torch.log1p(count.float()) / math.log(129.0))[:, None].expand(-1, n_anchor),
            (maximum / duration)[:, None].expand(-1, n_anchor),
            nearest / duration,
            present.float()[:, None].expand(-1, n_anchor),
        ], dim=-1)
    return features


def _masked_weights(logits, present):
    """Normalize the last axis; all-missing rows are exactly zero."""
    valid = present[:, None, :].expand_as(logits)
    any_present = present.any(1)[:, None, None]
    masked = logits.float().masked_fill(~valid, float("-inf"))
    safe = torch.where(any_present, masked, 0)
    return torch.where(valid, torch.softmax(safe, dim=-1), 0.0)


def _relative_log_prior(weights, present):
    """A uniform prior is zero; absent branches never create -inf/NaN."""
    number = present.sum(1).clamp_min(1).float()[:, None, None]
    scaled = weights.float() * number
    # Inactive entries are replaced by1 BEFORE log, preserving finite gradients.
    return torch.log(torch.where(present[:, None], scaled, 1.0).clamp_min(torch.finfo(torch.float32).tiny))


def _pooled_current(bottom, valid):
    clean = torch.where(valid[:, :, None, None, None], bottom, 0.0).float()
    denominator = valid.sum(1).clamp_min(1).float()[:, None] * bottom.shape[-2] * bottom.shape[-1]
    return clean.sum((1, 3, 4)) / denominator


class ResidualOrbitAdapter(nn.Module):
    """Small correction at low resolution; initial correction is exactly0."""
    def __init__(self, channels, ratio):
        super().__init__()
        hidden = max(1, channels // ratio)
        self.layers = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.ReLU(), nn.Conv2d(hidden, channels, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
        self.orbit_offset = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, frames):
        return frames.float() + self.layers(frames).float() + self.orbit_offset


class ObservationOrbitSegmenter(CrossModalSegmenter):
    """B2 with separately switchable M2 and M3 execution paths."""
    def __init__(self, base_config, modules):
        super().__init__(base_config)
        self.module_config = copy.deepcopy(modules)
        self.gate_mode = modules["gate_mode"]
        self.sar_mode = modules["sar_mode"]
        self.gate_logit_bound = float(modules["gate_logit_bound"])
        channels = self.config["encoder_widths"][-1]
        if self.sar_mode != "independent":
            # Keep exactly one registered SAR module. The discarded independent
            # encoder is not optimized or serialized under a second alias.
            del self.encoders["s1d"]
        if self.gate_mode != "none":
            self.reliability_gate = nn.Sequential(
                nn.Linear(channels + 4, modules["gate_hidden"]), nn.SiLU(), nn.Linear(modules["gate_hidden"], 1),
            )
            nn.init.zeros_(self.reliability_gate[-1].weight)
            nn.init.zeros_(self.reliability_gate[-1].bias)
        if self.sar_mode == "orbit":
            self.orbit_adapters = nn.ModuleDict({
                key: ResidualOrbitAdapter(channels, modules["adapter_ratio"]) for key in ("s1a", "s1d")
            })
            self.orbit_gate = nn.Sequential(nn.Linear(channels, modules["gate_hidden"]), nn.SiLU(), nn.Linear(modules["gate_hidden"], 1))
            nn.init.zeros_(self.orbit_gate[-1].weight)
            nn.init.zeros_(self.orbit_gate[-1].bias)

    def encoder_for(self, modality):
        if modality not in MODALITIES:
            raise KeyError(modality)
        return self.encoders["s1a" if modality == "s1d" and self.sar_mode != "independent" else modality]

    def _encode(self, batch):
        encoded = {key: self.encoder_for(key)(batch[key], batch[f"mask_{key}"]) for key in MODALITIES}
        if self.sar_mode == "orbit":
            for key in ("s1a", "s1d"):
                value = encoded[key]
                frames = value["features"][-1]
                if len(frames):
                    step = self.config["frame_chunk_size"] or len(frames)
                    adapted = torch.cat([self.orbit_adapters[key](frames[i:i + step]) for i in range(0, len(frames), step)], 0)
                else:
                    adapted = frames.float()
                # Low-resolution corrections affect attention and its skip
                # weights; high-resolution SAR skips retain their own content.
                dense = adapted.new_zeros((value["batch"] * value["time"], *adapted.shape[1:]))
                if len(frames):
                    dense = dense.index_copy(0, value["flat_indices"], adapted)
                value["bottom"] = dense.reshape(value["batch"], value["time"], *adapted.shape[1:])
        return encoded

    def _priors(self, batch, encoded):
        anchors = self.alignment.anchor_dates
        pooled = torch.stack([_pooled_current(encoded[key]["bottom"], batch[f"mask_{key}"]) for key in MODALITIES], 1)
        present = torch.stack([batch[f"mask_{key}"].any(1) for key in MODALITIES], 1)
        stats = torch.stack([visible_gap_features(batch[f"dates_{key}"], batch[f"mask_{key}"], anchors, self.alignment.window) for key in MODALITIES], 2)
        shape = (len(pooled), len(anchors), len(MODALITIES))
        prior = pooled.new_zeros(shape, dtype=torch.float32)
        # The aux weights are PRIOR weights, not actual attention masses.
        modality_weights = _masked_weights(prior, present)
        if self.gate_mode != "none":
            visible = stats if self.gate_mode == "gap" else torch.zeros_like(stats)
            gate_input = torch.cat([pooled[:, None].expand(-1, len(anchors), -1, -1), visible], -1)
            raw = self.reliability_gate(gate_input).squeeze(-1).float()
            bounded = self.gate_logit_bound * torch.tanh(raw)
            modality_weights = _masked_weights(bounded, present)
            prior = prior + _relative_log_prior(modality_weights, present)
        orbit_weights = None
        if self.sar_mode == "orbit":
            raw = self.orbit_gate(pooled[:, 1:]).squeeze(-1).float()
            orbit_weights = _masked_weights((self.gate_logit_bound * torch.tanh(raw))[:, None], present[:, 1:])[:, 0]
            orbit_prior = _relative_log_prior(orbit_weights[:, None], present[:, 1:]).expand(-1, len(anchors), -1)
            prior = torch.cat([prior[:, :, :1], prior[:, :, 1:] + orbit_prior], -1)
        # Repeat a modality prior over its original T slots. Padding is still
        # masked by AnchorCrossAttention, and all image values stay unchanged.
        bias = torch.cat([prior[:, :, i:i + 1].expand(-1, -1, batch[key].shape[1]) for i, key in enumerate(MODALITIES)], -1)
        return bias, modality_weights, stats, orbit_weights

    def forward(self, batch, return_aux=False):
        self._validate_batch(batch)
        encoded = self._encode(batch)
        bias, modality_weights, stats, orbit_weights = self._priors(batch, encoded)
        alignment = self.alignment(
            {key: encoded[key]["bottom"] for key in MODALITIES},
            {key: batch[f"dates_{key}"] for key in MODALITIES},
            {key: batch[f"mask_{key}"] for key in MODALITIES}, return_attention=True,
            additive_bias=bias,
        )
        aligned = alignment["aligned"]
        rows = alignment["has_observations"].nonzero(as_tuple=False).flatten()
        batch_size, anchors, channels, height, width = aligned.shape
        out = aligned.float().mean(1)
        temporal_attention = torch.zeros((self.config["n_head"], batch_size, anchors, height, width), device=aligned.device, dtype=torch.float32)
        if len(rows):
            positions = alignment["anchor_dates"][None].expand(len(rows), -1)
            anchor_mask = torch.ones((len(rows), anchors), dtype=torch.bool, device=aligned.device)
            observed_out, observed_attention = self.temporal_encoder(aligned.index_select(0, rows), positions, anchor_mask)
            out = out.index_copy(0, rows, observed_out.to(out.dtype))
            temporal_attention = temporal_attention.index_copy(1, rows, observed_attention.to(temporal_attention.dtype))
        frame_attention = chain_frame_attention(alignment["attention"], temporal_attention)
        for decoder_index, up in enumerate(self.up_blocks):
            level = len(self.config["encoder_widths"]) - decoder_index - 2
            skips = []
            for key in MODALITIES:
                value = encoded[key]
                first, last = alignment["modality_slices"][key]
                skips.append(pool_valid_frames(value["features"][level], frame_attention[:, :, first:last], value["flat_indices"], batch=value["batch"], time=value["time"], chunk_size=self.config["frame_chunk_size"]))
            out = up(out, skips[0] + skips[1] + skips[2])
        result = {"logits": self.segmentation_head(out)}
        if return_aux:
            attention_mass = torch.stack([alignment["attention"][:, :, :, first:last].sum(3).mean((0, 3, 4)) for first, last in alignment["modality_slices"].values()], -1)
            result["aux"] = {
                "anchor_features": aligned, "anchor_attention": alignment["attention"],
                "temporal_attention": temporal_attention, "frame_attention": frame_attention,
                "anchor_dates": alignment["anchor_dates"], "modality_slices": alignment["modality_slices"],
                "has_observations": alignment["has_observations"],
                "modality_weights": modality_weights, "gap_stats": stats,
                "orbit_weights": orbit_weights, "attention_modality_mass": attention_mass,
            }
        return result


def build_model(config):
    """Build from the entire experiment JSON, with no checkpoint loading."""
    if not isinstance(config, dict) or not isinstance(config.get("model"), dict):
        raise ValueError("build_model expects an experiment config containing model")
    modules = _module_config(config)
    base = copy.deepcopy(config["model"])
    base.setdefault("variant", "b2")
    if modules["gate_mode"] == "none" and modules["sar_mode"] == "independent":
        return CrossModalSegmenter(base)
    if base["variant"] != "b2":
        raise ValueError("M2/M3 experiments use B2; relative-time M1 must be disabled")
    return ObservationOrbitSegmenter(base, modules)
