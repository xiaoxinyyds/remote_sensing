"""B2 models for the serial, single-holdout M2/M3 pilot.

M1 is always disabled. M2 can retain B2's existing modality embedding;
M3 removes it and adds an explicit, separately registered orbit embedding
only when requested. M3's private residual adapters already distinguish SAR
tracks, so disabling the explicit embedding is not an identity-blind claim.
Their corrections have zero spatial mean per frame/channel; only the explicit
orbit embedding can add a constant channel offset after the shared encoder.
The two SAR sequences retain their own dates, masks, and attention slices.

The configuration extends the existing experiment format with ``pilot``:
``active_modalities``, ``sar_features`` (plain/adapter), ``orbit_embedding``,
``orbit_gate``, and ``disable_modality_embedding``. All architectural flags
are independent. There is one SAR encoder registration in shared mode,
private per-track adapters, and one scorer shared across the orbit gate.
"""
from __future__ import annotations

import copy

import torch
from torch import nn

from .ct_align import AnchorCrossAttention
from .fusion_segmenter import MODALITY_CHANNELS, chain_frame_attention, pool_valid_frames
from .nextstage import (
    MODALITIES, ObservationOrbitSegmenter, _masked_weights, _module_config,
    _pooled_current, _relative_log_prior, visible_gap_features,
)


PILOT_DEFAULTS = {
    "active_modalities": list(MODALITIES), "sar_features": "plain",
    "orbit_embedding": False, "orbit_gate": False,
    "disable_modality_embedding": True,
}


def _pilot_config(config):
    options = copy.deepcopy(PILOT_DEFAULTS)
    extra = config.get("pilot", {})
    if not isinstance(extra, dict) or set(extra) - set(options):
        raise ValueError("Unknown or invalid pilot model configuration")
    options.update(copy.deepcopy(extra))
    active = options["active_modalities"]
    if (not isinstance(active, (list, tuple)) or not active
            or any(key not in MODALITIES for key in active)
            or len(set(active)) != len(active)):
        raise ValueError("active_modalities must be a nonempty unique subset of s2, s1a, s1d")
    # Canonical ordering is an interface convention, never a learned key ID.
    options["active_modalities"] = tuple(key for key in MODALITIES if key in active)
    if options["sar_features"] not in ("plain", "adapter"):
        raise ValueError("sar_features must be plain or adapter")
    for flag in ("orbit_embedding", "orbit_gate", "disable_modality_embedding"):
        if not isinstance(options[flag], bool):
            raise ValueError(f"{flag} must be boolean")
    return options


class PilotAnchorCrossAttention(AnchorCrossAttention):
    """The existing B2 operator, with restricted keys and optional ID removal."""

    def __init__(self, original, active_modalities, disable_modality_embedding):
        super().__init__(
            channels=original.channels, n_head=original.n_head,
            n_anchors=original.n_anchors, window=original.window,
            relative_time_bias=False, time_bias_hidden=original.time_bias_hidden,
            pixel_chunk_size=original.pixel_chunk_size,
            attention_dropout=original.attention_dropout.p,
        )
        self.active_modalities = tuple(active_modalities)
        state = original.state_dict()
        if disable_modality_embedding:
            del self.modality_embedding
            state = {key: value for key, value in state.items() if key != "modality_embedding"}
        self.load_state_dict(state, strict=True)

    def _prepare_memory(self, features, dates, masks):
        for name, values in (("features", features), ("dates", dates), ("masks", masks)):
            if not isinstance(values, dict) or set(values) != set(self.active_modalities):
                raise ValueError(f"{name} keys must match active_modalities")
        reference = features[self.active_modalities[0]]
        if not isinstance(reference, torch.Tensor) or reference.ndim != 5:
            raise ValueError("Each feature tensor must have shape [B,T,C,h,w]")
        batch, _, channels, height, width = reference.shape
        if batch < 1 or min(height, width) < 1 or channels != self.channels or not reference.is_floating_point():
            raise ValueError("Invalid batch/spatial/channel dimensions or feature dtype")
        memories, key_dates, key_masks, slices = [], [], [], {}
        start = 0
        for modality in self.active_modalities:
            feature, day, valid = features[modality], dates[modality], masks[modality]
            if not isinstance(feature, torch.Tensor) or feature.ndim != 5:
                raise ValueError(f"{modality}: feature tensor must be [B,T,C,h,w]")
            count = feature.shape[1]
            if (feature.shape != (batch, count, channels, height, width)
                    or feature.dtype != reference.dtype or feature.device != reference.device):
                raise ValueError("All modalities must share B/C/h/w, feature dtype and device")
            if (not isinstance(day, torch.Tensor) or not isinstance(valid, torch.Tensor)
                    or day.shape != (batch, count) or valid.shape != (batch, count)):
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
            if hasattr(self, "modality_embedding"):
                position = position + self.modality_embedding[MODALITIES.index(modality)].to(clean.dtype)
            memory = clean + position[..., None, None]
            memories.append(torch.where(valid[:, :, None, None, None], memory, 0.0))
            key_dates.append(clean_days)
            key_masks.append(valid)
            slices[modality] = (start, start + count)
            start += count
        return (torch.cat(memories, 1), torch.cat(key_dates, 1),
                torch.cat(key_masks, 1), slices)


class PilotResidualAdapter(nn.Module):
    """Private spatial corrections that preserve each input channel's mean.

    Center only the learned correction, never the encoder features or raw SAR
    intensities. This constraint is identical in every adapter-enabled arm and
    prevents private adapter biases from absorbing an explicit orbit vector.
    """

    def __init__(self, channels, ratio):
        super().__init__()
        hidden = max(1, channels // ratio)
        self.layers = nn.Sequential(
            nn.Conv2d(channels, hidden, 1), nn.ReLU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        nn.init.zeros_(self.layers[-1].weight)

    def forward(self, frames):
        residual = self.layers(frames).float()
        residual = residual - residual.mean(dim=(-2, -1), keepdim=True)
        return frames.float() + residual


class PilotSegmenter(ObservationOrbitSegmenter):
    """Restricted-input B2 with the existing M2 priors and optional M3 paths."""

    def __init__(self, base_config, modules, pilot):
        super().__init__(base_config, modules)
        self.pilot_config = copy.deepcopy(pilot)
        self.active_modalities = tuple(pilot["active_modalities"])
        self.active_sar = tuple(key for key in self.active_modalities if key != "s2")
        self.alignment = PilotAnchorCrossAttention(
            self.alignment, self.active_modalities, pilot["disable_modality_embedding"],
        )
        required = set(self.active_modalities)
        if self.sar_mode == "shared" and self.active_sar:
            required.difference_update(("s1a", "s1d"))
            required.add("s1a")
        for key in tuple(self.encoders):
            if key not in required:
                del self.encoders[key]
        channels = self.config["encoder_widths"][-1]
        if pilot["sar_features"] == "adapter" and self.active_sar:
            self.sar_adapters = nn.ModuleDict({
                key: PilotResidualAdapter(channels, modules["adapter_ratio"])
                for key in self.active_sar
            })
        if pilot["orbit_embedding"] and self.active_sar:
            self.orbit_embeddings = nn.ParameterDict({
                key: nn.Parameter(torch.zeros(1, channels, 1, 1)) for key in self.active_sar
            })
        if pilot["orbit_gate"] and self.active_sar:
            self.orbit_gate = nn.Sequential(
                nn.Linear(channels, modules["gate_hidden"]), nn.SiLU(),
                nn.Linear(modules["gate_hidden"], 1),
            )
            nn.init.zeros_(self.orbit_gate[-1].weight)
            nn.init.zeros_(self.orbit_gate[-1].bias)

    def encoder_for(self, modality):
        if modality not in self.active_modalities:
            raise KeyError(f"Inactive modality: {modality}")
        registered = "s1a" if modality in ("s1a", "s1d") and self.sar_mode == "shared" else modality
        return self.encoders[registered]

    def _validate_batch(self, batch):
        # The dataset's global presence order stays S2/S1A/S1D even when only
        # active arrays are supplied. Inactive arrays are never read or encoded.
        present = batch["modality_present"]
        if present.ndim != 2 or present.shape[1] != 3 or present.dtype != torch.bool or present.shape[0] < 1:
            raise ValueError("modality_present must be bool [B,3] in S2/S1A/S1D order")
        spatial_shape, device = None, None
        for key in self.active_modalities:
            channels = MODALITY_CHANNELS[key]
            image, dates, valid = batch[key], batch[f"dates_{key}"], batch[f"mask_{key}"]
            if (image.ndim != 5 or image.shape[0] != present.shape[0] or image.shape[1] < 1
                    or image.shape[2] != channels or not image.dtype.is_floating_point):
                raise ValueError(f"{key} must be floating [B,T>=1,{channels},H,W]")
            if spatial_shape is None:
                spatial_shape, device = image.shape[-2:], image.device
            if image.shape[-2:] != spatial_shape or image.device != device:
                raise ValueError("Modalities must share the same spatial grid and device")
            if dates.shape != image.shape[:2] or valid.shape != image.shape[:2] or valid.dtype != torch.bool:
                raise ValueError(f"{key}: dates and bool mask must have shape [B,T]")
            if dates.device != device or valid.device != device or present.device != device:
                raise ValueError("Images, dates, masks and modality_present must share one device")
            if dates.is_complex() or dates.dtype == torch.bool:
                raise ValueError("Dates must be real numeric day offsets")
            if not torch.equal(present[:, MODALITIES.index(key)], valid.any(1)):
                raise ValueError(f"{key}: modality_present disagrees with mask.any(T)")
            if not bool(torch.isfinite(dates[valid]).all()):
                raise ValueError(f"{key}: a valid acquisition date is not finite")
            for row in range(len(valid)):
                observed = dates[row][valid[row]]
                if len(observed) > 1 and bool((observed[1:] < observed[:-1]).any()):
                    raise ValueError(f"{key}: valid acquisition dates must be nondecreasing")
        if any(size % self.factor for size in spatial_shape) or min(spatial_shape) < self.factor * 2:
            raise ValueError(f"H/W must be divisible by {self.factor} and at least {self.factor * 2}")

    def _encode(self, batch):
        encoded = {
            key: self.encoder_for(key)(batch[key], batch[f"mask_{key}"])
            for key in self.active_modalities
        }
        for key in self.active_sar:
            value = encoded[key]
            frames = value["features"][-1]
            corrected = frames.float()
            if hasattr(self, "sar_adapters") and len(frames):
                step = self.config["frame_chunk_size"] or len(frames)
                corrected = torch.cat([
                    self.sar_adapters[key](frames[first:first + step])
                    for first in range(0, len(frames), step)
                ], 0)
            if hasattr(self, "orbit_embeddings"):
                corrected = corrected + self.orbit_embeddings[key]
            dense = corrected.new_zeros((value["batch"] * value["time"], *corrected.shape[1:]))
            if len(frames):
                dense = dense.index_copy(0, value["flat_indices"], corrected)
            value["bottom"] = dense.reshape(value["batch"], value["time"], *corrected.shape[1:])
        return encoded

    def _priors(self, batch, encoded):
        anchors = self.alignment.anchor_dates
        pooled = torch.stack([
            _pooled_current(encoded[key]["bottom"], batch[f"mask_{key}"])
            for key in self.active_modalities
        ], 1)
        present = torch.stack([batch[f"mask_{key}"].any(1) for key in self.active_modalities], 1)
        stats = torch.stack([
            visible_gap_features(batch[f"dates_{key}"], batch[f"mask_{key}"], anchors, self.alignment.window)
            for key in self.active_modalities
        ], 2)
        prior = pooled.new_zeros((len(pooled), len(anchors), len(self.active_modalities)), dtype=torch.float32)
        modality_weights = _masked_weights(prior, present)
        if self.gate_mode != "none":
            visible = stats if self.gate_mode == "gap" else torch.zeros_like(stats)
            gate_input = torch.cat([pooled[:, None].expand(-1, len(anchors), -1, -1), visible], -1)
            raw = self.reliability_gate(gate_input).squeeze(-1).float()
            modality_weights = _masked_weights(self.gate_logit_bound * torch.tanh(raw), present)
            prior = prior + _relative_log_prior(modality_weights, present)
        orbit_weights = None
        if hasattr(self, "orbit_gate"):
            radar_indices = [self.active_modalities.index(key) for key in self.active_sar]
            radar_present = present[:, radar_indices]
            raw = self.orbit_gate(pooled[:, radar_indices]).squeeze(-1).float()
            orbit_weights = _masked_weights(
                (self.gate_logit_bound * torch.tanh(raw))[:, None], radar_present,
            )[:, 0]
            orbit_prior = _relative_log_prior(orbit_weights[:, None], radar_present).expand(-1, len(anchors), -1)
            # Build rather than assign into a gradient-carrying tensor.
            prior = torch.stack([
                prior[:, :, i] + orbit_prior[:, :, self.active_sar.index(key)]
                if key in self.active_sar else prior[:, :, i]
                for i, key in enumerate(self.active_modalities)
            ], -1)
        bias = torch.cat([
            prior[:, :, i:i + 1].expand(-1, -1, batch[key].shape[1])
            for i, key in enumerate(self.active_modalities)
        ], -1)
        return bias, modality_weights, stats, orbit_weights

    @staticmethod
    def _prototype_aux(batch, encoded):
        features, valid, present = {}, {}, {}
        for key, value in encoded.items():
            mask = batch[f"mask_{key}"]
            bottom = value["bottom"]
            clean = torch.where(mask[:, :, None, None, None], bottom, 0.0)
            denominator = mask.sum(1).clamp_min(1).to(bottom.dtype)[:, None, None, None]
            features[key] = clean.sum(1) / denominator
            present[key] = mask.any(1)
            # There is no pixel-level acquisition mask in this dataset. The
            # loss also intersects these cells with resized valid label masks.
            valid[key] = present[key][:, None, None].expand(-1, *bottom.shape[-2:])
        return {"prototype_features": features, "prototype_valid": valid, "prototype_present": present}

    def forward(self, batch, return_aux=False):
        self._validate_batch(batch)
        encoded = self._encode(batch)
        bias, modality_weights, stats, orbit_weights = self._priors(batch, encoded)
        alignment = self.alignment(
            {key: value["bottom"] for key, value in encoded.items()},
            {key: batch[f"dates_{key}"] for key in encoded},
            {key: batch[f"mask_{key}"] for key in encoded},
            return_attention=True, additive_bias=bias,
        )
        aligned = alignment["aligned"]
        rows = alignment["has_observations"].nonzero(as_tuple=False).flatten()
        batch_size, anchors, channels, height, width = aligned.shape
        out = aligned.float().mean(1)
        temporal_attention = torch.zeros(
            (self.config["n_head"], batch_size, anchors, height, width),
            device=aligned.device, dtype=torch.float32,
        )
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
            for key, value in encoded.items():
                first, last = alignment["modality_slices"][key]
                skips.append(pool_valid_frames(
                    value["features"][level], frame_attention[:, :, first:last], value["flat_indices"],
                    batch=value["batch"], time=value["time"], chunk_size=self.config["frame_chunk_size"],
                ))
            skip = skips[0]
            for next_skip in skips[1:]:
                skip = skip + next_skip
            out = up(out, skip)
        result = {"logits": self.segmentation_head(out)}
        if return_aux:
            attention_mass = torch.stack([
                alignment["attention"][:, :, :, first:last].sum(3).mean((0, 3, 4))
                for first, last in alignment["modality_slices"].values()
            ], -1)
            prototype = self._prototype_aux(batch, encoded)
            result["aux"] = {
                "anchor_features": aligned, "anchor_attention": alignment["attention"],
                "temporal_attention": temporal_attention, "frame_attention": frame_attention,
                "anchor_dates": alignment["anchor_dates"], "modality_slices": alignment["modality_slices"],
                "has_observations": alignment["has_observations"],
                "active_modalities": self.active_modalities, "active_sar": self.active_sar,
                "modality_weights": modality_weights, "gap_stats": stats,
                "orbit_weights": orbit_weights, "attention_modality_mass": attention_mass,
                **prototype,
            }
            result.update(prototype)
        return result


def build_model(config):
    """Build a fresh model; no labels, teacher state, or checkpoint are read."""
    if not isinstance(config, dict) or not isinstance(config.get("model"), dict):
        raise ValueError("build_model expects an experiment config containing model")
    base = copy.deepcopy(config["model"])
    base.setdefault("variant", "b2")
    if base["variant"] != "b2":
        raise ValueError("The single-holdout pilot fixes B2 and disables M1")
    modules = _module_config(config)
    if modules["sar_mode"] == "orbit":
        raise ValueError("Pilot sar_mode must be independent/shared; use explicit pilot flags for M3")
    return PilotSegmenter(base, modules, _pilot_config(config))
