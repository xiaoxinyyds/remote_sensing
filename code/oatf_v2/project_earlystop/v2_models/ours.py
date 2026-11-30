"""OATF-Net V2 candidate for the PASTIS-R comparison.

Independent S2, S1A and S1D encoders pool observations close to shared
calendar anchors. Less optical support increases the relative contribution
allowed to nearby SAR. Availability masks govern both fusion and the
shared decoder's skips. See DESIGN_OURS.md for the choices made here.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from oatf.models.fusion_segmenter import (
    DEFAULT_CONFIG,
    MODALITY_CHANNELS,
    CrossModalSegmenter,
    SpatialSequenceEncoder,
    pool_valid_frames,
)
from oatf.models.spatial import UpConvBlock
from oatf.models.temporal import LTAE2d


def _masked_softmax(scores, valid, dim):
    """Normalize over valid choices and return zero for an empty slice."""
    has_observation = valid.any(dim=dim, keepdim=True)
    masked = scores.masked_fill(~valid, float("-inf"))
    finite = torch.where(has_observation, masked, 0.0)
    return torch.softmax(finite, dim=dim).masked_fill(~valid, 0.0)


class OATFNetV2(nn.Module):
    _validate_batch = CrossModalSegmenter._validate_batch

    def __init__(self, model_config):
        super().__init__()
        supplied = dict(model_config)
        self.local_window_days = float(supplied.pop("local_window_days", 45.0))
        self.distance_scale_days = float(supplied.pop("distance_scale_days", 20.0))
        self.radar_compensation = float(supplied.pop("radar_compensation", 1.0))
        variant = supplied.pop("variant", "v2")
        if variant not in ("b2", "v2", "oatf_net_v2"):
            raise ValueError("OATF-Net V2 requires its own model, not an M1 variant")
        unknown = set(supplied) - set(DEFAULT_CONFIG)
        if unknown:
            raise ValueError(f"Unknown OATF-Net V2 model configuration: {', '.join(sorted(unknown))}")
        resolved = {**DEFAULT_CONFIG, **supplied}
        CrossModalSegmenter._validate_config(resolved)
        self.config = {**resolved, "variant": "v2"}
        encoder = resolved["encoder_widths"]
        decoder = resolved["decoder_widths"]
        channels = encoder[-1]
        heads = resolved["n_head"]
        anchors = resolved["anchor_count"]
        start, end = resolved["time_window"]
        spacing = (end - start) / anchors
        if not math.isfinite(self.local_window_days) or self.local_window_days < spacing / 2:
            raise ValueError("The local radius must cover the gaps between consecutive anchors")
        if not math.isfinite(self.distance_scale_days) or self.distance_scale_days <= 0:
            raise ValueError("The distance scale must be finite and positive")
        if not math.isfinite(self.radar_compensation) or self.radar_compensation < 0:
            raise ValueError("The radar compensation must be finite and nonnegative")
        self.register_buffer("anchor_days", start + spacing * (torch.arange(anchors, dtype=torch.float32) + 0.5))
        self.factor = 2 ** (len(encoder) - 1)
        self.encoders = nn.ModuleDict({
            key: SpatialSequenceEncoder(bands, resolved) for key, bands in MODALITY_CHANNELS.items()
        })
        self.expert_scores = nn.ModuleDict({
            key: nn.Sequential(nn.Linear(channels + 2, 32), nn.SiLU(), nn.Linear(32, 1))
            for key in MODALITY_CHANNELS
        })
        for score in self.expert_scores.values():
            nn.init.zeros_(score[-1].weight)
            nn.init.zeros_(score[-1].bias)
        self.temporal_encoder = LTAE2d(
            channels, heads, resolved["d_k"], resolved["d_model"],
            resolved["temporal_dropout"], resolved["attention_dropout"],
        )
        self.empty_feature = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.up_blocks = nn.ModuleList(
            UpConvBlock(decoder[level], decoder[level - 1], encoder[level - 1], padding_mode=resolved["padding_mode"])
            for level in range(len(encoder) - 1, 0, -1)
        )
        self.segmentation_head = nn.Conv2d(decoder[0], resolved["num_classes"], 1)

    def _local_weights(self, dates, observed):
        dates = torch.where(observed, dates.float(), 0.0)
        distance = (dates[:, None, :] - self.anchor_days[None, :, None]).abs()
        inside = observed[:, None, :] & (distance <= self.local_window_days)
        if bool((observed & ~inside.any(dim=1)).any()):
            raise ValueError("A valid acquisition date is not covered by the configured V2 anchor windows")
        nearest = distance.masked_fill(~inside, self.local_window_days).amin(dim=-1)
        count = inside.sum(dim=-1)
        weights = _masked_softmax(-distance / self.distance_scale_days, inside, dim=-1)
        return weights, count, nearest

    def forward(self, batch, return_aux=False):
        self._validate_batch(batch)
        features, scores, support, local_weights = [], [], [], {}
        optical_deficit = None
        encoded = {}
        for key, encoder in self.encoders.items():
            observed = batch[f"mask_{key}"]
            values = encoder(batch[key], observed)
            encoded[key] = values
            weights, count, nearest = self._local_weights(batch[f"dates_{key}"], observed)
            local_weights[key] = weights
            anchor_feature = torch.einsum("bkt,btchw->bkchw", weights, values["bottom"])
            features.append(anchor_feature)
            support.append(count > 0)
            scaled_nearest = nearest / self.local_window_days
            quality = torch.stack((count.float().log1p(), scaled_nearest), dim=-1)
            summary = torch.cat((anchor_feature.mean(dim=(-1, -2)).float(), quality), dim=-1)
            score = self.expert_scores[key](summary).squeeze(-1).float() - scaled_nearest
            if key == "s2":
                optical_quality = (-nearest / self.distance_scale_days).exp() * (-count.float()).expm1().neg()
                optical_deficit = self.radar_compensation * (1.0 - optical_quality)
            else:
                score = score + optical_deficit
            scores.append(score)

        available = torch.stack(support, dim=-1)
        fusion = _masked_softmax(torch.stack(scores, dim=-1), available, dim=-1)
        aligned = sum(feature.float() * fusion[:, :, index, None, None, None]
                      for index, feature in enumerate(features))
        anchor_mask = available.any(dim=-1)
        rows = anchor_mask.any(dim=1).nonzero(as_tuple=False).flatten()
        batch_size, anchors, channels, height, width = aligned.shape
        output = self.empty_feature.expand(batch_size, channels, height, width)
        temporal_attention = aligned.new_zeros((self.config["n_head"], batch_size, anchors, height, width))
        if len(rows):
            positions = self.anchor_days[None, :].expand(len(rows), -1)
            temporal, attention = self.temporal_encoder(
                aligned.index_select(0, rows), positions, anchor_mask.index_select(0, rows),
            )
            output = output.index_copy(0, rows, temporal.to(output.dtype))
            temporal_attention = temporal_attention.index_copy(1, rows, attention.to(temporal_attention.dtype))

        frame_attention = {}
        with torch.autocast(device_type=aligned.device.type, enabled=False):
            for index, (key, weights) in enumerate(local_weights.items()):
                effective = weights * fusion[:, :, index, None]
                frame_attention[key] = torch.einsum("nbkxy,bkt->nbtxy", temporal_attention, effective)
        for decoder_index, up in enumerate(self.up_blocks):
            level = len(self.up_blocks) - decoder_index - 1
            skip = sum(pool_valid_frames(
                values["features"][level], frame_attention[key], values["flat_indices"],
                batch=values["batch"], time=values["time"], chunk_size=self.config["frame_chunk_size"],
            ) for key, values in encoded.items())
            output = up(output, skip)

        result = {"logits": self.segmentation_head(output)}
        if return_aux:
            result["aux"] = {"anchor_days": self.anchor_days, "anchor_available": available,
                             "fusion_weights": fusion, "local_weights": local_weights}
        return result


def build_model(config):
    return OATFNetV2(config["model"])
