"""OATF-Net V2.1 with adaptive anchors and optical-guided residual fusion."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from oatf.models.adaptive_temporal import AdaptiveTemporalAggregator
from oatf.models.fusion_segmenter import (
    DEFAULT_CONFIG,
    MODALITY_CHANNELS,
    CrossModalSegmenter,
    SpatialSequenceEncoder,
    pool_valid_frames,
)
from oatf.models.residual_fusion import DualOrbitAggregation, OpticalSARResidual
from oatf.models.spatial import UpConvBlock
from oatf.models.temporal import LTAE2d
from oatf.nextstage.losses import masked_dice_loss


def independent_skip_attention(temporal_attention, local, beta):
    """Map anchor attention to original frames, normalizing optical and SAR independently."""
    with torch.autocast(device_type=temporal_attention.device.type, enabled=False):
        g = temporal_attention.float()
        optical = torch.einsum("nbkxy,bkt->nbtxy", g, local["s2"]["weights"].float())
        ascending = torch.einsum("nbkxy,bkt->nbtxy", g, local["s1a"]["weights"].float() * beta[:, :, 0, None].float())
        descending = torch.einsum("nbkxy,bkt->nbtxy", g, local["s1d"]["weights"].float() * beta[:, :, 1, None].float())
        optical_mass = optical.sum(dim=2, keepdim=True)
        radar_mass = ascending.sum(dim=2, keepdim=True) + descending.sum(dim=2, keepdim=True)
        # The numerical floor keeps empty branches at zero and limits
        # amplification of vanishing attention mass.
        optical_mass = optical_mass.clamp_min(1e-6)
        radar_mass = radar_mass.clamp_min(1e-6)
        return {"s2": optical / optical_mass, "s1a": ascending / radar_mass, "s1d": descending / radar_mass}


class OATFNetV21(nn.Module):
    _validate_batch = CrossModalSegmenter._validate_batch

    def __init__(self, model_config, dice_weight=0.5):
        super().__init__()
        supplied = dict(model_config)
        variant = supplied.pop("variant", "v21")
        if variant not in ("b2", "v21"):
            raise ValueError("The OATF-Net V2.1 adapter requires model.variant b2 or v21")
        local_window_days = float(supplied.pop("local_window_days", 20.0))
        distance_scale_days = float(supplied.pop("distance_scale_days", 10.0))
        content_dim = supplied.pop("content_dim", 32)
        supplied.setdefault("anchor_count", 24)
        unknown = set(supplied) - set(DEFAULT_CONFIG)
        if unknown:
            raise ValueError(f"Unknown OATF-Net V2.1 model configuration: {', '.join(sorted(unknown))}")
        resolved = {**DEFAULT_CONFIG, **supplied, "variant": "b2"}
        CrossModalSegmenter._validate_config(resolved)
        self.config = {
            **resolved, "variant": "v21", "local_window_days": local_window_days,
            "distance_scale_days": distance_scale_days, "content_dim": content_dim,
        }

        if isinstance(dice_weight, bool) or not isinstance(dice_weight, (int, float)) or not math.isfinite(dice_weight) or dice_weight < 0:
            raise ValueError("dice_weight must be finite and nonnegative")
        self.dice_weight = float(dice_weight)
        encoder = resolved["encoder_widths"]
        decoder = resolved["decoder_widths"]
        channels = encoder[-1]
        start, end = resolved["time_window"]
        self.factor = 2 ** (len(encoder) - 1)
        self.encoders = nn.ModuleDict({
            key: SpatialSequenceEncoder(bands, resolved) for key, bands in MODALITY_CHANNELS.items()
        })
        self.local = nn.ModuleDict({
            key: AdaptiveTemporalAggregator(
                channels, resolved["anchor_count"], content_dim, start, end, local_window_days, distance_scale_days,
            )
            for key in MODALITY_CHANNELS
        })
        self.orbit_fusion = DualOrbitAggregation(channels, local_window_days)
        self.anchor_fusion = OpticalSARResidual(channels)
        self.temporal_encoder = LTAE2d(
            channels, resolved["n_head"], resolved["d_k"], resolved["d_model"],
            resolved["temporal_dropout"], resolved["attention_dropout"],
        )
        self.empty_feature = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.skip_fusions = nn.ModuleList(OpticalSARResidual(width) for width in encoder[:-1])
        self.up_blocks = nn.ModuleList(
            UpConvBlock(decoder[level], decoder[level - 1], encoder[level - 1], padding_mode=resolved["padding_mode"])
            for level in range(len(encoder) - 1, 0, -1)
        )
        self.segmentation_head = nn.Conv2d(decoder[0], resolved["num_classes"], 1)

    @property
    def anchor_days(self):
        return self.local["s2"].anchor_days

    def aggregate_valid_anchors(self, aligned, anchor_mask):
        rows = anchor_mask.any(dim=1).nonzero(as_tuple=False).flatten()
        batch, anchors, channels, height, width = aligned.shape
        output = self.empty_feature.expand(batch, channels, height, width)
        attention = aligned.new_zeros((self.config["n_head"], batch, anchors, height, width), dtype=torch.float32)
        if len(rows):
            positions = self.anchor_days[None, :].expand(len(rows), -1)
            # Dropout still regularizes the bottleneck. Decoder skips use the
            # pre-dropout distribution to retain weakly supported modalities.
            valid_output, valid_attention = self.temporal_encoder(
                aligned.index_select(0, rows), positions, anchor_mask.index_select(0, rows),
                return_pre_dropout_attention=True,
            )
            output = output.index_copy(0, rows, valid_output.to(output.dtype))
            attention = attention.index_copy(1, rows, valid_attention)
        return output, attention

    def _pool_skip(self, values, attention, level):
        return pool_valid_frames(
            values["features"][level], attention, values["flat_indices"],
            batch=values["batch"], time=values["time"], chunk_size=self.config["frame_chunk_size"],
        )

    def forward(self, batch, return_aux=False):
        self._validate_batch(batch)
        encoded = {
            key: encoder(batch[key], batch[f"mask_{key}"]) for key, encoder in self.encoders.items()
        }
        local = {
            key: self.local[key](values["bottom"], batch[f"dates_{key}"], batch[f"mask_{key}"])
            for key, values in encoded.items()
        }
        optical = local["s2"]
        radar, beta, radar_support, radar_present = self.orbit_fusion(local["s1a"], local["s1d"])
        optical_present = optical["present"]
        aligned = self.anchor_fusion(
            optical["features"].flatten(0, 1), radar.flatten(0, 1),
            optical["support"].flatten(), radar_support.flatten(),
            optical_present.flatten(), radar_present.flatten(), return_gate_mean=return_aux,
        )
        if return_aux:
            aligned, mean = aligned
            gate_means = {"bottleneck": mean}

        anchor_mask = optical_present | radar_present
        out, temporal_attention = self.aggregate_valid_anchors(aligned.reshape_as(radar), anchor_mask)
        frame_attention = independent_skip_attention(temporal_attention, local, beta)
        global_quality = (
            optical["support"].mean(dim=1), radar_support.mean(dim=1),
            optical_present.any(dim=1), radar_present.any(dim=1),
        )
        for index, up in enumerate(self.up_blocks):
            level = len(self.up_blocks) - 1 - index
            skip_o = self._pool_skip(encoded["s2"], frame_attention["s2"], level)
            skip_r = (
                self._pool_skip(encoded["s1a"], frame_attention["s1a"], level)
                + self._pool_skip(encoded["s1d"], frame_attention["s1d"], level)
            )
            skip = self.skip_fusions[level](skip_o, skip_r, *global_quality, return_gate_mean=return_aux)
            if return_aux:
                skip, gate_means[f"skip_{level}"] = skip
            out = up(out, skip)

        logits = self.segmentation_head(out)
        result = {"logits": logits}
        if self.training and "label" in batch:
            labels = batch["label"]
            with torch.autocast(device_type=logits.device.type, enabled=False):
                valid_count = (labels != -100).sum().clamp_min(1)
                ce = F.cross_entropy(logits.float(), labels, ignore_index=-100, reduction="sum") / valid_count
                dice = masked_dice_loss(logits, labels)
            result["training_loss"] = ce + self.dice_weight * dice
            result["dice_loss"] = dice.detach()
        if return_aux:
            result["aux"] = {
                "anchor_days": self.anchor_days.detach(),
                "anchor_mask": anchor_mask,
                "local_weights": {key: values["weights"].detach() for key, values in local.items()},
                "radar_beta": beta.detach(),
                "support": {
                    **{key: values["support"].detach() for key, values in local.items()},
                    "sar": radar_support.detach(),
                },
                "alpha": {
                    "bottleneck": self.anchor_fusion.alpha.detach(),
                    **{f"skip_{i}": fusion.alpha.detach() for i, fusion in enumerate(self.skip_fusions)},
                },
                "gate_mean": gate_means,
            }
        return result


def build_model(config):
    return OATFNetV21(config["model"], dice_weight=config["loss"]["dice_weight"])
