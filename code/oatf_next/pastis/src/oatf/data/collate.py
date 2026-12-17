"""Batch variable-length series with explicit length-derived padding masks."""

from __future__ import annotations

from typing import Sequence

import torch

from .metadata import MODALITIES


def pastis_collate(samples: Sequence[dict]) -> dict:
    """Pad each modality's time dimension independently.

    ``mask_s2=True`` means a real observation; its inverse
    ``key_padding_mask_s2=True`` means Attention must ignore that position.
    Padding date zero is only a placeholder: a REAL observation on the
    reference date also has date zero. Never infer validity from image values.
    Entirely missing modalities receive one masked zero slot if needed for
    batching. A model must use modality_present to route those rows through
    its missing-token/fallback branch before any all-masked Attention call.
    """
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    keys = tuple(m.lower() for m in MODALITIES if m.lower() in samples[0])
    if not keys:
        raise ValueError("Batch contains no image modalities")
    reference_shape = samples[0]["label"].shape
    for sample in samples:
        if tuple(m.lower() for m in MODALITIES if m.lower() in sample) != keys:
            raise ValueError("All samples must expose the same modality keys")
        if sample["label"].dtype != torch.int64 or sample["label"].shape != reference_shape or len(reference_shape) != 2:
            raise ValueError("Labels must be equal-size int64 [H,W] tensors")
        expected_present = torch.tensor(
            [m.lower() in keys and sample[m.lower()].shape[0] > 0 for m in MODALITIES], dtype=torch.bool
        )
        if sample["modality_present"].dtype != torch.bool or not torch.equal(sample["modality_present"], expected_present):
            raise ValueError("modality_present must match the exposed non-empty modality keys")
    batch = {
        "label": torch.stack([s["label"] for s in samples]),
        "patch_id": torch.tensor([s["patch_id"] for s in samples], dtype=torch.int64),
        "fold": torch.tensor([s["fold"] for s in samples], dtype=torch.int64),
        "modality_present": torch.stack([s["modality_present"] for s in samples]),
    }
    for key in keys:
        shape = samples[0][key].shape[1:]
        lengths = []
        for sample in samples:
            image = sample[key]
            dates = sample[f"dates_{key}"]
            mask = sample[f"mask_{key}"]
            if image.ndim != 4 or image.dtype != torch.float32 or image.device.type != "cpu":
                raise ValueError(f"{key}: expected CPU float32 [T,C,H,W]")
            if image.shape[1:] != shape or tuple(image.shape[2:]) != tuple(reference_shape):
                raise ValueError(f"{key}: inconsistent channel/spatial dimensions")
            length = image.shape[0]
            if dates.shape != (length,) or dates.dtype != torch.int64:
                raise ValueError(f"{key}: dates must be int64 [T] paired with image frames")
            if mask.shape != (length,) or mask.dtype != torch.bool or not bool(mask.all()):
                raise ValueError(f"{key}: samples must contain only real frames; collate creates padding")
            if length > 1 and bool((dates[1:] < dates[:-1]).any()):
                raise ValueError(f"{key}: dates must be non-decreasing")
            lengths.append(length)
        maximum = max(1, max(lengths))
        images = samples[0][key].new_zeros((len(samples), maximum, *shape))
        dates = torch.zeros((len(samples), maximum), dtype=torch.int64)
        valid = torch.zeros((len(samples), maximum), dtype=torch.bool)
        for i, (sample, length) in enumerate(zip(samples, lengths)):
            images[i, :length] = sample[key]
            dates[i, :length] = sample[f"dates_{key}"]
            valid[i, :length] = True
        batch[key] = images
        batch[f"dates_{key}"] = dates
        batch[f"mask_{key}"] = valid
        batch[f"key_padding_mask_{key}"] = ~valid
        batch[f"lengths_{key}"] = torch.tensor(lengths, dtype=torch.int64)
    extra_fields = ("observation_stats", "missing_scenario", "missing_plan_id")
    for field in extra_fields:
        present = [field in sample for sample in samples]
        if any(present) and not all(present):
            raise ValueError(f"Every sample must consistently expose {field}")
    if "observation_stats" in samples[0]:
        # Whitelist input-visible features: never forward manifest audit fields
        # such as original counts, deleted dates, or retained/original ratios.
        schema = {
            "count": torch.int64,
            "density_per_30_days": torch.float32,
            "max_gap_days": torch.int64,
            "max_internal_gap_days": torch.int64,
            "nearest_anchor_days": torch.int64,
            "modality_present": torch.bool,
        }
        stats_batch = {}
        for sample in samples:
            if set(sample["observation_stats"]) != set(keys):
                raise ValueError("Observation statistics must match the selected modality keys")
        for key in keys:
            stats_batch[key] = {}
            for sample in samples:
                if set(sample["observation_stats"][key]) != set(schema):
                    raise ValueError("Only current-input observation statistics may enter a model batch")
            for field, dtype in schema.items():
                values = [torch.as_tensor(sample["observation_stats"][key][field], dtype=dtype) for sample in samples]
                if len({tuple(value.shape) for value in values}) != 1:
                    raise ValueError(f"Inconsistent observation statistic shapes: {key}/{field}")
                value = torch.stack(values)
                if not bool(torch.isfinite(value).all()):
                    raise ValueError(f"Nonfinite observation statistic: {key}/{field}")
                stats_batch[key][field] = value
        batch["observation_stats"] = stats_batch
    for field in ("missing_scenario", "missing_plan_id"):
        if field in samples[0]:
            if not all(isinstance(sample[field], str) for sample in samples):
                raise ValueError(f"{field} must contain strings")
            batch[field] = [sample[field] for sample in samples]
    return batch
