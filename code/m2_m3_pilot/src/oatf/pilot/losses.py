"""Training-only prediction distillation and semantic prototype objectives.

Prototypes are batch statistics of common semantic features. They never align
raw SAR intensities and there is no state that validation labels could update.
"""
from __future__ import annotations

import math
from numbers import Real

import torch
from torch.nn import functional as F


def _positive(value, name, *, zero=False):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or (value < 0 if zero else value <= 0)):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}")
    return float(value)


def confidence_masked_kl(student_logits, teacher_logits, labels, *, temperature=2.,
                         min_confidence=.7, ignore_index=-100):
    """FP32 T² KL(teacher || student), confident nonvoid GT pixels only."""
    temperature = _positive(temperature, "temperature")
    if (isinstance(min_confidence, bool) or not isinstance(min_confidence, Real)
            or not math.isfinite(min_confidence) or not 0 <= min_confidence <= 1):
        raise ValueError("min_confidence must be in [0,1]")
    if (student_logits.shape != teacher_logits.shape or student_logits.ndim < 3
            or labels.shape != student_logits.shape[:1] + student_logits.shape[2:]):
        raise ValueError("Teacher/student logits and labels must share [B,C,...] axes")
    if labels.dtype != torch.int64:
        raise ValueError("Labels must be int64")
    if labels.device != student_logits.device or teacher_logits.device != student_logits.device:
        raise ValueError("Logits and labels must share a device")
    if not student_logits.is_floating_point() or not teacher_logits.is_floating_point():
        raise ValueError("Logits must be floating point")
    with torch.autocast(student_logits.device.type, enabled=False):
        student, teacher = student_logits.float(), teacher_logits.detach().float()
        if not bool(torch.isfinite(student).all()) or not bool(torch.isfinite(teacher).all()):
            raise FloatingPointError("Nonfinite logits cannot be distilled")
        selected = (labels != ignore_index) & (teacher.softmax(1).amax(1) >= min_confidence)
        if not bool(selected.any()):
            return student.sum() * 0.
        pixel_kl = F.kl_div(F.log_softmax(student / temperature, 1),
                            F.softmax(teacher / temperature, 1), reduction="none").sum(1)
        return pixel_kl[selected].mean() * temperature**2


def prototype_contrastive_loss(features, labels, *, temperature=.1,
                               max_samples_per_class=64, min_samples_per_class=2,
                               active_modalities=None, feature_valid=None,
                               modality_present=None, num_classes=19,
                               ignore_index=-100, split="train"):
    """Symmetric cross-modal semantic classification against batch prototypes.

    Labels are nearest-resized to each low-resolution semantic map. Each
    modality/class contributes at most ``max_samples_per_class`` uniformly
    sampled valid pixels. Only classes supported in at least two active
    modalities contribute queries. Other supported classes are negatives.
    Gradients flow through both query features and the target prototypes.
    """
    if split != "train":
        raise ValueError("Semantic prototypes are training-only")
    temperature = _positive(temperature, "temperature")
    for name, value in (("min_samples_per_class", min_samples_per_class),
                        ("max_samples_per_class", max_samples_per_class), ("num_classes", num_classes)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if min_samples_per_class > max_samples_per_class:
        raise ValueError("min_samples_per_class cannot exceed max_samples_per_class")
    if not isinstance(features, dict) or not features:
        raise ValueError("A nonempty semantic feature dictionary is required")
    if labels.ndim != 3 or labels.dtype != torch.int64:
        raise ValueError("Labels must be int64 [B,H,W]")
    names = tuple(active_modalities) if active_modalities is not None else tuple(features)
    if not names or len(set(names)) != len(names) or any(name not in features for name in names):
        raise ValueError("Active modalities must uniquely name available semantic features")
    if bool(((labels != ignore_index) & ((labels < 0) | (labels >= num_classes))).any()):
        raise ValueError("Nonvoid labels lie outside num_classes")
    feature_valid, modality_present = feature_valid or {}, modality_present or {}
    channels, samples = None, {}
    with torch.autocast(labels.device.type, enabled=False):
        zero = labels.new_zeros((), dtype=torch.float32)
        for name in names:
            feature = features[name]
            if (feature.ndim != 4 or feature.shape[0] != labels.shape[0]
                    or feature.device != labels.device or not feature.is_floating_point()):
                raise ValueError("Semantic features must be floating [B,C,h,w] on the label device")
            if channels is not None and channels != feature.shape[1]:
                raise ValueError("Cross-modal semantic feature channels must match")
            channels = feature.shape[1]
            if not bool(torch.isfinite(feature).all()):
                raise FloatingPointError("Nonfinite semantic features")
            feature = feature.float()
            zero = zero + feature.sum() * 0.
            target = F.interpolate(labels[:, None].float(), size=feature.shape[-2:],
                                   mode="nearest")[:, 0].long()
            valid = target != ignore_index
            if name in feature_valid:
                mask = feature_valid[name]
                if mask.dtype != torch.bool or mask.shape != valid.shape or mask.device != labels.device:
                    raise ValueError("prototype_valid must be bool [B,h,w] on the label device")
                valid = valid & mask
            if name in modality_present:
                present = modality_present[name]
                if present.dtype != torch.bool or present.shape != (labels.shape[0],) or present.device != labels.device:
                    raise ValueError("prototype_present must be bool [B] on the label device")
                valid = valid & present[:, None, None]
            flattened = feature.permute(0, 2, 3, 1).reshape(-1, channels)
            sampled = {}
            for cls in range(num_classes):
                indices = torch.nonzero((valid & (target == cls)).reshape(-1), as_tuple=False).flatten()
                if indices.numel() < min_samples_per_class:
                    continue
                if indices.numel() > max_samples_per_class:
                    indices = indices[torch.randperm(indices.numel(), device=indices.device)[:max_samples_per_class]]
                sampled[cls] = F.normalize(flattened[indices], dim=1)
            samples[name] = sampled
        eligible = {cls for cls in range(num_classes)
                    if sum(cls in samples[name] for name in names) >= 2}
        losses = []
        for target_name in names:
            classes = sorted(cls for cls in samples[target_name] if cls in eligible)
            if not classes:
                continue
            prototypes = torch.stack([F.normalize(samples[target_name][cls].mean(0), dim=0)
                                      for cls in classes])
            for query_name in names:
                if query_name == target_name:
                    continue
                for position, cls in enumerate(classes):
                    if cls not in samples[query_name]:
                        continue
                    queries = samples[query_name][cls]
                    scores = queries @ prototypes.T / temperature
                    target = torch.full((len(queries),), position, dtype=torch.long, device=labels.device)
                    losses.append(F.cross_entropy(scores, target))
        return torch.stack(losses).mean() + zero if losses else zero
