"""Confidence-filtered teacher supervision, restricted to valid training pixels."""

from __future__ import annotations

import math
from numbers import Real

import torch
from torch.nn import functional as F


def confidence_masked_kl(student_logits, teacher_logits, labels, temperature=2.0, min_confidence=0.7):
    """Mean T² KL(teacher || student) over valid, confident pixels.

    Confidence is evaluated at T=1, independently of the distillation
    temperature. Teacher tensors are detached even when the caller forgot
    `no_grad`. No accepted pixels produces a differentiable exact zero.
    """
    if isinstance(temperature, bool) or not isinstance(temperature, Real) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if isinstance(min_confidence, bool) or not isinstance(min_confidence, Real) or not math.isfinite(min_confidence) or not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be in [0,1]")
    if student_logits.shape != teacher_logits.shape or student_logits.ndim != labels.ndim + 1:
        raise ValueError("Teacher and student logits must have the same [B,C,...] shape")
    if labels.shape != student_logits.shape[:1] + student_logits.shape[2:]:
        raise ValueError("Labels must match logit batch and spatial axes")
    if student_logits.device != teacher_logits.device or labels.device != student_logits.device:
        raise ValueError("Teacher, student and labels must share a device")
    if not student_logits.dtype.is_floating_point or not teacher_logits.dtype.is_floating_point:
        raise ValueError("Logits must be floating point")
    if labels.dtype != torch.int64:
        raise ValueError("Labels must be int64")
    with torch.autocast(device_type=student_logits.device.type, enabled=False):
        student = student_logits.float()
        teacher = teacher_logits.detach().float()
        if not bool(torch.isfinite(student).all()) or not bool(torch.isfinite(teacher).all()):
            raise FloatingPointError("Nonfinite logits cannot be distilled")
        valid = labels != -100
        confidence = teacher.softmax(dim=1).amax(dim=1)
        selected = valid & (confidence >= float(min_confidence))
        if not bool(selected.any()):
            return student.sum() * 0.0
        temperature = float(temperature)
        teacher_prob = F.softmax(teacher / temperature, dim=1)
        per_pixel = F.kl_div(F.log_softmax(student / temperature, dim=1), teacher_prob,
                            reduction="none").sum(dim=1) * temperature**2
        return per_pixel[selected].mean()
