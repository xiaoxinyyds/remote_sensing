"""Pixel metrics with rows=ground truth, columns=prediction, GT-only ignore."""

from __future__ import annotations

import torch


class ConfusionMatrix:
    def __init__(self, num_classes=19, ignore_index=-100):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    @torch.no_grad()
    def update(self, prediction, target):
        if prediction.ndim == target.ndim + 1:
            prediction = prediction.argmax(dim=1)
        if prediction.shape != target.shape:
            raise ValueError("Prediction and target spatial shapes differ")
        valid = target != self.ignore_index
        gt = target[valid].detach().to("cpu", torch.int64)
        pred = prediction[valid].detach().to("cpu", torch.int64)
        if not len(gt):
            return
        if bool(((gt < 0) | (gt >= self.num_classes)).any()):
            raise ValueError("Nonignored GT class is outside the configured class range")
        if bool(((pred < 0) | (pred >= self.num_classes)).any()):
            raise ValueError("Prediction class is outside the configured class range")
        self.matrix += torch.bincount(gt * self.num_classes + pred, minlength=self.num_classes**2).reshape(self.matrix.shape)

    def compute(self):
        cm = self.matrix.to(torch.float64)
        true_positive = cm.diagonal()
        union = cm.sum(1) + cm.sum(0) - true_positive
        included = union > 0
        iou = true_positive[included] / union[included]
        f1_denominator = cm.sum(1) + cm.sum(0)
        f1 = 2 * true_positive[included] / f1_denominator[included]
        total = int(self.matrix.sum())
        return {
            "mIoU": float(iou.mean() * 100) if bool(included.any()) else None,
            "OA": float(true_positive.sum() / total * 100) if total else None,
            "macro_F1": float(f1.mean() * 100) if bool(included.any()) else None,
            "per_class_IoU": [float(true_positive[i] / union[i] * 100) if union[i] > 0 else None for i in range(self.num_classes)],
            "included_classes": int(included.sum()),
            "valid_pixels": total,
            "units": "percent_0_to_100",
            "matrix_convention": "rows_ground_truth_columns_prediction",
        }
