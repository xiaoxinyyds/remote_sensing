"""像素级评价指标：混淆矩阵 -> OA / macro-F1 / mIoU（四作物口径）。

与原论文（Rustowicz et al. 2019）Ghana 四作物任务对齐：
- 只统计原始标签 1–4 的像素（映射为类别 0..3）；
- 未知/未标注像素（原始 0）与多作物组合编码像素在读取阶段已被映射为
  IGNORE_INDEX，本模块在累积混淆矩阵时将其跳过——既不计入 OA 分母，
  也不会把未知位置上的作物预测误计为误报。

OA / macro-F1 / mIoU 均在四作物上计算，背景不再参与（无背景类）。
注意：SustainBench 官方 eval 只提供 OA 与 macro-F1，mIoU 为本工程追加
的辅助指标；三者都由累积混淆矩阵计算，等价于对全部有效像素展平后
一次性计算（逐样本平均不是本口径）。
"""

from __future__ import annotations

import numpy as np

from .constants import IGNORE_INDEX


def confusion_update(cm: np.ndarray, labels: np.ndarray, preds: np.ndarray,
                     ignore_index: int = IGNORE_INDEX) -> np.ndarray:
    """labels/preds 为任意形状 int 数组，原地累加。

    仅统计 labels != ignore_index 的有效像素；labels 值域 [0, K)，
    preds 值域 [0, K)（模型 argmax 输出，天然落在类别空间内）。
    """
    k = cm.shape[0]
    flat_labels = labels.reshape(-1)
    flat_preds = preds.reshape(-1)
    valid = flat_labels != ignore_index
    idx = flat_labels[valid] * k + flat_preds[valid]
    cm += np.bincount(idx, minlength=k * k).reshape(k, k)
    return cm


def metrics_from_confusion(cm: np.ndarray) -> dict:
    k = cm.shape[0]
    tp = np.diag(cm).astype(np.float64)
    row = cm.sum(axis=1).astype(np.float64)   # 真实
    col = cm.sum(axis=0).astype(np.float64)   # 预测
    total = row.sum()
    union = row + col - tp

    support = (row + col) > 0                  # y_true ∪ y_pred 出现的类
    sel = np.arange(k)[support]
    iou = np.divide(tp[sel], union[sel], out=np.zeros_like(tp[sel]),
                    where=union[sel] > 0)
    f1 = np.divide(2 * tp[sel], row[sel] + col[sel],
                   out=np.zeros_like(tp[sel]), where=(row[sel] + col[sel]) > 0)

    per_class = {}
    for c in range(k):
        denom = row[c] + col[c] - tp[c]
        per_class[c] = {
            "iou": float(tp[c] / denom) if denom > 0 else None,
            "f1": float(2 * tp[c] / (row[c] + col[c])) if (row[c] + col[c]) > 0 else None,
            "support_true": int(row[c]),
            "support_pred": int(col[c]),
        }
    return {
        "oa": float(tp.sum() / total) if total > 0 else 0.0,
        "macro_f1": float(f1.mean()) if len(f1) else 0.0,
        "miou": float(iou.mean()) if len(iou) else 0.0,
        "classes_averaged": sel.tolist(),
        "valid_pixels": int(total),
        "per_class": per_class,
    }
