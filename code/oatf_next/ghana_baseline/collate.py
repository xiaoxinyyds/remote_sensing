"""按 batch 最大时相数动态 padding，生成显式有效观测 mask。

遵循 protocol_v1_1：有效性只来自真实观测数量，不通过全零像素推断。
padding 帧的图像为 0、日期为 0（L-TAE 内部对 mask=False 的时相
做 -inf 屏蔽，不参与注意力与归一化统计）。
"""

from __future__ import annotations

import torch


def _pad_series(samples, key, date_key):
    lengths = [s[key].shape[0] for s in samples]
    t_max = max(lengths)
    batch = len(samples)
    channels, height, width = samples[0][key].shape[1:]
    images = samples[0][key].new_zeros(batch, t_max, channels, height, width)
    dates = torch.zeros(batch, t_max, dtype=torch.int64)
    valid = torch.zeros(batch, t_max, dtype=torch.bool)
    for i, s in enumerate(samples):
        t = lengths[i]
        images[i, :t] = s[key]
        dates[i, :t] = s[date_key]
        valid[i, :t] = True
    return images, dates, valid


def africa_collate(samples: list) -> dict:
    s1, dates_s1, mask_s1 = _pad_series(samples, "s1", "dates_s1")
    s2, dates_s2, mask_s2 = _pad_series(samples, "s2", "dates_s2")
    return {
        "id": [s["id"] for s in samples],
        "s1": s1, "dates_s1": dates_s1, "mask_s1": mask_s1,
        "s2": s2, "dates_s2": dates_s2, "mask_s2": mask_s2,
        "label": torch.stack([s["label"] for s in samples]),
        "raw_label": torch.stack([s["raw_label"] for s in samples]),
        "modality_present": torch.stack([mask_s1.any(1), mask_s2.any(1)], dim=1),
    }
