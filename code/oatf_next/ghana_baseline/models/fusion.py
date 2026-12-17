"""Baseline 模型组装：S2-only U-TAE 与 S1+S2 Late Fusion。

- s2_only:     单分支 U-TAE + 1x1 分割头（最简基线，沿用原仓库 S2 主线）
- late_fusion: S1/S2 两条独立 U-TAE 分支 -> 拼接 -> 1x1 融合 -> 分割头
               （与 PASTIS-R B1 Late Fusion 同构；本数据集每区域只有
               单一轨道——Ghana 全为 asc，South Sudan 全为 desc，
               因此只有一条 SAR 分支，不虚构 S1A/S1D 双轨）
"""

from __future__ import annotations

import copy

import torch
from torch import nn

from .branches import UTAEBranch

DEFAULT_CONFIG = {
    "model_type": "late_fusion",           # late_fusion | s2_only
    "encoder_widths": [64, 64, 64, 128],
    "decoder_widths": [32, 32, 64, 128],
    "n_head": 16, "d_model": 256, "d_k": 4,
    "num_classes": 4,                      # 四作物任务（原始标签1-4），未知/组合像素已屏蔽
    "s1_channels": 3, "s2_channels": 10,
    "frame_chunk_size": 8,
    "checkpoint_spatial": True,
    "temporal_dropout": 0.2, "attention_dropout": 0.1,
    "padding_mode": "reflect",
}


class GhanaBaseline(nn.Module):
    def __init__(self, config: dict | None = None):
        super().__init__()
        resolved = copy.deepcopy(DEFAULT_CONFIG)
        if config:
            resolved.update(copy.deepcopy(config))
        encoder, decoder = resolved["encoder_widths"], resolved["decoder_widths"]
        if len(encoder) != len(decoder) or encoder[-1] != decoder[-1]:
            raise ValueError("Encoder/decoder widths 深度与瓶颈宽度必须一致")
        if any(c % resolved["n_head"] for c in encoder) or resolved["d_model"] % resolved["n_head"]:
            raise ValueError("encoder 宽度与 d_model 必须被 n_head 整除")
        self.config = resolved
        self.model_type = resolved["model_type"]
        if self.model_type not in ("late_fusion", "s2_only"):
            raise ValueError(f"未知 model_type: {self.model_type}")
        self.s2_branch = UTAEBranch(resolved["s2_channels"], resolved)
        width = decoder[0]
        if self.model_type == "late_fusion":
            self.s1_branch = UTAEBranch(resolved["s1_channels"], resolved)
            self.fusion = nn.Sequential(nn.Conv2d(2 * width, width, 1), nn.ReLU())
        else:
            self.fusion = nn.Identity()
        self.segmentation_head = nn.Conv2d(width, resolved["num_classes"], 1)

    def forward(self, batch: dict) -> dict:
        feat_s2 = self.s2_branch(batch["s2"], batch["dates_s2"], batch["mask_s2"])
        if self.model_type == "late_fusion":
            feat_s1 = self.s1_branch(batch["s1"], batch["dates_s1"], batch["mask_s1"])
            fused = self.fusion(torch.cat([feat_s1, feat_s2], dim=1))
        else:
            fused = self.fusion(feat_s2)
        return {"logits": self.segmentation_head(fused)}


def build_model(config: dict | None = None) -> GhanaBaseline:
    return GhanaBaseline(config)
