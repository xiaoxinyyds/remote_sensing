"""Africa Crop Type Mapping (Ghana / South Sudan) 数据集常量。

数据来源: Rustowicz et al., CVPR Workshops 2019
  "Semantic Segmentation of Crop Type in Africa: A Novel Dataset and
   Analysis of Deep Learning Methods"
  https://github.com/roserustowicz/crop-type-mapping
SustainBench 再发布版: africa_crop_type_mapping_v1.0
  https://sustainlab-group.github.io/sustainbench/docs/datasets/sdg2/crop_type_mapping_ghana-ss.html

标签口径（与原论文四作物任务对齐）
------------------------------------
数据发布方把原始标签 0 定义为“未知 / 未标注”，其余值为作物或多作物
组合编码。原论文（Rustowicz et al. 2019）的 Ghana 任务是**四作物语义分割**：
  1 = groundnut, 2 = maize, 3 = rice, 4 = soya_bean
本工程据此：
- 只保留原始标签 1–4 作为模型类别（映射为 0–3）；
- 其余全部像素（0 未知 + 大于 4 的非目标标签）在**训练损失、验证选模、
  测试混淆矩阵**中统一以 IGNORE_INDEX 屏蔽，不计入任何指标。
这样可避免“全部预测未知即可拿到 92% OA”的虚高，且未知位置上的作物
预测不会被误计为误报。

官方划分为 list_eval_partition.csv 中的 partition 列:
0 = train, 1 = val, 2 = test（与 SustainBench DEFAULT_SPLITS 一致）。
"""

from __future__ import annotations

REGIONS = ("ghana", "southsudan")

# 官方划分: partition 列整数值 -> 划分名
SPLIT_IDS = {"train": 0, "val": 1, "test": 2}

# 各区域文件前缀
PREFIX = {"ghana": "ghana_", "southsudan": "southsudan_"}

# 被屏蔽像素在映射后标签中的取值（CrossEntropyLoss(ignore_index=...) 与
# 混淆矩阵统一使用该值跳过）。
IGNORE_INDEX = 255

# 原论文四作物任务：保留的原始标签值（升序），索引即模型类别 0..3。
# Ghana:       1=groundnut, 2=maize, 3=rice, 4=soya_bean
# South Sudan: 1=sorghum,   2=maize, 3=rice, 4=groundnut
CROP_LABELS = {
    "ghana": [1, 2, 3, 4],
    "southsudan": [1, 2, 3, 4],
}

# 模型类别数（四作物，不含背景/未知——未知像素已被屏蔽）。
NUM_CLASSES = {r: len(v) for r, v in CROP_LABELS.items()}

# 模态通道数（本 baseline 只使用 S1 + S2；PlanetScope 不进入主表，见
# documents/OATF_Net_V2_SOTA_Comparison_2024_2026.md 第 4 节注释）
S1_BANDS = ["VV", "VH", "RATIO"]                      # 3 通道, dB
S2_BANDS = ["BLUE", "GREEN", "RED", "RDED1", "RDED2", "RDED3",
            "NIR", "RDED4", "SWIR1", "SWIR2"]         # 10 通道, 反射率 x1e4
CHANNELS = {"s1": len(S1_BANDS), "s2": len(S2_BANDS)}

# 类别权重所用的训练集像素直方图（2026-12-10 由全量 truth 重新统计，
# 仅训练划分，含全部原始标签值）。四作物权重只取其中 1–4 的频数。
TRAIN_LABEL_HIST = {
    "ghana": {0: 8491064, 1: 76787, 2: 254040, 3: 74721, 4: 53804,
              5: 17400, 6: 263544, 7: 4164, 8: 2417, 9: 2734, 10: 5362,
              11: 468, 12: 2453, 13: 103, 14: 163, 15: 647, 16: 43,
              17: 102, 19: 1041, 20: 123, 23: 93, 24: 5687},
    "southsudan": {0: 2202240, 1: 45488, 2: 5699, 3: 4617, 4: 4002,
                   5: 1821, 7: 182, 10: 60, 13: 60, 14: 1684, 15: 2308,
                   16: 277, 17: 28, 18: 718},
}

# 原论文（Rustowicz et al. 2019）四作物名，键为模型类别索引 0..3。
CROP_NAMES = {
    "ghana": {0: "groundnut", 1: "maize", 2: "rice", 3: "soya_bean"},
    "southsudan": {0: "sorghum", 1: "maize", 2: "rice", 3: "groundnut"},
}

GRID_H = GRID_W = 64
