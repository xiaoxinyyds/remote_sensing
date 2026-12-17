# PASTIS-R、Ghana 与 SICKLE 遥感时序语义分割

本仓库用 Sentinel-2 光学和 Sentinel-1 雷达时序观测做农作物语义分割。PASTIS-R 汇总五折测试混淆矩阵，Ghana 使用官方测试集，SICKLE 报告公开验证集上水稻这一类的 IoU。各列指标均为百分数，只在相同评估口径内比较。

[下载完整实验对照表](results/oatf_next/comparison.xlsx) · [逐项报告和选模轮次](results/oatf_next/) · [训练与数据准备](code/oatf_next/) · [完整性检查](tools/verify_results.py)

| 方法 | PASTIS-R 测试 mIoU | Ghana 测试 mIoU | SICKLE 验证水稻 IoU |
| --- | ---: | ---: | ---: |
| Late Fusion | | 43.91 | |
| AnySat Base | | 39.26 | 69.21 |
| MAESTRO | 58.55 | 14.26 | 49.19 |
| UTAE-SegMask | 63.84 | 31.66 | 63.57 |
| RSFF | 61.75† | **46.74** | **83.25** |
| OATF-Net V2.1 | **66.34** | 42.15 | 74.00 |

截至 2026 年 12 月 17 日，计划内 16 组已有 14 组项目实测和 1 组文献引用。[PASTIS-R AnySat Base](code/oatf_next/PASTIS_ANY_SAT.md) 待完成五折。Late Fusion 在这张表中仅作为 Ghana 基线。† 标记 [He 等（2026）表 2](https://doi.org/10.1080/15481603.2026.2739002) 的论文值，采用 64 × 64 裁剪，单独列作参考。其余对比方法使用本项目的输入和训练配置。

## 数据与评估

- **PASTIS-R**　[OATF-Net V2.1](results/formal_fivefold/oatf_v21/) 在 2,433 个测试图块上的合并 mIoU 为 **66.34%**，OA 为 **84.20%**，macro-F1 为 **78.35%**。同一正常观测协议下，[OATF-Net V2、UTAE-SegMask 和 MAESTRO](results/formal_fivefold/oatf_v2/) 的合并 mIoU 分别为 64.76%、63.84% 和 58.55%。
- **Ghana**　[四作物基线](code/ghana_baseline/)使用固定划分，训练、验证、测试分别为 2,260、298、323 个图块。[S1 + S2 后期融合](results/ghana_baseline/)在 59,256 个有效测试像素上取得 **43.91% mIoU**、**65.91% OA** 和 **59.59% macro-F1**。[下载评估包](https://github.com/xiaoxinyyds/remote_sensing/releases/tag/ghana-baseline-2026-12-14)

- **SICKLE**　五种方法使用同一固定划分，训练 1,937 个图块，验证 227 个图块。公开数据缺少独立测试标签，验证集同时用于选模和报告，按 9,860 个有效像素合并计算水稻 IoU。

[分数与逐折报告](results/README.md) · [环境安装](environment/README.md) · [复现步骤](docs/REPRODUCE.md)

## 实验目录

| 实验 | 内容与评估范围 | 训练代码 |
| --- | --- | --- |
| B0 | U-TAE 仅光学基线，五折。另有早期开发与上游预训练检查记录 | [B0](code/b0_utae_s2/) |
| B1 | 光学与双轨雷达的后期融合，五折 | [B1](code/b1_late_fusion/) |
| B2 / Stage 3（M1） | 跨注意力融合基线及连续时间对齐模块，分别完成五折 | [B2 / M1](code/b2_m1/) |
| Stage 1 | 随机删帧、连续光学缺测与传感器遮蔽清单 | [缺测生成器](code/stage1_missing_observation/) |
| 早期 M2 / M3 | 普通分配对照和共享雷达对照，各完成原方案第 1 折 | [早期 M2 / M3](code/m2_m3_legacy/) |
| Stage 4 / M2 | 固定划分上比较缺测训练、门控、缺口统计与蒸馏，共 8 项 | [单划分训练](code/m2_m3_pilot/) |
| Stage 5 / M3 | 同一划分上的 7 种输入组合、轨道标识与类别原型约束，共 9 项 | [单划分训练](code/m2_m3_pilot/) |
| OATF-Net V2 | V2、MAESTRO 与 UTAE-SegMask 各完成五折，共 15 份测试报告 | [V2 训练与复现](code/oatf_v2/) · [正式结果](results/formal_fivefold/oatf_v2/) |
| OATF-Net V2.1 | 24 锚点时间聚合、光学引导的雷达残差和多尺度融合，正常观测五折 | [V2.1 训练与复现](code/oatf_v2/project_v21/) · [队列与监控](code/oatf_v2/ops/v21/) · [正式结果](results/formal_fivefold/oatf_v21/) |
| Ghana 基线 | S1 + S2 后期融合和 S2 单模态对照配置，含早停、断点续训与可选备份 | [训练与复现](code/ghana_baseline/) · [测试结果](results/ghana_baseline/) |
| Ghana 与 SICKLE | 五种方法各 1 个种子，共 10 次完整训练 | [源码版本](code/oatf_next/SOURCES.md) · [指标 CSV](results/oatf_next/metrics.csv) |
| PASTIS-R 扩展 | AnySat Base 的轮内续训、分折与汇总，以及可选的 RSFF 复现 | [启动步骤](code/oatf_next/PASTIS_ANY_SAT.md) · [模型配置](code/oatf_next/pastis/) |

## 核查顺序

1. 从[结果索引](results/README.md)进入各实验。B1、B2 和 M1 的五折测试结果可在统一口径下比较。B0 使用上游评估脚本，保留其历史采样和标签口径。早期 M2 / M3 使用第 1 折训练、验证、测试协议。Stage 4 / 5 使用组 1、2、3、5 共 1,951 个样本训练，组 4 共 482 个样本验证。
2. 按实验选择数据。[Ghana 数据说明](code/ghana_baseline/#数据和评估)列出目录结构与四作物标签规则。PASTIS-R 实验下载官方栅格数据 [PASTIS-R（Zenodo 5735646）](https://zenodo.org/records/5735646)。光学 B0 的上游数据为 [PASTIS（Zenodo 5012942）](https://zenodo.org/records/5012942)。数据目录、标签及论文见 [PASTIS Benchmark](https://github.com/VSainteuf/pastis-benchmark)。
3. 早期实验和 V2.1 的权重与训练历史可从对应 Release 下载。V2 三种方法的归档提供逐轮摘要、配置与权重指纹。每个 ZIP 自带成员清单，Release 中另有整包 SHA-256。 [V2.1 五折归档](https://github.com/xiaoxinyyds/remote_sensing/releases/tag/oatf-v2.1-results-2026-12-07) · [早期实验归档](https://github.com/xiaoxinyyds/remote_sensing/releases/tag/results-2026-11-25)

在仓库根目录运行以下命令，使用 Python 标准库核对三套数据的混淆矩阵与报告指标。脚本还会检查各折的测试图块、选模轮次、权重指纹记录与汇总数值。无需下载数据或权重。

```bash
python tools/verify_results.py
```

## 阅读 Stage 4 / 5

[下载 Stage 4 / Stage 5 完整结果工作簿](results/fixed_holdout/stage4-stage5-results.xlsx)。

- Stage 4 的选模分数是正常、连续缺 30 天和连续缺 60 天三种验证 mIoU 的平均。普通门控本次综合分最高（67.42%）。使用同一教师蒸馏时，显式缺口统计比严格对照的综合分高 0.34 个百分点，缺 60 天时高 0.13 个百分点。
- Stage 5 用正常输入的验证 mIoU 选模。光学加双轨的基线得分最高（67.62%）。轨道标识与类别原型约束在不同遮蔽情景下有不同表现，具体差值见结果索引。
- 同一模型在验证时遮掉一路输入，衡量的是该模型应对输入缺失的能力。单独以一种输入从头训练所得的分数衡量该输入本身能达到的表现。
- 17 项均为同一固定划分、各跑一次。小幅差异仍需跨划分或重复种子确认。

## 上游出处

U-TAE 源自 [Sainte Fare Garnot 与 Landrieu 的 ICCV 2021 工作](https://openaccess.thecvf.com/content/ICCV2021/html/Garnot_Panoptic_Segmentation_of_Satellite_Image_Time_Series_With_Convolutional_Temporal_ICCV_2021_paper.html)，实现与许可见 [VSainteuf/utae-paps](https://github.com/VSainteuf/utae-paps)。各子项目保留其第三方许可。结果中的预测示例使用 PASTIS-R 验证或测试样本，数据出处为 [Zenodo 5735646](https://doi.org/10.5281/zenodo.5735646)。
