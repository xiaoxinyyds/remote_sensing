# PASTIS-R 与 Ghana 遥感时序语义分割

本仓库用 Sentinel-2 光学和 Sentinel-1 雷达时序观测做农作物语义分割。PASTIS-R 以五折测试和固定划分实验为主，Ghana 使用官方训练、验证、测试划分。两套数据的类别与评估协议不同，分数分开报告。

- **PASTIS-R**　[OATF-Net V2.1](results/formal_fivefold/oatf_v21/) 在 2,433 个测试图块上的合并 mIoU 为 **66.34%**，OA 为 **84.20%**，macro-F1 为 **78.35%**。同一正常观测协议下，[OATF-Net V2、UTAE-SegMask 和 MAESTRO](results/formal_fivefold/oatf_v2/) 的合并 mIoU 分别为 64.76%、63.84% 和 58.55%。
- **Ghana**　[四作物基线](code/ghana_baseline/)使用固定划分，训练、验证、测试分别为 2,260、298、323 个图块。[S1 + S2 后期融合](results/ghana_baseline/)在 59,256 个有效测试像素上取得 **43.91% mIoU**、**65.91% OA** 和 **59.59% macro-F1**。[下载评估包](https://github.com/xiaoxinyyds/remote_sensing/releases/tag/ghana-baseline-2026-12-14)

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

## 核查顺序

1. 从[结果索引](results/README.md)进入各实验。B1、B2 和 M1 的五折测试结果可在统一口径下比较。B0 使用上游评估脚本，保留其历史采样和标签口径。早期 M2 / M3 使用第 1 折训练、验证、测试协议。Stage 4 / 5 使用组 1、2、3、5 共 1,951 个样本训练，组 4 共 482 个样本验证。
2. 按实验选择数据。[Ghana 数据说明](code/ghana_baseline/#数据和评估)列出目录结构与四作物标签规则。PASTIS-R 实验下载官方栅格数据 [PASTIS-R（Zenodo 5735646）](https://zenodo.org/records/5735646)。光学 B0 的上游数据为 [PASTIS（Zenodo 5012942）](https://zenodo.org/records/5012942)。数据目录、标签及论文见 [PASTIS Benchmark](https://github.com/VSainteuf/pastis-benchmark)。
3. 早期实验和 V2.1 的权重与训练历史可从对应 Release 下载。V2 三种方法的归档提供逐轮摘要、配置与权重指纹。每个 ZIP 自带成员清单，Release 中另有整包 SHA-256。 [V2.1 五折归档](https://github.com/xiaoxinyyds/remote_sensing/releases/tag/oatf-v2.1-results-2026-12-07) · [早期实验归档](https://github.com/xiaoxinyyds/remote_sensing/releases/tag/results-2026-11-25)

在仓库根目录运行以下命令，即可用 Python 标准库核对 PASTIS-R 和 Ghana 的混淆矩阵与报告指标。脚本还会检查 V2、UTAE-SegMask、MAESTRO 和 V2.1 各折的测试图块、最佳权重指纹与合并矩阵。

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
