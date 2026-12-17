# 实验结果

最新对照见[完整工作簿](oatf_next/comparison.xlsx)和[分方法结果页](oatf_next/)。Ghana 与 SICKLE 各新增五项，包含训练历史、样本划分、逐类分数与断点 SHA-256。[机器可读 CSV](oatf_next/metrics.csv) 保存 0 到 1 的原始分数。工作簿另列历史结果及论文引用。

这里保存实验指标、混淆矩阵、训练配置和样本划分。早期实验的模型权重、结构化训练历史和已有预测示例按组放在 [GitHub Releases](https://github.com/xiaoxinyyds/remote_sensing/releases/tag/results-2026-11-25)。

- [Stage 1 数据协议与缺测工具](stage1_data_preparation/README.md)
- [早期 B0 开发结果](development_b0/README.md)
- [M2/M3 旧方案第一折](legacy_first_fold/README.md)

## Ghana 四作物基线

[S1 + S2 后期融合](ghana_baseline/)在第 25 轮早停，测试使用第 12 轮权重。官方测试集共 323 个图块、59,256 个有效像素，mIoU 为 **43.91%**，OA 为 **65.91%**，macro-F1 为 **59.59%**。这是一组固定划分、单种子的结果。

[混淆矩阵与逐类分数](ghana_baseline/test_results.json) · [训练历史](ghana_baseline/history.json) · [训练配置和运行方式](../code/ghana_baseline/)

## PASTIS-R 五折实验

| 实验 | 测试 mIoU | OA | macro-F1 | 测试块覆盖 |
|---|---:|---:|---:|---:|
| [B0 仅光学 U-TAE](formal_fivefold/b0/overall_results.json) | 62.62% | 83.37% | 75.26% | 2,424 / 2,433 |
| [B1 三模态 Late Fusion](formal_fivefold/b1/overall_results.json) | 64.56% | 83.77% | 76.92% | 2,433 / 2,433 |
| [B2 Cross-Attention](formal_fivefold/b2/overall_results.json) | 65.36% | 83.86% | 77.52% | 2,433 / 2,433 |
| [M1 CT-Align](formal_fivefold/m1/overall_results.json) | 65.16% | 83.67% | 77.39% | 2,433 / 2,433 |
| [OATF-Net V2](formal_fivefold/oatf_v2/ours/overall_results.json) | 64.76% | 83.90% | 77.07% | 2,433 / 2,433 |
| [UTAE-SegMask](formal_fivefold/oatf_v2/utae_segmask/overall_results.json) | 63.84% | 83.22% | 76.33% | 2,433 / 2,433 |
| [MAESTRO，学习率 0.0001](formal_fivefold/oatf_v2/maestro_lr1e4/overall_results.json) | 58.55% | 81.47% | 71.76% | 2,433 / 2,433 |
| [OATF-Net V2.1](formal_fivefold/oatf_v21/overall_results.json) | 66.34% | 84.20% | 78.35% | 2,433 / 2,433 |

分数由五折测试混淆矩阵相加后计算。B0 来自原版 U-TAE 复现，原版测试加载器因批次截尾少评价 9 个图块。B1、B2、M1 使用后续统一协议，均覆盖 2,433 个测试图块。

B2 的[分析](formal_fivefold/b2/analysis/analysis_results.json)和[对比图](formal_fivefold/b2/figures/comparison_overview.png)包含类级结果和 B1/B2/M1 的可比差值。

[V2 三种方法的 15 份报告](formal_fivefold/oatf_v2/)按方法列出逐折指标和最佳轮。另提供[截至 V2 的历次实验工作簿](formal_fivefold/oatf_v2/pastis-r-through-v2.xlsx)。V2.1 的分数见上表及[独立报告](formal_fivefold/oatf_v21/)。

V2.1 的模型权重和训练历史见 [OATF-Net V2.1 Release](https://github.com/xiaoxinyyds/remote_sensing/releases/tag/oatf-v2.1-results-2026-12-07)。

## Stage 4 与 Stage 5 固定单划分

[完整工作簿](fixed_holdout/stage4-stage5-results.xlsx)包含 17 项分析、131 个验证情景及各类别误差。

第 1、2、3、5 组共 1,951 个样本用于训练，第 4 组共 482 个样本用于验证。每项完成一次训练，表中指标来自该配置的最佳权重。

### Stage 4 缺测鲁棒融合

| 实验 | 正常 mIoU | 正常 OA | 正常 macro-F1 | 最佳/末轮 |
|---|---:|---:|---:|---:|
| [00 正常输入基座，同时作为KD老师](fixed_holdout/stage4_m2/m2_00_teacher_clean/fold_1/validation_results.json) | 67.62% | 84.88% | 79.42% | 34/49 |
| [01 随机删观测训练：删除数量与连续缺测配对](fixed_holdout/stage4_m2/m2_01_random_training/fold_1/validation_results.json) | 67.06% | 84.54% | 79.00% | 37/52 |
| [02 连续删观测训练：与随机训练保持相同保留数量](fixed_holdout/stage4_m2/m2_02_block_training/fold_1/validation_results.json) | 67.96% | 84.88% | 79.73% | 57/72 |
| [03 随机加连续缺测训练，无新增门控](fixed_holdout/stage4_m2/m2_03_mixed_training/fold_1/validation_results.json) | 67.70% | 84.97% | 79.53% | 49/64 |
| [04 普通门控，不输入缺口统计](fixed_holdout/stage4_m2/m2_04_simple_gate/fold_1/validation_results.json) | 68.04% | 84.80% | 79.78% | 62/77 |
| [05 缺口门控，无KD](fixed_holdout/stage4_m2/m2_05_gap_gate/fold_1/validation_results.json) | 67.88% | 85.08% | 79.65% | 53/68 |
| [06 完整缺口门控加KD](fixed_holdout/stage4_m2/m2_06_gap_gate_kd/fold_1/validation_results.json) | 67.93% | 85.18% | 79.70% | 37/52 |
| [07 同样KD和训练，去掉缺口统计的严格对照](fixed_holdout/stage4_m2/m2_07_simple_gate_kd/fold_1/validation_results.json) | 67.54% | 84.99% | 79.37% | 34/49 |

该阶段的[比较分析](fixed_holdout/stage4_m2/analysis_results.json)包括各缺测情景与对应对照。

### Stage 5 双轨雷达互补

| 实验 | 正常 mIoU | 正常 OA | 正常 macro-F1 | 最佳/末轮 |
|---|---:|---:|---:|---:|
| [01 仅光学](fixed_holdout/stage5_m3/m3_01_s2/fold_1/validation_results.json) | 65.35% | 84.03% | 77.67% | 37/52 |
| [02 仅升轨](fixed_holdout/stage5_m3/m3_02_s1a/fold_1/validation_results.json) | 56.58% | 79.79% | 70.17% | 46/61 |
| [03 仅降轨](fixed_holdout/stage5_m3/m3_03_s1d/fold_1/validation_results.json) | 56.98% | 80.08% | 70.40% | 47/62 |
| [04 双轨雷达](fixed_holdout/stage5_m3/m3_04_s1a_s1d/fold_1/validation_results.json) | 59.77% | 81.31% | 72.61% | 45/60 |
| [05 光学加升轨](fixed_holdout/stage5_m3/m3_05_s2_s1a/fold_1/validation_results.json) | 67.11% | 84.67% | 78.95% | 54/69 |
| [06 光学加降轨](fixed_holdout/stage5_m3/m3_06_s2_s1d/fold_1/validation_results.json) | 66.87% | 84.56% | 78.84% | 37/52 |
| [07 光学加双轨，无新增轨道标识](fixed_holdout/stage5_m3/m3_07_s2_s1a_s1d/fold_1/validation_results.json) | 67.62% | 84.92% | 79.43% | 64/79 |
| [08 三模态加显式轨道标识](fixed_holdout/stage5_m3/m3_08_orbit_embedding/fold_1/validation_results.json) | 66.89% | 84.78% | 78.82% | 34/49 |
| [09 三模态轨道标识加类别代表特征约束](fixed_holdout/stage5_m3/m3_09_prototype/fold_1/validation_results.json) | 67.35% | 84.91% | 79.28% | 34/49 |

该阶段的[比较分析](fixed_holdout/stage5_m3/analysis_results.json)包括各缺测情景与对应对照。

## 文件与来源

每项结果有汇总 JSON 和对应运行配置。最终各情景的混淆矩阵在 `test/` 或 `validation/` 下，也可从汇总 JSON 读取。原始 B0 数值混淆矩阵由 pickle 无损转换为 JSON，标签 19 按原版规则忽略。

仓库中的 JSON 副本去除了本机及服务器绝对路径和机器身份。文件中的 `checkpoint_sha256`、配置与划分指纹指向原训练记录。

可查阅[原始归档校验记录](archive_provenance.json)。数据来源见项目根目录的数据说明。
