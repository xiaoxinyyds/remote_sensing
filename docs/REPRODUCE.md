# 复现步骤

先用[环境说明](../environment/README.md)选择对应实验环境。

## Ghana 四作物基线

参照 [Ghana 运行步骤](../code/ghana_baseline/README.md)准备数据，先执行 CUDA 冒烟测试。使用 A10 正式配置时，验证 mIoU 决定最佳权重和早停，训练结束后自动测试。需要缓存加速和断点恢复时，可按同页的 Linux 部署步骤执行。[正式报告](../results/ghana_baseline/)列出逐类测试分数、数据规模和吞吐量。

## Ghana 与 SICKLE 五种方法

在仓库根目录运行 `python tools/verify_results.py` 可离线复算已发布报告。训练前按[版本说明](../code/oatf_next/SOURCES.md)还原与报告一致的源文件，再按[数据准备与运行示例](../code/oatf_next/README.md)生成缓存、短测和训练。[逐项报告](../results/oatf_next/)列出每组的训练轮次和最佳模型。PASTIS-R AnySat Base 的五折训练另见[分折与恢复](../code/oatf_next/PASTIS_ANY_SAT.md)。

## PASTIS-R 数据

下载 [PASTIS-R](https://zenodo.org/records/5735646) 用于 B1、B2、M1、M2 / M3、V2 及 V2.1。光学 B0 的上游复现数据入口见 [PASTIS](https://zenodo.org/records/5012942) 和 [B0 说明](../code/b0_utae_s2/README.md)。

设 `DATA` 为解压后的栅格数据根。PASTIS-R 根目录包含 `metadata.geojson`、`DATA_S2/`、`DATA_S1A/`、`DATA_S1D/` 和 `ANNOTATIONS/`。保留数据集提供的归一化及元数据文件。以下 Bash 命令中的 `OUT` 指仓库外可写目录，`FOLD` 从 1 至 5 按实验范围选择。先进入对应代码快照，然后运行命令。

## 五折实验

[OATF-Net V2、UTAE-SegMask 与 MAESTRO](../code/oatf_v2/README.md)使用相同的五折划分。复现 UTAE-SegMask 前先按说明获取固定版本的第三方源码。逐折训练参数、测试图块和合并结果见[三种方法的报告](../results/formal_fivefold/oatf_v2/)。


OATF-Net V2.1 使用独立的 `configs/ours_v21.json`。源码说明包含真实原图短测、五折训练、最佳权重测试和结果汇总命令。 [V2.1 复现步骤](../code/oatf_v2/project_v21/README.md) · [分机运行与监控](../code/oatf_v2/ops/v21/) · [正式五折结果](../results/formal_fivefold/oatf_v21/)

在 `code/b0_utae_s2` 中运行上游语义分割入口：

```bash
python train_semantic.py --dataset_folder "$DATA" --res_dir "$OUT" \
  --fold "$FOLD" --batch_size 4 --epochs 100 --device cuda
```

在 `code/b1_late_fusion` 中运行：

```bash
python -B train_b1.py --config configs/b1_late_fusion.json \
  --data-root "$DATA" --run-dir "$OUT/fold_$FOLD" --fold "$FOLD" \
  --device cuda --test-after-training
```

在 `code/b2_m1` 中运行。`CONFIG` 选 `configs/b2_full_candidate.json` 或 `configs/m1_full_candidate.json`，每个变体使用不同的 `OUT`：

```bash
python -B train_experiment.py --config "$CONFIG" \
  --data-root "$DATA" --run-dir "$OUT/fold_$FOLD" --fold "$FOLD" \
  --device cuda --test-after-training
```

只验现有 B1/B2/M1 最佳权重时，将 Release 对应折的 `best.pt` 解压到运行目录，保留该折 `run_config.json`，然后用同一入口将 `--test-after-training` 换成 `--evaluate-only --checkpoint best`。协议、归一化和样本划分在各源码快照和结果目录中可查。

## 缺测生成与早期 M2 / M3

在 `code/stage1_missing_observation` 中可运行缺测生成器。它读取数据集元数据：

```bash
python tools/build_missing_manifests.py --root "$DATA" --output "$OUT"
```

在 `code/m2_m3_legacy` 中，早期 M2 的 `CONFIG` 是 `configs/m2_features.json`，早期 M3 的 `CONFIG` 是 `configs/m3_shared.json`。本仓库对应两组均保留第 1 折。

```bash
python train.py --config "$CONFIG" --data-root "$DATA" --run-dir "$OUT/fold_1" \
  --fold 1 --device cuda --test-after-training
```

## Stage 4 / 5 固定划分

在 `code/m2_m3_pilot` 中，先核对或准备固定划分及缺测清单，再按原实验计划顺序执行。`SUITE` 为 `m2` 或 `m3`：

```bash
python tools/prepare_pilot.py --data-root "$DATA"
python server/pilot_queue.py --suite "$SUITE" --plan configs/pilot_plan.json \
  --data-root "$DATA" --result-root "$OUT" --device cuda --preflight-each
```

单项训练可调用 `python train_pilot.py --config configs/pilot/<实验名>.json --data-root "$DATA" --run-dir "$OUT/<实验名>/fold_1" --device cuda`。`fold_1` 是固定单划分的保存目录名。配置统一采用 batch 4、seed 1、最多 100 轮、至少 40 轮后连续 15 轮无提升则早停。Stage 4 的三情景综合分及 Stage 5 的正常验证 mIoU 分别用于选取最佳权重。

M2-06 与 M2-07 的原配置记录了训练机上教师权重的绝对路径。复现时可另存学生配置副本，将 `distillation.teacher_checkpoint` 改为本地 `m2_00_teacher_clean/fold_1/best.pt` 的绝对路径。`validation_results.json` 必须与教师的 `best.pt` 放在同一目录，教师 SHA-256 与训练身份也会核对。路径修改会改变配置指纹，适用于创建新运行目录。M2-06 与 M2-07 用同一份完成的教师，固定训练划分和清单也相同。

## 核对已保存的分数

从仓库根执行 `python tools/verify_results.py`，用 PASTIS-R 与 Ghana 报告内的混淆矩阵复算 mIoU、OA 和 Macro F1。实验报告标明测试或验证。五折和固定划分报告按各自的选模与评估协议解读。V2.1 权重和历史见 [V2.1 Release](https://github.com/xiaoxinyyds/remote_sensing/releases/tag/oatf-v2.1-results-2026-12-07)。早期实验的训练历史、权重和预测示例见 [Release](https://github.com/xiaoxinyyds/remote_sensing/releases/tag/results-2026-11-25)，ZIP 内的 `archive_manifest.json` 列出回档位置及 SHA-256。
