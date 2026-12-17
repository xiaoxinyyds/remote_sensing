# PASTIS-R 双轨对比

本目录可独立运行。沿用项目已有的 PASTIS-R 划分、归一化、评估清单和训练器，默认在完整观测场景 `none` 上从头训练。两个模型均为项目适配版，论文结果表请保留此标注。

[AnySat Base 五折训练与恢复](../PASTIS_ANY_SAT.md)使用 `configs/anysat.json`。RSFF 的 `configs/rsff.json` 可另做项目内复现，当前对照表中该项引用论文结果。下文的双模型循环用于自行重跑两种配置。`configs/anysat_tiny.json` 仅作低成本测试，输出目录与 Base 分开。

## 协议与显存

- 2433 个图块，128×128，原始 10/3/3 通道。每次三组训练、一组验证、一组测试，五折轮换后每个图块只进入一次测试集。按各折训练集统计量归一化。`assets/normalization` 将来源路径简化为文件名，保留实际统计量。
- 语义层 0 的 0–18 类含背景，原始 void 19 映射到 -100，交叉熵和混淆矩阵都忽略 void。测试 mIoU 以百分数保存，勿再次乘 100。
- 固定 seed 1，CUDA 混合精度，Adam，学习率 0.001，批量 4，无学习率调度、蒸馏和模拟缺测。最多 100 轮。验证 mIoU 严格提高才刷新最佳权重，平分取较早轮次。从第 40 轮起，若距上一次提高已满 15 轮即早停。只用验证集选模。
- RSFF 的原实现占用显存较高。`v2_models/rsff_memory.py` 在仅含逐样本归一化的空间编码阶段按样本分块并重算激活，逐样本聚合多尺度时序特征。时序编码、批归一化和解码仍使用整批。单元测试以双精度核对原版与改版的输出、梯度和运行状态。不同硬件或混合精度下数值可能有小幅差异。
- 两个模型都需先在目标显卡上短测。启动时按当前空余显存扣除 4 GiB 保留量及 512 MiB 开销，剩余部分作为 PyTorch 分配上限。若超限，先排除其他占用或使用更大显存的显卡。改变分辨率、模型规模或批量须独立标注。不得据 CPU 小样试验推断正式 GPU 吞吐或峰值。

## 检查与短测

在本目录运行，需有 Python、NumPy 和 PyTorch。下面以 Bash 为例，`DATA` 直接指向包含 `metadata.geojson` 和数据子目录的 PASTIS-R 根目录。

```bash
set -e
DATA=/data/PASTIS-R
OUT=/data/results/pastis
python -B test_adapters.py -v
python -B check_data.py --data-root "$DATA" --cpu-smoke
```

`check_data.py` 验证五折元数据、归一化与冻结清单，以及训练、验证、测试之间的互斥和测试集总覆盖。它不逐一读取全部图块。加 `--cpu-smoke` 后，在临时目录用第一折真实样本的中心裁剪、各路前 3 帧、批量 2 跑通两种模型的训练、验证、测试、保存和恢复。RSFF 用 64×64 与 3 槽，AnySat Tiny 用 16×16。临时结果自动清理。AnySat 可选 iRPE 扩展缺失时，原作者模块会给出一条空白警告并使用 PyTorch 路径。

在目标 GPU 分别执行原尺寸短测，使用独立空目录。每种方法试 4 个训练批、2 个验证批、2 个测试批。检查 `progress.json` 的显存峰值、`history.json` 的 `train.optimizer_steps` 是否大于 0 及损失有限性。短测的 `formal_result` 必须为 `false`。

```bash
for METHOD in rsff anysat
do
  python -B -u train_v2.py --config "configs/$METHOD.json" \
    --data-root "$DATA" --fold 1 --run-dir "$OUT/smoke/$METHOD/fold_1" \
    --epochs 1 --max-train-batches 4 --max-val-batches 2 \
    --max-test-batches 2 --test-after-training --device cuda
done
```

## 五折训练与复测

目标 GPU 通过短测后，按方法和折号顺序执行。可用同一命令续训，已完成的训练会跳过并重测最佳权重。不要同时从本脚本和总队列写入同一折。

```bash
for METHOD in rsff anysat
do
  for FOLD in 1 2 3 4 5
  do
    python -B -u train_v2.py --config "configs/$METHOD.json" \
      --data-root "$DATA" --fold "$FOLD" --run-dir "$OUT/$METHOD/fold_$FOLD" \
      --resume auto --test-after-training --device cuda
  done
done
```

仅复测某折可使用以下命令。复测会更新该折测试报告，请勿在正式目录用截断参数执行。

```bash
python -B -u train_v2.py --config configs/rsff.json --data-root "$DATA" \
  --fold 1 --run-dir "$OUT/rsff/fold_1" --evaluate-only --checkpoint best --device cuda
```

每折的 `last.pt` 保存训练轮次、批次游标、优化器、混合精度状态、随机状态和最佳权重备份。`best.pt` 保存最佳验证轮次。按相同设置使用 `--resume auto` 从最近的完整快照恢复。仅加载可信来源的权重。代码、配置、归一化或数据划分与断点不符时会拒绝恢复。

以 `test_results.json` 的 `status == "complete"`、`formal_result == true`、`training_completion_verified == true` 和 `scenarios.none.complete_coverage == true` 联合确认该折完成。读取 `scenarios.none.metrics.mIoU`，保留 `test/none/confusion_matrix.json` 供复核。`progress.json`、`history.json`、`run_config.json`、`split_patch_ids.json` 和 `normalization.json` 提供运行及复现信息。

原始来源及许可见 [RSFF 适配说明](vendor/rsff/ADAPTATION.md)、[RSFF 许可](vendor/rsff/LICENSE)、[AnySat 说明](vendor/anysat/UPSTREAM.md)、[AnySat 许可](vendor/anysat/LICENSE) 与 [PASTIS 数据许可](PASTIS-LICENSE.txt)。
