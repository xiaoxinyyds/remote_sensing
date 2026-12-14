# Ghana 四作物语义分割基线

主实验使用 Sentinel-1 和 Sentinel-2 两路时序特征做后期融合。另提供只用 Sentinel-2 做预测的对照配置。[A10 正式配置](configs/ghana_late_fusion_a10.json) · [正式结果、数据检查与性能记录](../../results/ghana_baseline/)

## 数据和评估

从 [SustainBench](https://sustainlab-group.github.io/sustainbench/docs/datasets/sdg2/crop_type_mapping_ghana-ss.html) 获取 `africa_crop_type_mapping_v1.0`。将 `DATA_ROOT` 指向包含 `ghana/` 的目录。读取器使用以下文件，`<id>` 为补零至六位的编号。两种模型共用读取器，S2 对照也需准备 S1 文件。

```text
ghana/
  list_eval_partition.csv
  npy/ghana_<id>.npz
  s1/s1_ghana_<id>.json
  s2/s2_ghana_<id>.json
  truth/ghana_<id>.npz
```

按官方 CSV 的 `partition` 列固定划分，0、1、2 分别为训练 2,260 块、验证 298 块、测试 323 块。归一化只统计训练划分。按[原项目预处理](https://github.com/roserustowicz/crop-type-mapping/blob/master/preprocess.py#L71-L116)保留花生、玉米、水稻、大豆，原始标签 1 至 4 映射为 0 至 3。其余像素统一设为 255，训练损失、验证与测试均忽略。报告 mIoU、OA、macro-F1 和混淆矩阵。

## 用已发布的权重评估

在本目录安装依赖后，从 [Ghana Release](https://github.com/xiaoxinyyds/remote_sensing/releases/tag/ghana-baseline-2026-12-14) 下载 `ghana-late-fusion-seed1-eval.zip`，解压到仓库外的可写目录。以下示例假设解压目录为 `/data/ghana-runs`。测试报告、训练历史和归一化参数均在包内。重新评估会另写 `eval_test_best.json`。

```bash
python evaluate.py --run-dir /data/ghana-runs/ghana_late_fusion_seed1 --data-root /data/africa_crop_type_mapping_v1.0 --split test
```

## 直接训练

在本目录和独立 Python 环境中执行。把示例中的两个绝对路径换成本机路径。先用小批量检查数据、前向与反向传播，再启动完整训练。

```bash
python -m pip install -r requirements.txt
export DATA_ROOT=/data/africa_crop_type_mapping_v1.0
OUT=/data/ghana-runs
python tools/smoke_test.py --data-root "$DATA_ROOT" --region ghana --model-type late_fusion --device cuda --stats-samples 16
python train.py --config configs/ghana_late_fusion_a10.json --data-root "$DATA_ROOT" --output-root "$OUT" --run-name ghana_late_fusion_seed1
```

中断后在原训练命令末尾加 `--resume`。完成时自动载入最佳权重测试一次，结果写到 `$OUT/ghana_late_fusion_seed1/test_results.json`。可独立核查验证分数。

```bash
python evaluate.py --run-dir "$OUT/ghana_late_fusion_seed1" --data-root "$DATA_ROOT" --split val
```

[S2 对照](configs/ghana_s2_only.json)和[通用融合配置](configs/ghana_late_fusion.json)各自使用独立运行名。它们的保存间隔和早停设置与 A10 配置不同。目录另保留 South Sudan 的配置模板，本次记录只涉及 Ghana。

## A10 训练策略

- 固定种子 1，训练 batch 4，验证 batch 8，每次处理 128 帧，关闭空间激活重算。使用 FP16 AMP、AdamW、初始目标学习率 0.001、500 步预热和余弦衰减。交叉熵类别权重与训练像素频率的平方根成反比。
- 每轮按验证 mIoU 选模，只有严格提高才替换 `best.pt`。至少训练 25 轮，当距最佳轮已满 12 轮时早停，最迟在第 60 轮结束。
- 第 1 轮第 10 批、每轮每 100 批和每轮结束时更新 `last.pt`。保留最多 60 份 `ckpt_epoch_NNNN.pt`。断点包含采样进度、优化器、混合精度、随机状态和早停记录。逐轮指标见 `history.json`。

## Linux 缓存与后台运行

以下是独立部署方式。将本目录复制为 `/opt/ghana-a10/ghana_baseline`，上层目录留给环境、缓存和训练输出。首次建缓存需至少 22 GiB 可用空间，另为数据和权重预留空间。更换数据集时使用新的缓存目录。缓存仅替代传感器数组读取，原始标签、日期和划分仍需保留。

```bash
cd /opt/ghana-a10/ghana_baseline
python3.12 -m venv ../venv
../venv/bin/python -m pip install -r requirements-a10-lock.txt
export DATA_ROOT=/opt/ghana-a10/data/africa_crop_type_mapping_v1.0
../venv/bin/python tools/prepare_ghana.py --data-root "$DATA_ROOT" --cache ../cache --workers 5
bash scripts/profile_a10.sh
```

预检会比较 7 个图块的原始与缓存张量，并对 48 个训练样本测速。复测[第二轮 144 样本对比](../../results/ghana_baseline/sweep.json)可继续执行下面的命令。每组参数依次表示 batch、帧分块大小和是否重算空间特征。

```bash
export GHANA_ARRAY_CACHE="$PWD/../cache" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
../venv/bin/python tools/benchmark.py --data-root "$DATA_ROOT" --config configs/ghana_late_fusion.json \
  --stats ../cache/train_stats.json --samples 144 --cases 4:64:0,4:128:0,6:64:0,6:128:0,8:128:0,4:8:1 \
  --out ../artifacts/sweep.json
```

前台运行用 `bash scripts/run_a10.sh`。使用 systemd 托管时，改用 `sudo bash scripts/enable_a10_services.sh`。如数据目录与示例不同，在 `/etc/ghana-a10.conf` 中写入与建缓存相同的 `DATA_ROOT=/绝对路径`。同一运行名仅启动一个训练进程，重启时自动读取已有断点。日志在 `../logs/train.log`，结果在 `../results/ghana_late_fusion_seed1_a10/`。

如需同步至自己的私有 OSS，先安装已配置的 ossutil 1.7.19 到 `../bin/ossutil`，确保服务账户可读其独立凭据文件。在上述配置文件另写一行 `OSS_RESULTS_URI=oss://your-bucket/your-prefix`，再运行 `sudo bash scripts/enable_a10_services.sh --with-backup`。备份每 60 秒增量上传，跳过临时文件，完成最终结果同步后退出。请将凭据保存在仓库外。

时序与空间编码器参考 [U-TAE](https://github.com/VSainteuf/utae-paps)，保留[上游许可](LICENSE_UTAE_MIT.txt)。
