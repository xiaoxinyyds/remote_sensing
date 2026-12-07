# OATF-Net V2.1

本目录对应 PASTIS-R 正常观测协议下的五折正式实验 `v21_pastis_final`。训练入口在独立的 V2.1 源码快照中。 [正式结果](../../../results/formal_fivefold/oatf_v21/) · [源文件指纹](source_manifest.json)

## 模型与训练协议

三路输入为 Sentinel-2 光学与 Sentinel-1 升轨、降轨雷达。每路用 24 个时间锚点汇聚有效观测，窗口半径为 20 天，距离衰减为 10 天。双轨雷达先融合，再作为光学特征的残差。解码器在 32、64、128 三个尺度上独立汇聚光学和雷达时间特征。

正式配方使用 128×128 图块、batch 4、FP16、seed 1、两个数据加载进程、CE + 0.5 Dice 和 AdamW。学习率前 5 轮线性预热，再做余弦衰减。以正常观测验证 mIoU 选择最佳权重。从第 40 轮起允许早停，连续 15 轮没有严格提升即停止，最多训练 100 轮。各折独立使用固定的训练、验证、测试划分和仅由训练组估计的归一化参数。 [锁定配置](configs/ours_v21.json) · [数据协议](configs/protocol_v1_1.json)

## 环境与输入

在仓库根目录按 Linux CUDA 配方安装和验证环境。正式运行记录使用 Python 3.12.3、PyTorch 2.12.1+cu130 和 NumPy 2.4.6。`DATA` 指向解压后的 PASTIS-R 数据根，`OUT` 指向仓库外的结果目录。 [CUDA 依赖](../../../environment/requirements-oatf-v2-cu130.txt) · [PASTIS-R 数据集](https://zenodo.org/records/5735646) · [上游许可](../THIRD_PARTY.md)

```bash
python3.12 -m venv .venv-v21
source .venv-v21/bin/activate
python -m pip install -r environment/requirements-oatf-v2-cu130.txt pytest
python -B environment/verify_env.py --profile pastis-r-cu130

cd code/oatf_v2/project_v21
DATA=/absolute/path/to/PASTIS-R
OUT=/absolute/path/to/oatf-v21-runs
python -B -m pytest -q tests/
```

## 短测与五折复现

```bash
python -B -u train_v2.py --config configs/ours_v21.json \
  --data-root "$DATA" --fold 1 --run-dir "$OUT/preflight/fold_1" \
  --epochs 1 --max-train-batches 4 --max-val-batches 2

for fold in 1 2 3 4 5; do
  python -B -u train_v2.py --config configs/ours_v21.json \
    --data-root "$DATA" --fold "$fold" --run-dir "$OUT/formal/fold_$fold" \
    --resume auto --test-after-training || break
done
```

## 权重测试与指标复算

从 Release 下载对应折的归档，将 `fold_N` 解压到独立目录。通过 Release 的 SHA-256 清单核对归档，再使用 `best.pt` 评价完整测试折。`last.pt` 含训练完成和续训状态。 [权重与训练历史](https://github.com/xiaoxinyyds/remote_sensing/releases/tag/oatf-v2.1-results-2026-12-07)

```bash
FOLD=1
python -B -u train_v2.py --config configs/ours_v21.json \
  --data-root "$DATA" --fold "$FOLD" --run-dir "$OUT/archived/fold_$FOLD" \
  --evaluate-only --checkpoint best

python -B summarize_v21.py --runs ../../../results/formal_fivefold/oatf_v21 \
  --data-root "$DATA"
```

`summarize_v21.py` 核对官方测试 ID、运行身份和混淆矩阵。合并指标先汇总五折混淆矩阵，逐折均值和样本标准差单独报告。仅从仓库 JSON 复算数值时，可在仓库根运行 `python tools/verify_results.py`。
