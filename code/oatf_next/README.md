# Ghana、SICKLE 与 PASTIS-R 对比实验

[Ghana 与 SICKLE 的十组实测](../../results/oatf_next/) · [三版源码与指纹](SOURCES.md) · [PASTIS-R AnySat Base 五折启动](PASTIS_ANY_SAT.md)

本工程对比 OATF-Net V2.1、UTAE-SegMask、MAESTRO、RSFF 和 AnySat Base。模型从头监督训练，输入和标签按项目协议适配。Ghana 与 SICKLE 各有 5 组固定划分结果。PASTIS-R 的 AnySat Base 尚缺五折结果，RSFF 在总表中引用论文分数，项目内复现入口单独保留。

## 核对已发布结果

在仓库根目录用 Python 3.11 或更新版本运行。第一条命令核对全仓结果，第二条只汇总本项目实验并将缺项留空。文献引用保留在[工作簿](../../results/oatf_next/comparison.xlsx)中。

```bash
python tools/verify_results.py
python code/oatf_next/summarize.py --runs results/oatf_next --out ../reports
```

## 准备源码与环境

使用 Git 和与显卡驱动匹配的 CUDA 版 PyTorch。以下命令从仓库根目录开始，在同一 Bash 会话运行。将 `WORK` 改为有足够空间的外部目录。首次恢复会按固定提交获取 UTAE-SegMask 的九份依赖，随后可离线导出其他版本。可选的离线来源见[版本说明](SOURCES.md)。PASTIS-R 的独立启动脚本不需要这一步。

```bash
set -e
SRC="$PWD/code/oatf_next"
WORK=/data/oatf
R="$WORK/runs"
python -m pip install -r "$SRC/requirements.txt"
python "$SRC/restore_sources.py"
python "$SRC/restore_sources.py" --check
python "$SRC/restore_sources.py" --version ghana --output "$WORK/ghana"
python "$SRC/restore_sources.py" --version ghana-rsff --output "$WORK/ghana-rsff"
cd "$SRC"
python -B -m unittest -v test_pipeline test_summary sickle.test_sickle
```

训练入口 `plan.py` 默认列出所选配置。仅当传入 `--execute` 才会执行。请将训练输出放在仓库外，首次运行用 `--smoke` 检查显存、数据读取和有效优化步数，短测会写入 `_smoke` 子目录。以下脚本重跑实测方法，查看报告无需重训。

## Ghana 四作物测试

按[基线说明](../ghana_baseline/#数据和评估)准备 v1.0 数据。`G` 下应有 `ghana/list_eval_partition.csv` 和 `ghana/{npy,truth,s1,s2}`。默认直接读取原始数据。若 I/O 占比较高，可用 `python prepare_ghana.py --data-root "$G" --cache "$WORK/ghana-cache" --workers 4` 生成缓存，并在同一终端设置 `export GHANA_ARRAY_CACHE="$WORK/ghana-cache"`。

```bash
G=/data/africa_crop_type_mapping_v1.0
cd "$WORK/ghana"
for M in v21 utae_segmask maestro anysat
do
  python plan.py --dataset ghana --method "$M" --ghana-root "$G" --runs "$R" --smoke --execute
  python plan.py --dataset ghana --method "$M" --ghana-root "$G" --runs "$R" --execute
done
cd "$WORK/ghana-rsff"
python plan.py --dataset ghana --method rsff --ghana-root "$G" --runs "$R" --smoke --execute
python plan.py --dataset ghana --method rsff --ghana-root "$G" --runs "$R" --execute
```

RSFF 从头重跑建议全程用 FP32 计算注意力打分、Top-k 和 softmax。归档实测在第 4 轮第 500 步切换，重跑可能与归档有数值差异。[迁移工具](rsff_recovery/)只适用于持有该次原始断点的维护者。若要复查，先确认输入可信且与 `lineage.json` 所列哈希一致，再用 `python "$SRC/rsff_recovery/prepare.py" "$ORIGINAL" "$NEW" "$WORK/ghana-rsff"` 复制到新目录，随后用 `python "$SRC/rsff_recovery/preflight.py" "$NEW" "$G" "$WORK/ghana-rsff"` 检查。普通复现不需要迁移。

## SICKLE 水稻分割验证

从[作者页面](https://github.com/Depanshu-Sani/SICKLE#sickle-dataset-download)获得数据。复现归档的缓存指纹时，按 [ZIP 转换步骤](zip_tools/)直接读取授权压缩包。已有解压目录也可按下例重新生成独立缓存。两种准备方式的清单可能记录不同的来源信息，续训须使用原缓存。公开包缺少测试真值，使用 `--public-only`。

```bash
cd "$SRC"
S="$WORK/sickle-s1s2"
# 已从 ZIP 生成缓存时，跳过以下三条原始数据转换命令
python -m pip install "rasterio>=1.4,<2"
python -m sickle.prepare --raw /data/SICKLE --inventory --public-only
python -m sickle.prepare --raw /data/SICKLE --out "$S" --public-only
python -m sickle.prepare --out "$S" --check
python plan.py --dataset sickle --sickle-root "$S" --runs "$R" --smoke --execute
python plan.py --dataset sickle --sickle-root "$S" --runs "$R" --execute
python summarize.py --runs "$R" --out "$WORK/reports"
```

[数据规则](sickle/README.md)规定 S2 用 B2 质量筛选，保留训练 1,937 个和验证 227 个图块。只用训练集估计归一化统计。1 表示水稻，0 表示非水稻，255 忽略。水稻 IoU 按累计混淆矩阵计算，验证集也用于选模。UTAE-SegMask 采用稀疏有效像素上的 BCE 和 Dice，另加辅助交叉熵。

## 训练与恢复

- Ghana 与 SICKLE 都使用种子 1、batch 4、chunk 32、AdamW 和混合精度。至少 25 轮，连续 12 轮没有严格提升时早停，上限 60 轮。Ghana 监测四类验证 mIoU，用最佳权重测试。SICKLE 监测验证水稻 IoU。
- `train.py` 保存最佳和最新状态，`--keep` 控制近期完整轮次数，`--step-save` 控制批次保存间隔。重新执行相同命令可续训。仅加载可信断点，保持数据清单、源码指纹、批量及精度一致。
- `bench.py` 可用真实训练样本做吞吐测试。并发测试使用不同方法和输出路径，参数见 `python bench.py --help`。`evidence/` 保存初期计划及短测估计，当前状态见[正式报告](../../results/oatf_next/)。
- PASTIS-R 使用 S2、S1 升降双轨和 19 类含背景标签，详见[评估协议](pastis/)和[上游代码及许可](../oatf_v2/THIRD_PARTY.md)。Ghana 与 SICKLE 均只使用一路 S1 和一路 S2。
