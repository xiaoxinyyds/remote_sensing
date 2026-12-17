# Ghana 与 SICKLE 实验结果

[下载实验对照表](comparison.xlsx) · [十组实测 CSV](metrics.csv) · [训练说明](../../code/oatf_next/) · [源码与指纹](../../code/oatf_next/SOURCES.md)

工作簿收录 PASTIS-R、Ghana 和 SICKLE 共 14 组项目实测、1 组文献参考。PASTIS-R AnySat Base 五折仍空缺。新归档的十组训练都使用种子 1。下表按未舍入分数计算并显示百分数。点击方法名查看混淆矩阵和配置，点击轮次查看训练历史。

## Ghana 官方测试集

训练 2,260 个图块，验证 298 个图块，选定最佳权重后在 323 个测试图块上统计 59,256 个有效像素。四类分别为花生、玉米、水稻和大豆。

| 方法 | mIoU | OA | Macro-F1 | 最佳轮次 / 结束轮次 |
| --- | ---: | ---: | ---: | ---: |
| [Late Fusion](../ghana_baseline/test_results.json) | 43.91 | 65.91 | 59.59 | [12 / 25](../ghana_baseline/history.json) |
| [AnySat Base](ghana/anysat/seed_1/test_results.json) | 39.26 | 58.61 | 54.88 | [17 / 29](ghana/anysat/seed_1/history.json) |
| [MAESTRO](ghana/maestro/seed_1/test_results.json) | 14.26 | 55.29 | 18.71 | [25 / 37](ghana/maestro/seed_1/history.json) |
| [UTAE-SegMask](ghana/utae_segmask/seed_1/test_results.json) | 31.66 | 62.01 | 44.20 | [47 / 59](ghana/utae_segmask/seed_1/history.json) |
| [RSFF](ghana/rsff/seed_1/test_results.json) | 46.74 | 64.12 | 62.28 | [27 / 39](ghana/rsff/seed_1/history.json) |
| [OATF-Net V2.1](ghana/v21/seed_1/test_results.json) | 42.15 | 62.94 | 57.80 | [38 / 50](ghana/v21/seed_1/history.json) |

RSFF 从第 4 轮第 500 步的断点恢复，后续对注意力打分、Top-k 和 softmax 使用 FP32。[迁移记录](ghana/rsff/seed_1/migration.json)保留了修复前后源码和断点摘要。MAESTRO 的混淆矩阵中有 58,940 个像素预测为玉米、316 个预测为花生，水稻和大豆预测数均为零。表中保留该次训练的实际表现。

## SICKLE 公开验证集

使用 Sentinel-1 与 Sentinel-2，共 1,937 个训练和 227 个验证图块。公开包的 206 条测试记录缺少真值。本表按 9,860 个验证像素汇总水稻正类 IoU，验证集也用于早停。请与双类 mIoU、独立测试结果分开引用。

| 方法 | 水稻 IoU | OA | Macro-F1 | 最佳轮次 / 结束轮次 |
| --- | ---: | ---: | ---: | ---: |
| [AnySat Base](sickle/anysat/seed_1/validation_results.json) | 69.21 | 91.82 | 88.26 | [16 / 28](sickle/anysat/seed_1/history.json) |
| [MAESTRO](sickle/maestro/seed_1/validation_results.json) | 49.19 | 83.79 | 77.65 | [4 / 25](sickle/maestro/seed_1/history.json) |
| [UTAE-SegMask](sickle/utae_segmask/seed_1/validation_results.json) | 63.57 | 89.66 | 85.50 | [20 / 32](sickle/utae_segmask/seed_1/history.json) |
| [RSFF](sickle/rsff/seed_1/validation_results.json) | 83.25 | 95.67 | 94.01 | [6 / 25](sickle/rsff/seed_1/history.json) |
| [OATF-Net V2.1](sickle/v21/seed_1/validation_results.json) | 74.00 | 92.62 | 90.08 | [5 / 25](sickle/v21/seed_1/history.json) |

## 核验和复现

在仓库根目录执行 `python tools/verify_results.py`，检查评估覆盖、逐轮验证、早停、最佳轮次、混淆矩阵与汇总 CSV。各方法的 `seed_1` 目录包括配置、样本 ID、归一化统计、训练历史、最终报告和 `checkpoint_sha256.json`。检查清单中 `last.pt` 与末轮快照可能是同一内容。Git 中只保存摘要，权重及影像另存。离线核验报告不需要这些大文件。

[PASTIS-R 五折实测](../formal_fivefold/)沿用既有报告。工作簿中 RSFF 的 61.75%† 来自 [He 等（2026），§4.3.2 表 2](https://doi.org/10.1080/15481603.2026.2739002)，使用 64 × 64 裁剪。历史实验和不同评估条件的文献结果在工作簿里单列。
