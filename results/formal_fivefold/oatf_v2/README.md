# PASTIS-R 三种方法的五折测试

每折使用正常观测验证集的 mIoU 选定权重。三种方法各覆盖 2,433 个测试图块和 36,022,492 个有效像素。合并分数由五折混淆矩阵相加后计算，逐折均值和样本标准差见各方法的汇总文件。

[训练与复现](../../../code/oatf_v2/README.md) · [历史实验工作簿，统计至 V2](pastis-r-through-v2.xlsx) · [V2.1 五折结果](../oatf_v21/)

各折保留了测试报告、混淆矩阵、划分、训练集归一化参数、配置与逐轮训练摘要。报告中的权重指纹来自原始实验记录，路径已改为相对标记。每轮的训练和验证分数均以百分数记录。

## OATF-Net V2

[合并矩阵和逐折统计](ours/overall_results.json) · [训练配置](../../../code/oatf_v2/project_earlystop/configs/ours.json)

| 折次 | 测试图块 | mIoU | OA | Macro-F1 | 最佳轮 / 结束轮 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [第 1 折](ours/fold_1/test_results.json) | 496 | 64.64% | 83.39% | 77.07% | 80 / 95 |
| [第 2 折](ours/fold_2/test_results.json) | 487 | 65.16% | 84.34% | 77.29% | 77 / 92 |
| [第 3 折](ours/fold_3/test_results.json) | 494 | 64.46% | 83.68% | 76.63% | 51 / 66 |
| [第 4 折](ours/fold_4/test_results.json) | 474 | 63.34% | 83.67% | 75.71% | 42 / 57 |
| [第 5 折](ours/fold_5/test_results.json) | 482 | 65.84% | 84.40% | 78.07% | 36 / 51 |
| **合并** | **2,433** | **64.76%** | **83.90%** | **77.07%** | — |

## UTAE-SegMask

[合并矩阵和逐折统计](utae_segmask/overall_results.json) · [训练配置](../../../code/oatf_v2/project_earlystop/configs/utae_segmask.json)

| 折次 | 测试图块 | mIoU | OA | Macro-F1 | 最佳轮 / 结束轮 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [第 1 折](utae_segmask/fold_1/test_results.json) | 496 | 63.71% | 83.17% | 76.37% | 48 / 63 |
| [第 2 折](utae_segmask/fold_2/test_results.json) | 487 | 64.19% | 83.62% | 76.63% | 43 / 58 |
| [第 3 折](utae_segmask/fold_3/test_results.json) | 494 | 63.97% | 83.07% | 76.18% | 61 / 76 |
| [第 4 折](utae_segmask/fold_4/test_results.json) | 474 | 61.96% | 82.65% | 74.59% | 62 / 77 |
| [第 5 折](utae_segmask/fold_5/test_results.json) | 482 | 64.48% | 83.59% | 76.82% | 36 / 51 |
| **合并** | **2,433** | **63.84%** | **83.22%** | **76.33%** | — |

## MAESTRO（学习率 0.0001）

[合并矩阵和逐折统计](maestro_lr1e4/overall_results.json) · [训练配置](../../../code/oatf_v2/project_earlystop/configs/maestro_lr1e4.json)

| 折次 | 测试图块 | mIoU | OA | Macro-F1 | 最佳轮 / 结束轮 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [第 1 折](maestro_lr1e4/fold_1/test_results.json) | 496 | 57.49% | 80.91% | 70.96% | 73 / 88 |
| [第 2 折](maestro_lr1e4/fold_2/test_results.json) | 487 | 59.28% | 82.19% | 72.22% | 51 / 66 |
| [第 3 折](maestro_lr1e4/fold_3/test_results.json) | 494 | 58.71% | 81.38% | 71.56% | 52 / 67 |
| [第 4 折](maestro_lr1e4/fold_4/test_results.json) | 474 | 56.82% | 81.10% | 70.01% | 52 / 67 |
| [第 5 折](maestro_lr1e4/fold_5/test_results.json) | 482 | 59.60% | 81.79% | 72.86% | 43 / 58 |
| **合并** | **2,433** | **58.55%** | **81.47%** | **71.76%** | — |
