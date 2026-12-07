# OATF-Net V2.1 正常观测五折

正式实验 `v21_pastis_final` 覆盖 PASTIS-R 全部 2,433 个测试图块。五折各使用该折的最佳验证权重预测对应测试组。 [训练与复现](../../../code/oatf_v2/project_v21/) · [混淆矩阵与汇总](overall_results.json) · [权重与训练历史](https://github.com/xiaoxinyyds/remote_sensing/releases/tag/oatf-v2.1-results-2026-12-07)

| 折次 | 测试图块 | mIoU | OA | Macro-F1 | 最佳轮 / 结束轮 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [第 1 折](fold_1/test_results.json) | 496 | 65.24% | 83.69% | 77.56% | 31 / 46 |
| [第 2 折](fold_2/test_results.json) | 487 | 67.46% | 84.66% | 79.32% | 42 / 57 |
| [第 3 折](fold_3/test_results.json) | 494 | 66.15% | 84.26% | 77.85% | 46 / 61 |
| [第 4 折](fold_4/test_results.json) | 474 | 64.67% | 83.82% | 76.86% | 43 / 58 |
| [第 5 折](fold_5/test_results.json) | 482 | 67.72% | 84.58% | 79.57% | 39 / 54 |
| **合并** | **2,433** | **66.34%** | **84.20%** | **78.35%** | — |

合并指标由五折测试混淆矩阵相加后计算，共 36,022,492 个有效像素。逐折均值对五折等权，标准差使用样本标准差，单位为百分点。 [合并指标与逐折统计](overall_results.json)

各折目录保存正式测试、混淆矩阵、运行配置、样本划分和训练归一化参数。公开 JSON 中的数据和检查点位置使用相对标记。Release 保留原始检查点和结构化训练历史。 [归档校验](archive_provenance.json)
