# 项目适配版结果汇总

单位为百分数。横线表示缺少完整、可核对的结果。

| 方法 | PASTIS-R 测试 mIoU | Ghana 测试 mIoU | SICKLE 测试水稻 IoU | SICKLE 验证水稻 IoU（仅供参考） |
|---|---:|---:|---:|---:|
| MAESTRO | 58.55 | — | — | — |
| UTAE-SegMask | 63.84 | — | — | — |
| RSFF | — | — | — | — |
| AnySat Base | — | — | — | — |
| OATF-Net V2.1 | 66.34 | — | — | — |

PASTIS-R 合并五折互斥测试集的混淆矩阵后计算 mIoU。MAESTRO、UTAE-SegMask 和 OATF-Net V2.1 沿用冻结结果。
Ghana 按官方单次划分统计。历史 Late Fusion 测试 mIoU 为 43.91%，仅作背景参考。
SICKLE 验证集不能充当测试集。单次报告使用种子 1。

## 新实验核对进度

| 方法 | PASTIS-R | Ghana | SICKLE |
|---|---:|---:|---:|
| MAESTRO | 已冻结 | 0/1 | 0/1 |
| UTAE-SegMask | 已冻结 | 0/1 | 0/1 |
| RSFF | 0/5 | 0/1 | 0/1 |
| AnySat Base | 0/5 | 0/1 | 0/1 |
| OATF-Net V2.1 | 已冻结 | 0/1 | 0/1 |

进度按单次报告计数。跨折、跨种子或跨方法核对失败时，结果表保留空格。详见 audit.json。
