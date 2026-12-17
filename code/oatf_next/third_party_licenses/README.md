# 第三方来源与许可

本页记录 PASTIS-R 语义分割训练包引用的代码与数据来源。每份许可仅适用于相应材料。各许可证保留上游原文和署名。许可证文件于 2026 年 12 月 15 日核对。

## 训练代码

- [AnySat](https://github.com/gastruc/AnySat/tree/5f6f475e1a22ce5e3a56a5b18f4ed6d24eca2a4a) 取自提交 `5f6f475e1a22ce5e3a56a5b18f4ed6d24eca2a4a`。Copyright (c) 2023 Damien ROBERT。见 [MIT 许可原文](../pastis/vendor/anysat/LICENSE)和[版本与适配说明](../pastis/vendor/anysat/UPSTREAM.md)。引用 Astruc 等人的 [AnySat 论文，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Astruc_AnySat_One_Earth_Observation_Model_for_Many_Resolutions_Scales_and_CVPR_2025_paper.pdf)。本项目的适配器从头训练，使用 S2 和 S1 升降双轨，省略 SPOT，采用分行计算和激活检查点。
- [PASTIS benchmark](https://github.com/VSainteuf/pastis-benchmark) 提供数据读取和标签处理参考。Copyright (c) 2022  Vivien Sainte Fare Garnot (VSainteuf)。见[代码的 MIT 许可原文](../pastis/PASTIS-LICENSE.txt)。

## AnySat 引用的组件

下表的文件名相对于 `pastis/vendor/anysat/src/models/networks/encoder/utils/`。上游对引用代码做过适配。下列链接标明各组件的公开来源，未锁定的第三方历史版本以随包源码与原注释为准。

| 文件 | 来源与署名 | 随包许可 |
| --- | --- | --- |
| `utils.py` | 注释注明来自 [PyTorch Image Models](https://github.com/huggingface/pytorch-image-models/tree/main/timm)。[drop.py](https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/drop.py) 和 [mlp.py](https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/mlp.py) 署名 Copyright 2020 Ross Wightman。 | [Apache 2.0](timm-Apache-2.0.txt) · [上游原文](https://github.com/huggingface/pytorch-image-models/blob/main/LICENSE) |
| `utils.py` | 截断正态分布初始化及元组辅助函数引用 [PyTorch](https://github.com/pytorch/pytorch) 实现。PyTorch 和 Caffe2 的完整著作权人名单见许可文件。 | [PyTorch 许可](PyTorch-LICENSE.txt) · [上游原文](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| `ltae.py` | 多头注意力和缩放点积注意力模块注明改编自 [Attention Is All You Need PyTorch](https://github.com/jadore801120/attention-is-all-you-need-pytorch)。Copyright (c) 2017 Victor Huang。 | [MIT](Attention-Is-All-You-Need-PyTorch-MIT.txt) · [上游原文](https://github.com/jadore801120/attention-is-all-you-need-pytorch/blob/master/LICENSE) |
| `irpe.py` | 图像相对位置编码的对应参考实现为 [Microsoft Cream 中的 DeiT with iRPE](https://github.com/microsoft/Cream/tree/main/iRPE/DeiT-with-iRPE)。该子目录附有独立 Apache 许可。另保留仓库根目录的 Microsoft Corporation 署名和 MIT 声明。 | [iRPE Apache 2.0](iRPE-Apache-2.0.txt) · [子目录原文](https://github.com/microsoft/Cream/blob/main/iRPE/DeiT-with-iRPE/LICENSE) · [Cream MIT](Cream-MIT.txt) · [仓库原文](https://github.com/microsoft/Cream/blob/main/LICENSE) |

## 单独分发的 PASTIS-R 数据

Vivien Sainte Fare Garnot 与 Loic Landrieu，2021，[PASTIS-R，Zenodo](https://doi.org/10.5281/zenodo.5735646)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。项目重新打包了官方元数据所列 2,433 个图块的语义分割所需文件，加入完整性校验信息。该版本为项目整理版。影像使用 Copernicus 数据，由 CNES 为 THEIA 处理。地块标注源自法国 IGN 的地块识别系统。详见[作者的来源与致谢说明](https://github.com/VSainteuf/pastis-benchmark#credits)。

请按[作者引用说明](https://github.com/VSainteuf/pastis-benchmark#references)同时引用 PASTIS 原论文 [Panoptic Segmentation of Satellite Image Time Series with Convolutional Temporal Attention Networks](https://arxiv.org/abs/2107.07933) 和 PASTIS-R 论文 [Multi-modal temporal attention models for crop mapping from satellite time series](https://doi.org/10.1016/j.isprsjprs.2022.03.012)。
