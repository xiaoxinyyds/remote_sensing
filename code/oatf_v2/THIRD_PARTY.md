# 第三方源码与数据

| 组件 | 使用方式与固定版本 |
| --- | --- |
| PASTIS-R | 官方数据集 Zenodo 5735646，CC BY 4.0。本目录带从训练组计算的归一化参数和以图块 ID 标识的固定验证/测试清单。 [数据集](https://doi.org/10.5281/zenodo.5735646) |
| PASTIS / U-TAE | 数据接口参考 PASTIS Benchmark，时序聚合及空间网络沿用本项目在 U-TAE 基础上的独立适配。 [PASTIS Benchmark 源码](https://github.com/VSainteuf/pastis-benchmark/tree/43a0eceb9f40a6e6b0863b1a591407877812efcc) · [MIT 许可](licenses/pastis-benchmark-MIT.txt) · [U-TAE 源码](https://github.com/VSainteuf/utae-paps/tree/987874e27a98bb399277f2d55eb010744d26f881) · [MIT 许可](licenses/utae-paps-MIT.txt) |
| MAESTRO | 作者 Patchify、PixelifyHead 及时间编码来自固定提交，Apache-2.0。ViT 模块固定为 1.6.5，MIT。einops 固定 0.7.0，随附 MIT 许可。 [具体提交与适配](project_earlystop/vendor/maestro/UPSTREAM.md) |
| UTAE-SegMask | 作者仓库 README 声明 MIT，固定提交没有其所链接的独立 LICENSE 文件。本仓库提供从固定提交获取依赖的脚本与本项目适配，生成的上游文件需按源项目的条款使用。 [固定源版本](https://github.com/was-xy/extended-pastis-r/tree/15c38c9ae5b9433423f4de53f9b358378b01f36c) · [论文](https://doi.org/10.1016/j.jag.2026.105357) · [复原脚本](ops/fetch_utae_segmask.py) |
| AnySat | 作者网络及许可随附，暂停版本保留复核入口。 [固定版本与变更](project_earlystop/vendor/anysat/UPSTREAM.md) |
| RSFF | 作者 PASTIS-R 网络及 CC0 许可随附，源文件保留各自的上游署名。 [固定版本与变更](project_earlystop/vendor/rsff/ADAPTATION.md) |

MAESTRO、UTAE-SegMask、AnySat 与 RSFF 的适配只接收统一协议规定的 PASTIS-R 观测，从随机权重开始。引用与对照报告应写明适配方式和实验的训练/验证/测试划分。
