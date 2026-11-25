# M2/M3补充（2026-11-15）

本包在独立目录复用已完成B2代码。新增缺口条件分配、共享SAR及分轨修正、老师监督、训练队列与评估由本项目实现；不声称是外部论文完整复现，也不预先声称创新有效。老师权重来自用户已完成的同折B2，包内没有服务器密码或通知密钥。下面保留基础代码来源及MIT许可说明。

# 来源与许可

本目录是2026-11-09独立建立的B2/M1原型，数据层、空间模块与L-TAE从本机B1工程复制，原B1源代码未在此阶段修改。新增 `ct_align.py` 与 `fusion_segmenter.py` 为本项目实现。AnytimeFormer仅作为真实日期Query/Key组织的概念参考，未复制其训练器或将其反射率重建任务当作语义分割实现。

PASTIS-R的数据布局、日期参考日、TARGET第0层读取方式，参考 Vivien Sainte Fare Garnot 的 [pastis-benchmark](https://github.com/VSainteuf/pastis-benchmark)，固定阅读版本 commit `43a0eceb9f40a6e6b0863b1a591407877812efcc`，文件 `code/dataloader.py`、`code/collate.py`。上游为MIT许可。

本工程独立重写语义数据读取与批处理，以保留逐帧日期、关闭隐式标准化并增加显式mask；未在官方仓库内改写文件。上游源码和许可的本地快照位于 `E:\remote_sensing\documents\代码阅读指南\源码快照\pastis-benchmark`。另附上游MIT许可于 `licenses/pastis-benchmark-MIT.txt`。

三模态B1的空间CNN、L-TAE、时间注意力skip聚合和decoder参考同作者的[utae-paps](https://github.com/VSainteuf/utae-paps)，本机固定commit为`987874e27a98bb399277f2d55eb010744d26f881`，涉及`src/backbones/utae.py`、`ltae.py`、`positional_encoding.py`。适配代码保留原作者说明；另附上游MIT许可于`licenses/utae-paps-MIT.txt`，模型目录亦保留许可。

B1改动包括显式mask、Masked Temporal GroupNorm、有效帧分块与checkpoint、缺模态fallback及三路特征融合。它是新工程中的适配基线，不声称与原论文网络/训练逐项完全一致。论文/数据引用见上游README及老师的方法论。PyTorch和NumPy分别按其自身许可分发；本项目使用本机已安装环境，没有复制其包源码。
