# PASTIS-R · AnySat Base 五折训练

这是面向 Linux 单卡或多机分折的监督式语义分割项目。输入包括 S2、S1 升轨和 S1 降轨，图块 128×128，19 类含背景，忽略 void。使用 AnySat Base 架构从头训练。原论文的 PASTIS-HD 含 SPOT 和不同雷达输入，不能与这里的分数互换。

## 在新服务器启动

从仓库根目录执行 `cd code/oatf_next`。已有解压数据时，直接使用下文的 `--data` 参数。另可在仓库根目录运行以下命令，从[魔搭公开镜像](https://www.modelscope.cn/datasets/lightyoo/Pastis-R/files)下载 56 个分卷和配套文件，约 48.84 GiB。中断后重复运行，脚本核对 SHA-256 并跳过已校验文件。

```bash
python tools/fetch_pastis.py /data/pastis-archive --workers 2
cd code/oatf_next
```

已备齐分卷时直接指定 `--archive-dir`。也支持同目录下的完整单包 `PASTIS-R_AnySat.tar.zst`。不要逐个解压分卷。仓库已经包含训练代码，无需重复解压镜像中的独立训练包。

使用已配置 NVIDIA 驱动和 CUDA 版 PyTorch 的 Linux 环境。建议 Python 3.11、PyTorch 2.7.1、NumPy 1.26.4，先在目标卡按正式尺寸短测。推荐 48 GiB 及以上显存和 32 GiB 及以上内存，具体显存由样本时相和显卡决定。程序默认给显卡预留 4.5 GiB。若使用容器，建议共享内存 4 GiB 以上。共享内存过小时会自动将数据加载进程数设为 0。

```bash
nohup bash start.sh --archive-dir /data/pastis-archive --data /data/PASTIS-R --runs /data/runs > /data/train.log 2>&1 < /dev/null &
echo $! > /data/train.pid
tail -f /data/train.log
```

默认在代码目录的上一级查找数据包，依次解压、核验、短测、串行训练全部五折、用各折最佳模型测试，最后汇总。启动脚本自动补装缺少的 NumPy 和 zstandard。服务器离线时可提前安装 `server-requirements.txt` 所列依赖。若已有解压的原始 PASTIS-R，直接用下列命令指定包含 metadata.geojson 的目录。

```bash
bash start.sh --data /data/PASTIS-R --runs /data/runs --folds 1
```

## 分卡或多台服务器

先在每台机器执行一次准备，完成后再让多个进程共用这台机器的数据。准备步骤只需一次，不能多个进程向同一目录解压。以下命令均在 code/oatf_next 目录下运行。

```bash
python -m pip install -r server-requirements.txt
python run.py prepare --archive-dir /data/pastis-archive --data /data/PASTIS-R
CUDA_VISIBLE_DEVICES=0 nohup bash start.sh --data /data/PASTIS-R --runs /data/runs --folds 1 2 3 > /data/card0.log 2>&1 < /dev/null &
CUDA_VISIBLE_DEVICES=1 nohup bash start.sh --data /data/PASTIS-R --runs /data/runs --folds 4 5 > /data/card1.log 2>&1 < /dev/null &
```

两台单卡机器都设为 0，分别跑 1 2 3 和 4 5。五台机器可以各跑一折。每个进程只暴露一张卡。禁止两个进程写入同一折。多机结果收齐后将各自的 fold_1 至 fold_5 放进同一目录 `/data/runs/pastis/anysat`，运行以下命令。

```bash
python run.py status --runs /data/runs
python run.py summary --runs /data/runs
```

## 断点、早停和恢复

- 正式训练固定 seed 1、batch 4、row_chunk 16、Adam、学习率 0.001、FP16 动态梯度缩放，初始缩放 128。最高 100 轮，至少 40 轮，验证 mIoU 连续 15 轮未提升即停。模型选择只看验证集。
- 第一轮第 5 批、每 20 批和每轮训练结束、验证前均更新 last.pt。每次完整验证后再写一次。保留 best.pt、last.pt、最近 5 个完整轮次和最近 2 个批次快照。数据盘支持硬链接时会复用同一内容。每折建议预留 16 GiB。数据压缩包约 48.84 GiB，解压约 66.34 GiB。同盘保留所有压缩数据、五折结果和环境时建议开机前至少预留 220 GiB 的总可用容量。
- 更频繁保存可用 `bash start.sh --step-save 10 --keep-steps 3 --keep-epochs 6`，需相应增加存储。单份完整快照约 1.52 GiB，网络盘可能拖慢训练。
- 中断时对启动脚本打印或保存的当前进程号发送 SIGTERM，例如 `kill -TERM "$(cat /data/train.pid)"`，请先核实进程号。等待现批完成并写完再关机。异常断电只能恢复最近一次已写完的快照。验证或测试未完成时重新执行该阶段。再次启动相同命令将从 last.pt 续训，已完成且通过核对的折会跳过。通常保留首次短测即可，续训可附加 `--skip-smoke`。
- 迁移时用 `rsync -aH` 复制整个目标折目录及同版本代码。保持数据、软件版本和训练参数一致。训练随机数、样本顺序、模型、优化器、AMP 缩放、指标累积和轮内样本游标均保存在断点中。异构 GPU 或 PyTorch 版本变动可能引入数值差异。只加载自己可信的断点。
- 若 last.pt 损坏，先另存原目录。在新的输出根创建对应折目录，只复制所选的最近完好 ckpt_step 或 ckpt_epoch 文件并命名为 last.pt，继续时从历史最佳权重自动重建 best.pt。不要把旧实验目录中的 test_results.json 复制到未完成的恢复目录。旧版本没有轮内恢复字段，不能混用不同版本指纹。

## 运行记录和验证

`runs/pastis/anysat/fold_N/` 中有 progress.json、console.log、history.json、metrics.jsonl、split_patch_ids.json、normalization.json、模型断点和正式 test_results.json。最终的 fivefold.json 先合并五折混淆矩阵，再重新计算覆盖 2,433 个测试图块的整体 mIoU，单位为百分数。只跑部分折时不产生五折总分。

```bash
python run.py smoke --data /data/PASTIS-R --folds 1
python pastis/test_resume.py --workers 0
python pastis/test_resume.py --workers 2
```

正式短测为 2 个训练批次和 1 个验证批次，不计入最终结果。独立恢复测试用小型随机网络对照连续训练与不同中断位置重启后的参数、样本顺序、混淆矩阵与更新次数。在本机用真实图块、Base 网络和 CUDA 完成了 batch 1、row_chunk 4 的中断恢复与验证。目标服务器的正式批量请以启动短测为准。

## 来源和许可

请阅读 [数据出处与修改记录](PASTIS-R-SOURCES.md)、[上游源码说明](pastis/vendor/anysat/UPSTREAM.md)、[AnySat MIT 许可](pastis/vendor/anysat/LICENSE)、[PASTIS 代码许可](pastis/PASTIS-LICENSE.txt) 和 [第三方声明](third_party_licenses/README.md)。
