# 实验环境与安装

新增的 [Ghana 与 SICKLE 工程](../code/oatf_next/)使用 [requirements.txt](../code/oatf_next/requirements.txt)。Ghana 五项、SICKLE 的 V2.1 与 UTAE-SegMask 最终报告记录 A10 和 PyTorch 2.7.1+cu126。其余三项 SICKLE 最终报告记录 RTX 4080 和 PyTorch 2.12.1+cu130。处理 SICKLE 原始掩码还需 rasterio。[PASTIS-R 续训入口](../code/oatf_next/PASTIS_ANY_SAT.md) 另列分卷解压依赖。

下表区分归档中直接记录的环境和供复现使用的安装配置。早期实验的逐次训练记录见 [runtime-evidence.json](runtime-evidence.json)。

| 实验 | 原始记录或部署配置 | 数据 |
|---|---|---|
| B0，U-TAE S2 五折 | 部署目标为 Linux x86-64、Python 3.11、RTX A4000 16 GiB，安装锁为 PyTorch 2.7.0+cu128、NumPy 1.26.4、torch-scatter 2.1.2+pt27cu128。结果 `conf.json` 记录 `device=cuda`，Python 补丁版本和驱动版本未记录 | 原版 [PASTIS](https://zenodo.org/records/5012942) |
| B1、B2、M1 各五折 | 15 份运行配置均记录 Linux x86-64、Python 3.12.3、PyTorch 2.12.1+cu130、NumPy 2.4.6、RTX 4080 SUPER、AMP 开启。逐折配置未记录显存容量和驱动版本 | [PASTIS-R](https://zenodo.org/records/5735646) |
| 旧 M2/M3 两项首折 | 两份运行配置均记录 Linux x86-64、Python 3.12.3、PyTorch 2.12.1+cu130 和 NumPy 2.4.6 | [PASTIS-R](https://zenodo.org/records/5735646) |
| Stage 4 M2（8 项）、Stage 5 M3（9 项） | 17 份运行配置均记录 Python 3.12.3、PyTorch 2.12.1+cu130、CUDA 13.0、RTX 4080 SUPER、33796456448 字节可见显存与 AMP 开启。逐次配置未记录 NumPy、OS 和驱动，安装配置沿用同项目已记录的 NumPy 2.4.6 | [PASTIS-R](https://zenodo.org/records/5735646) |
| OATF-Net V2 / V2.1 / MAESTRO / UTAE-SegMask | 两台 Linux x86-64，Python 3.12.3，PyTorch 2.12.1+cu130，NumPy 2.4.6，RTX 4080 SUPER 32,760 MiB，驱动 595.71.05，FP16 AMP | [PASTIS-R](https://zenodo.org/records/5735646) |
| Ghana S1 + S2 | Linux x86-64、Python 3.12.3、PyTorch 2.7.1+cu126、NumPy 1.26.4、NVIDIA A10，FP16 AMP | [Africa Crop Type Mapping v1.0](../code/ghana_baseline/#数据和评估) |

Ghana 使用独立环境，见 [A10 依赖锁](../code/ghana_baseline/requirements-a10-lock.txt)和[安装与缓存步骤](../code/ghana_baseline/#linux-缓存与后台运行)。

V2 与 V2.1 的安装锁见 [V2 CUDA 依赖](requirements-oatf-v2-cu130.txt)，运行步骤见 [V2 README](../code/oatf_v2/README.md)。

PyTorch 版本后缀和 `torch.version.cuda` 表示该发行包的 CUDA 构建版本。`nvidia-smi` 的 `CUDA Version` 表示驱动可支持的版本上限。安装 cu130 应选用支持 CUDA 13.0 的 NVIDIA 驱动，CUDA 13.x 兼容性表列出的最低驱动分支为 580。以成功导入 PyTorch、实际运行 CUDA 张量和各实验显存预检为准。[PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/) · [NVIDIA CUDA 兼容性表](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

## PASTIS-R 训练环境

在 Linux x86-64 上从仓库根执行，先备好 Python 3.12.3。下面按原训练版本安装 PyTorch 和 NumPy，冻结本机的完整软件列表时可执行 `python -m pip freeze`。依赖锁仅列训练所需的直接依赖，具体 CUDA 库等由官方 wheel 的依赖解析安装。[cu130 wheel 索引](https://download.pytorch.org/whl/cu130/torch/) · [NumPy 2.4.6](https://pypi.org/project/numpy/2.4.6/)

```bash
python3.12 -m venv .venv-pastis-r
source .venv-pastis-r/bin/activate
python -m pip install -r environment/requirements-pastis-r-cu130.txt
python -m pip check
python -B environment/verify_env.py --profile pastis-r-cu130
```

环境检查通过后，进入对应的 `code/` 子目录运行其 README 中的预检与训练命令。输入目录需包含 `metadata.geojson`、`DATA_S2/`、`DATA_S1A/`、`DATA_S1D/`、`ANNOTATIONS/`。使用归档配置、训练集归一化和固定评估清单时，将数据路径设为本机解包位置。KD 的老师权重、配对报告和原配置须同时可读。Stage 4/5 的 batch 4 训练前应执行项目预检，确认显存余量达到 4 GiB 的运行要求。

## B0 光学基线环境

在 Linux x86-64 上准备 Python 3.11，在仓库根执行。先装匹配 CUDA 12.8 的 PyTorch，再装配套的 torch-scatter wheel。旧版 torchnet 与 Visdom 的安装需要下方钉住的 setuptools 和 wheel。[PyTorch 官方索引](https://download.pytorch.org/whl/cu128/torch/) · [PyG 配套 wheel](https://data.pyg.org/whl/torch-2.7.0+cu128.html)

```bash
python3.11 -m venv .venv-b0
source .venv-b0/bin/activate
python -m pip install setuptools==80.9.0 wheel==0.45.1
python -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.7.0+cu128'
python -m pip install --no-index --find-links 'https://data.pyg.org/whl/torch-2.7.0+cu128.html' \
  --only-binary=:all: --no-deps 'torch-scatter==2.1.2+pt27cu128'
python -m pip install --no-build-isolation -r code/b0_utae_s2/requirements-server.txt
python -m pip check
python -B environment/verify_env.py --profile b0-cu128
```

B0 的历史执行配置见 [B0 README](../code/b0_utae_s2/README.md) 和 [训练配置](../code/b0_utae_s2/training_config.json)。从 [原版 PASTIS 官方记录](https://zenodo.org/records/5012942) 获取栅格数据。

## 只核查结果或运行 CPU 测试

查看结果 JSON 与复算混淆矩阵只需 Python 标准库。若需导入 PASTIS-R 模型或运行其 CPU 测试，使用以下配套的 CPU 环境。它适合审阅模型结构与代码，不写入正式训练结果目录。

```bash
python3.12 -m venv .venv-pastis-r-cpu
source .venv-pastis-r-cpu/bin/activate
python -m pip install -r environment/requirements-pastis-r-cpu.txt
python -m pip check
python -B environment/verify_env.py --profile pastis-r-cpu
```

环境检查只执行一个小张量运算，B0 额外测试 `scatter_max`。可使用 `--profile inspect` 打印当前版本以定位兼容问题。库、驱动、GPU 和浮点精度设置的差别可能造成细小的数值差异，归档中的配置与分数用于核对原运行。
