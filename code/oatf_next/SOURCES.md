# Ghana 与 SICKLE 训练源码版本

三个版本各自对应正式结果报告中的 `config.code_sha256`。从本仓库根目录执行以下命令。准备源码只需要 Python 3.11 和 Git，训练环境见[实验说明](README.md)。

## 恢复与校验

```bash
# 在当前仓库中补齐 SICKLE 依赖，再离线复核
python code/oatf_next/restore_sources.py
python code/oatf_next/restore_sources.py --check

# 导出三个独立目录，命令中的 ../runs-src 可替换为其他位置
python code/oatf_next/restore_sources.py --version sickle --output ../runs-src/sickle
python code/oatf_next/restore_sources.py --version ghana --output ../runs-src/ghana
python code/oatf_next/restore_sources.py --version ghana-rsff --output ../runs-src/ghana-rsff
python code/oatf_next/restore_sources.py --version ghana-rsff --output ../runs-src/ghana-rsff --check
```

导出可直接运行。输出目录应在 `code/oatf_next` 之外，使用新目录或空目录。每次导出都会核对训练源码，成功时打印版本、SHA-256 和位置。原地恢复只补齐 SICKLE 缺失的 UTAE-SegMask 文件，遇到同名冲突会停止。运行训练时进入对应的目录，再执行其中的 `train.py` 或 `plan.py`。不同实验使用独立的输出路径。

## 与运行记录对应

| 版本 | 正式实验 | 训练源码 SHA-256 |
|---|---|---|
| `sickle` | SICKLE 全部五种方法，包含稀疏标签损失和 S2 的 B2 波段质量筛选 | `da2f14a1abbd7fa73e4f6a02442e7cadadb6a299ab044a2935157509b36dec4c` |
| `ghana` | Ghana 的 OATF-Net V2.1、UTAE-SegMask、MAESTRO 和 AnySat Base | `ebf4d6fa45abfa29a05e20dea8a9ce446814656b548ecd3806ae48686b68868f` |
| `ghana-rsff` | Ghana 的 RSFF 恢复训练版本，注意力分数使用 FP32 | `a89b52b033ce90ab830dfd355ce85a3b78584bb8e34be81510c8ca59584531ac` |

Ghana RSFF 在第 4 轮第 500 步保存的原版断点上迁移了配置，随后用修复版续训。表格记录的是该次续训结果。用 `ghana-rsff` 从头训练会改变初始阶段的数值路径。历史断点和原始影像保留在项目存储中。

指纹覆盖 `train.py`、`protocol.py` 和 `adapters`、`core`、`ghana_baseline`、`vendor`、`sickle` 中的 Python 源文件，各目录按 Linux 路径顺序计算。保留仓库的原始换行符。复核时使用 `--check` 可避免 Windows 路径排序规则影响历史 Ghana 指纹。PASTIS-R、辅助文档和数据文件有各自的来源记录，不计入这三个训练指纹。

## 上游依赖

仓库保留了 [PointRend 适配代码](vendor/utae_segmask/mask2former/point_ops.py)。脚本按 [V2 依赖清单](../oatf_v2/ops/fetch_utae_segmask.py) 从 [extended-pastis-r 固定提交](https://github.com/was-xy/extended-pastis-r/tree/15c38c9ae5b9433423f4de53f9b358378b01f36c) 并行读取其余九份 UTAE-SegMask 源码。首次在线恢复只下载这九个文件，网络出错时轮换 GitHub Raw 和 Contents API，每个文件最多尝试四次。脚本应用 V2 补丁后逐个校验 SHA-256，再在临时目录应用[版本补丁](source_versions/)，最终核对目标版本的训练指纹。即使本轮只跑其他模型，也应补齐这些文件以匹配原指纹。

首次恢复默认读取 GitHub。已补齐的源码可直接用于后续离线导出。首次在离线环境恢复时，任选以下一种输入，和上面的导出选项配合使用。

- `--upstream /path/to/extended-pastis-r` 读取包含该提交的上游 Git 克隆。
- `--v2-vendor /path/to/project_earlystop/vendor/utae_segmask` 读取已经用 V2 脚本复原的依赖，逐个校验 SHA-256。

若浏览器或 Python 无法下载单个文件，但 Git 能访问 GitHub，可在仓库旁边新建一个目录，浅拉取固定提交，再从该目录恢复。

```bash
git init ../utae-source
git -C ../utae-source remote add origin https://github.com/was-xy/extended-pastis-r.git
git -C ../utae-source -c http.sslVerify=true fetch --no-tags --depth=1 --filter=blob:limit=100k origin 15c38c9ae5b9433423f4de53f9b358378b01f36c
python code/oatf_next/restore_sources.py --upstream ../utae-source
```
