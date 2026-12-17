# 从 SICKLE ZIP 复现训练缓存

在 [SICKLE 作者页面](https://github.com/Depanshu-Sani/SICKLE#sickle-dataset-download)申请数据。以下命令在 `code/oatf_next` 下执行，要求 Python 3.11、NumPy 1.26.4、PyTorch 和 rasterio 1.4.4。转换可用 CPU。请将三个示例路径换为本机仓库外的位置，索引目录须为空或尚未创建，缓存目录须尚未创建。

```bash
python -m pip install -r requirements.txt "numpy==1.26.4" "rasterio==1.4.4"
ZIP="$HOME/private/sickle_dataset.zip"
INDEX="$HOME/private/sickle-index"
CACHE="$HOME/private/sickle-s1s2"

python zip_tools/index_zip.py --zip "$ZIP" --work "$INDEX"
python zip_tools/convert.py --zip "$ZIP" --work "$INDEX" --probe
python zip_tools/convert.py --zip "$ZIP" --work "$INDEX" --out "$CACHE" --workers 2
python -m sickle.prepare --out "$CACHE" --check
```

索引脚本检查实验使用的 ZIP、样本表和索引的 SHA-256，流式读取 ZIP64 目录，无需解压全部影像。索引目录含授权数据中的表格，请勿提交或分享。原包或版本不一致时，可按[常规转换流程](../sickle/README.md)准备独立缓存，不能假定其可续训本次实验的断点。

`--probe` 只在内存中解码训练集和验证集各一个样本，核对归档摘要。完整转换默认单进程，可用 `--workers` 调节。共保留 1,937 个训练样本和 227 个验证样本，排除 206 条缺少公开真值的测试记录。S1 用 VV，S2 用 B2 过滤零值占比达到 25% 的帧。转换器复用项目的数据读取和缓存代码，保留 ZIP 来源与地块一致性统计。写入完成后会校验所有图块和原实验清单。用 `python plan.py --dataset sickle --sickle-root "$CACHE"` 预览任务。

原实验 `manifest.json` 的 SHA-256 为 `f855a7f02b5bf3aa2f4d58f0867140f392b4460436d0f83606cca8d90b1d0f7d`。该值覆盖来源信息与文件换行格式。转换器统一使用原清单的 CRLF，以便在不同操作系统上核对。
