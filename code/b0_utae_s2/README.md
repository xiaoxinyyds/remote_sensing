# B0 · U-TAE 光学复现

对应原始 PASTIS v1.0 的 Sentinel-2 语义分割复现。`training_config.json` 记录五折设置。`code/utae-paps` 来自上游提交 `987874e27a98bb399277f2d55eb010744d26f881`，上游许可随源码保留。

```bash
python scripts/run_fold.py --fold 1 --dataset_folder /path/to/PASTIS --res_dir ./reproduction
```

折号取 1–5。先激活装有 `requirements-server.txt` 中依赖的 Python 环境，并按本机 CUDA 版本安装兼容的 PyTorch 与 torch-scatter。原环境的安装顺序见 `setup_server.sh`。原始数据集 DOI 为 `10.5281/zenodo.5012942`。
