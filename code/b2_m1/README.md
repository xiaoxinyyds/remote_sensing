# B2 与 M1 · 跨模态融合和连续时间对齐

B2 和 M1 的已归档训练源码、配置、测试与协议文件经逐文件比对相同，因此共用本目录。B2 使用 `b2_full_candidate.json`，M1 使用 `m1_full_candidate.json`。

从本目录执行命令。将 `/path/to/PASTIS-R` 换成解压后的数据目录。先安装与本机兼容的 PyTorch，再安装本目录的依赖。评估存档结果时可直接阅读相应的 `test_results.json` 和混淆矩阵。

```bash
python -m pip install -r requirements-data-lock.txt
python train_experiment.py --config configs/b2_full_candidate.json --data-root /path/to/PASTIS-R --fold 1 --run-dir ./reproduction/B2/fold_1 --device cuda --test-after-training
python train_experiment.py --config configs/m1_full_candidate.json --data-root /path/to/PASTIS-R --fold 1 --run-dir ./reproduction/M1/fold_1 --device cuda --test-after-training
```

将折号与结果目录依次改为 1–5 可复现完整五折。
