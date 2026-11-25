# B1 · 三模态后期融合

从本目录执行命令。将 `/path/to/PASTIS-R` 换成解压后的数据目录。先安装与本机兼容的 PyTorch，再安装本目录的依赖。评估存档结果时可直接阅读相应的 `test_results.json` 和混淆矩阵。

```bash
python -m pip install -r requirements-data-lock.txt
python train_b1.py --config configs/b1_late_fusion.json --data-root /path/to/PASTIS-R --fold 1 --run-dir ./reproduction/fold_1 --device cuda --test-after-training
```

五折的样本编号与训练组归一化文件位于 `outputs/protocol_v1_1/`。`configs/b1_late_fusion.json` 保留归档设置。
