# B1 · 三模态后期融合

从本目录执行命令。将 `/path/to/PASTIS-R` 换成解压后的数据目录。先安装与本机兼容的 PyTorch，再安装本目录的依赖。评估存档结果时可直接阅读相应的 `test_results.json` 和混淆矩阵。

```bash
python -m pip install -r requirements-data-lock.txt
python train_b1.py --config configs/b1_late_fusion.json --data-root /path/to/PASTIS-R --fold 1 --run-dir ./reproduction/fold_1 --device cuda --test-after-training
```

五折的样本编号与训练组归一化文件位于 `outputs/protocol_v1_1/`。`configs/b1_late_fusion.json` 保留归档设置。

## 本地验证与五折队列

在本目录运行以下命令即可执行单元测试和合成数据冒烟测试，无需下载 PASTIS-R。

```bash
python -m unittest discover -s tests
python tools/verify_b1.py --device cpu
```

Linux GPU 服务器可按下列顺序验证环境、检测最长序列和真实批次的显存占用，再启动五折串行队列。预检生成的两份报告保存在 `outputs/b1_preflight/`。更换显卡、配置或模型源码后，请重新运行预检。

```bash
bash server/setup.sh
bash server/preflight.sh /path/to/PASTIS-R 1
.venv/bin/python server/run_folds.py --data-root /path/to/PASTIS-R --result-root /path/to/results/b1_late
```

如需队列通知，可先运行 `python server/configure_serverchan.py` 并按提示输入个人 SendKey。凭据仅保存在本机的 `server/secrets/`，请勿提交。
