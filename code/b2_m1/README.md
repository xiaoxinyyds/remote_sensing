# B2 与 M1 · 跨模态融合和连续时间对齐

B2 和 M1 的已归档训练源码、配置、测试与协议文件经逐文件比对相同，因此共用本目录。B2 使用 `b2_full_candidate.json`，M1 使用 `m1_full_candidate.json`。

从本目录执行命令。将 `/path/to/PASTIS-R` 换成解压后的数据目录。先安装与本机兼容的 PyTorch，再安装本目录的依赖。评估存档结果时可直接阅读相应的 `test_results.json` 和混淆矩阵。

```bash
python -m pip install -r requirements-data-lock.txt
python train_experiment.py --config configs/b2_full_candidate.json --data-root /path/to/PASTIS-R --fold 1 --run-dir ./reproduction/B2/fold_1 --device cuda --test-after-training
python train_experiment.py --config configs/m1_full_candidate.json --data-root /path/to/PASTIS-R --fold 1 --run-dir ./reproduction/M1/fold_1 --device cuda --test-after-training
```

将折号与结果目录依次改为 1–5 可复现完整五折。

## 本地验证与五折队列

以下命令使用合成数据验证两个模型，开发阶段的固定批次实验可通过 `python train_prototype.py --help` 查看参数。

```bash
python -m unittest discover -s tests
python tools/verify_prototype.py --device cpu
```

在 Linux GPU 服务器上，将本目录的 Python 环境建在 `.venv/` 并安装上述依赖。可先运行容量测试，再按模型启动五折串行队列。把 `--variant b2` 替换为 `--variant m1` 可切换到 M1。

```bash
.venv/bin/python tools/run_capacity_suite.py --data-root /path/to/PASTIS-R
.venv/bin/python server/run_folds.py --variant b2 --data-root /path/to/PASTIS-R --result-root /path/to/results/oatf_b2_m1
```

如需队列通知，可先运行 `python server/configure_serverchan.py` 并按提示输入个人 SendKey。凭据仅保存在本机的 `server/secrets/`，请勿提交。
