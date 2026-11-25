# Stage 1 · 数据接口与缺测生成器

这里保存缺测生成器、协议和测试。生成器为各样本确定移除哪些时相，生成可重用的 JSON 清单。此阶段的产物供后续鲁棒性实验使用。

```bash
python -m pip install -r requirements-data-lock.txt
python tools/build_missing_manifests.py --root /path/to/PASTIS-R
```

可用 `--folds`、`--splits`、`--scenarios` 和 `--seed` 重建指定场景。对应模型实际使用的固定清单可在 `../m2_m3_legacy/assets/` 和 `../m2_m3_pilot/assets/` 复核。
