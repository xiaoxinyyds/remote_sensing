# M2 与 M3 · 旧方案第一折

对应旧 M2 普通分配对照和旧 M3 共享雷达对照，保留实际训练源码、运行配置、分折归一化和第一折缺测清单。

```bash
python -m pip install -r requirements.txt
python train.py --config configs/m2_features.json --data-root /path/to/PASTIS-R --fold 1 --run-dir ./reproduction/m2_features/fold_1 --device cuda --test-after-training
python train.py --config configs/m3_shared.json --data-root /path/to/PASTIS-R --fold 1 --run-dir ./reproduction/m3_shared/fold_1 --device cuda --test-after-training
```

`configs/protocol_v1_1.json` 对应旧第一折的三组训练、一组验证、一组测试。
