# Stage 4 与 Stage 5 · 固定划分实验

`configs/pilot_plan.json` 列出 M2 的 8 个实验和 M3 的 9 个实验。训练使用组 1、2、3、5，验证使用组 4。`assets/pilot/` 保存样本编号、训练组归一化和验证清单。

```bash
python -m pip install -r requirements.txt
python train_pilot.py --config configs/pilot/m2_00_teacher_clean.json --data-root /path/to/PASTIS-R --run-dir ./reproduction/m2_00_teacher_clean/fold_1 --device cuda
python train_pilot.py --config configs/pilot/m3_07_s2_s1a_s1d.json --data-root /path/to/PASTIS-R --run-dir ./reproduction/m3_07_s2_s1a_s1d/fold_1 --device cuda
```

先完成 `m2_00_teacher_clean`，再运行启用知识蒸馏的 `m2_06_gap_gate_kd` 和 `m2_07_simple_gate_kd`。两份配置均需 `best.pt` 和同目录的 `validation_results.json`。如本机路径不同，请复制学生配置，将副本中的 `distillation.teacher_checkpoint` 改为该老师权重的绝对路径，再用副本启动新复现实验。原 `configs/pilot/` 对应归档身份。

使用 `python tools/prepare_pilot.py --data-root /path/to/PASTIS-R` 可以核对或生成固定划分文件。各场景结果取最佳轮权重。
