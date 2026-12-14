# V2.1 单机测速与分机训练

[训练环境和模型配置](../../project_v21/README.md) · [五折结果](../../../../results/formal_fivefold/oatf_v21/)

在已准备好 PASTIS-R 的 Linux 单卡主机上激活训练环境，从仓库根目录执行。每台主机使用各自的运行根目录。首次部署时建立项目链接，之后复用同一运行目录即可。

```bash
OPS="$PWD/code/oatf_v2/ops/v21"
DATA=/data/PASTIS-R
RUN=/data/runs/oatf-v21
mkdir -p "$RUN"
ln -s "$PWD/code/oatf_v2/project_v21" "$RUN/project_v21"
python "$OPS/benchmark_v21.py" --root "$RUN" --python "$(command -v python)" --data-root "$DATA"
```

查看 `$RUN/benchmark/decision.json`。队列需要同一张 GPU 的完整测速记录，且单折试运行通过。下例在第一台主机训练第 1、3、5 折，能否同时训练两折取决于实测加速和显存余量。

```bash
python "$OPS/v21_supervisor.py" --root "$RUN" --python "$(command -v python)" \
  --data-root "$DATA" --host west_c --folds 1 3 5
```

第二台主机单独测速后使用 `--host west_b --folds 2 4`，按单折顺序执行。只有一台主机时可使用 `--host west_c --folds 1 2 3 4 5`。训练输出在 `$RUN/runs/`。重复启动前请检查已有进程，续训沿用相同路径和分工。

## 可选监控

在另一个终端设置相同的 `OPS` 与 `RUN`。以下命令只在本地预览消息。实际启用半小时推送时，将 `--dry-run` 换为 `--loop --sendkey-file /absolute/path/to/sendkey`。凭据保存在仓库外，文件权限设为 600。每台主机使用自己的标识和折号。

```bash
python "$OPS/v21_monitor.py" --root "$RUN" --host-label west_c --folds 1 3 5 --dry-run
```

`west_b_cache_guard.py` 是为受限容器准备的可选文件缓存管理工具。它依赖 Linux cgroup v1 的内存统计、32 至 128 GiB 的容器内存上限和实体 `PASTIS-R` 数组目录。仅在匹配的环境下按需启动，指定 `--root "$RUN" --data-root "$DATA" --queue-pid <west_b 队列进程号>`。该进程会在对应队列退出时结束。
