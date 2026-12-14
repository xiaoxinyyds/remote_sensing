# OATF-Net V2 · PASTIS-R 五折对比

V2.1 正常观测五折使用独立的训练入口、配置和结果存档。 [V2.1 复现](project_v21/README.md) · [V2.1 双机队列与监控](ops/v21/) · [正式五折结果](../../results/formal_fivefold/oatf_v21/)

本目录提供当前三种方法的训练代码、统一划分、归一化、正常观测评估清单、早停、双机队列和进度推送。训练代码、数据协议和启动脚本的 SHA-256 见 [源码清单](ops/source-manifest.json)。OATF-Net V2 的三个模块及首版实现见 [模型设计](project_earlystop/DESIGN_OURS.md)。

| 方法 | 配置 | 正式折数 |
| --- | --- | ---: |
| OATF-Net V2 | [ours.json](project_earlystop/configs/ours.json) | 5 |
| MAESTRO，S1/S2 监督适配 | [maestro_lr1e4.json](project_earlystop/configs/maestro_lr1e4.json) | 5 |
| UTAE-SegMask，三路输入适配 | [utae_segmask.json](project_earlystop/configs/utae_segmask.json) | 5 |

AnySat 适配保留作归档，目前暂停。RSFF 适配在原图 batch 4 的显存验收未通过，留待单独复核。两者各自的配置和源码随目录保存。上表三种方法均已完成五折，见[逐折报告及汇总](../../results/formal_fivefold/oatf_v2/)。Ghana 另见[四作物基线](../ghana_baseline/)。Stage 4/5 的固定区域验证见[原结果表](../../results/README.md#stage-4-与-stage-5-固定单划分)。

## 1. 环境、数据与第三方源码

在有 Git 的 Linux x86-64 上使用 Python 3.12.3，训练版本为 PyTorch 2.12.1+cu130、NumPy 2.4.6。实际部署是 RTX 4080 SUPER，每卡可用 32,760 MiB，驱动 595.71.05。混合精度 FP16。安装及 CUDA 验证命令在仓库根执行。

~~~bash
python3.12 -m venv .venv-oatf-v2
source .venv-oatf-v2/bin/activate
python -m pip install -r environment/requirements-oatf-v2-cu130.txt
python -m pip check
python -B environment/verify_env.py --profile pastis-r-cu130
~~~

从 [Zenodo 5735646](https://zenodo.org/records/5735646) 下载并解包官方 PASTIS-R。把 `DATA` 指向同时含 `metadata.geojson`、`DATA_S2/`、`DATA_S1A/`、`DATA_S1D/`、`ANNOTATIONS/` 的目录。`metadata.geojson` 的 SHA-256 应为 `be94205b3bfbdb439b26fb2fd68705691fbfc308901807bf4474018eda0e0c748`。数据包从官方渠道获取，本仓库提供归一化和评估清单。 [数据协议](project_earlystop/configs/protocol_v1_1.json) · [来源与许可](THIRD_PARTY.md)

首次复现 UTAE-SegMask 或建立完整双机工作区时，从仓库根执行一次。脚本下载固定上游提交，应用适配改动并检查生成的文件 SHA-256。离线工作时可使用脚本帮助所列的本地上游输入选项。

~~~bash
python -B code/oatf_v2/ops/fetch_utae_segmask.py
~~~

## 2. 小批量检查与正式训练

用已有归一化，原图 128×128，S2 10 通道，S1A/S1D 各 3 通道，训练从随机权重开始。三种方法统一使用 `seed=1`、`batch_size=4`、Adam 和固定学习率。V2 与 UTAE-SegMask 使用 0.001。MAESTRO 修正版使用 0.0001，并从随机权重重新开始。每折至少 40 轮，连续 15 轮正常观测验证 mIoU 无严格提升则早停，最多 100 轮。同分保留较早的最佳权重。运行入口会预留 4 GiB 可用显存和 512 MiB CUDA 余量。

| 折 | 训练组 | 验证组 | 测试组 | 测试图块 |
| --- | --- | --- | --- | ---: |
| 1 | 1、2、3 | 4 | 5 | 496 |
| 2 | 2、3、4 | 5 | 1 | 487 |
| 3 | 3、4、5 | 1 | 2 | 494 |
| 4 | 4、5、1 | 2 | 3 | 474 |
| 5 | 5、1、2 | 3 | 4 | 482 |

下面以 V2 第 1 折为例。`DATA`、`RUNS` 应换成当前机器上的绝对路径。短测与正式训练使用不同目录。

~~~bash
DATA=/absolute/path/to/PASTIS-R
RUNS=/absolute/path/to/oatf-v2-runs
cd code/oatf_v2/project_earlystop
MODEL=ours
FOLD=1

python -B -u train_v2.py \
  --config "configs/$MODEL.json" --data-root "$DATA" --fold "$FOLD" \
  --run-dir "$RUNS/preflight/$MODEL/fold_$FOLD" \
  --epochs 1 --max-train-batches 4 --max-val-batches 2

python -B -u train_v2.py \
  --config "configs/$MODEL.json" --data-root "$DATA" --fold "$FOLD" \
  --run-dir "$RUNS/$MODEL/fold_$FOLD" \
  --resume auto --test-after-training
~~~

其它正式方法将 `MODEL` 改成 `maestro_lr1e4` 或 `utae_segmask`。跨折训练将 `FOLD` 设成 1–5。续训读取同一目录的 `last.pt`，最终测试读取 `best.pt`。`test_results.json` 应有 `formal_result=true`、正确的 `experiment_fold`、`scenarios.none.complete_coverage=true` 以及对应折的完整测试 ID 和混淆矩阵。`history.json` 和 `run_config.json` 用于核对最佳轮、末轮、早停原因、配置及运行环境。推断或短测的指标应保留其原用途。

## 3. 双机顺序队列与半小时推送

每台服务器设置独立的本地 `ROOT`，`SHARED` 指向两台服务器都能读写的同一个共享目录。该目录所在文件系统需支持同一挂载内的文件硬链接，用于原子发布新计划。每台从仓库根运行初始化。初始化复制与训练服务一致的早停项目、早停前的恢复参考、队列和推送入口。它会检查共享计划一致性并保留已有部署。 [15 折分配](ops/queue_plan.json) · [初始化脚本](ops/prepare_workspace.py)

~~~bash
ROOT=/absolute/path/to/local-oatf-v2
SHARED=/absolute/path/to/shared-oatf-v2
DATA=/absolute/path/to/PASTIS-R
PY=$(command -v python)
"$PY" -B code/oatf_v2/ops/prepare_workspace.py --root "$ROOT" --shared "$SHARED"
~~~

先在准备运行该方法的 GPU 上做上节原图短测，确认有优化更新、验证有有效像素、显存未触及保留线。由启动者为通过的三种方法写入共享验收标记，例如下面的 Python 命令。两机各自完成验证后再签发相应标记。第 1 折最终测试通过后自动解锁同方法第 2–5 折。

~~~bash
mkdir -p "$SHARED/adapters"
printf '{"status":"ready"}\n' > "$SHARED/adapters/ours.json.tmp"
mv "$SHARED/adapters/ours.json.tmp" "$SHARED/adapters/ours.json"
# 分别为通过验收的 maestro_lr1e4、utae_segmask 写入同样格式的标记。
~~~

两台各跑一个 supervisor。`HOST` 使用分配给本机的角色，取值为 `west_e` 或 `west_b`。

~~~bash
HOST=west_e
nohup "$PY" -B -u "$ROOT/queue_earlystop.py" \
  --root "$ROOT" --shared "$SHARED" --host "$HOST" --data-root "$DATA" \
  > "$ROOT/queue_earlystop.log" 2>&1 < /dev/null &
~~~

Server 酱在一个监督节点运行，读取两台共享镜像。`SENDKEY_FILE` 由使用者在仓库外创建，只允许当前用户读取。先将 `--loop` 换成 `--dry-run` 可预览消息，预览不会发送。正式推送每 1,800 秒一次，含每台的模型、折、阶段、当前轮/批及最佳验证 mIoU 与所在轮。使用同一个状态目录续推。

~~~bash
SENDKEY_FILE=/absolute/path/outside-the-repo/sendkey
chmod 600 "$SENDKEY_FILE"
nohup "$PY" -B -u "$ROOT/monitor_earlystop.py" --loop \
  --root "$SHARED/west_e" --peer-root "$SHARED/west_b" \
  --state-dir "$ROOT/monitor" --sendkey-file "$SENDKEY_FILE" \
  --label 西部E --peer-label 西部B \
  > "$ROOT/monitor.log" 2>&1 < /dev/null &
~~~

查看 `$ROOT/queue_state.json` 与 `$ROOT/runs/<model>/fold_N/queue_train.log`。断开 SSH 后服务器后台任务继续。恢复已退出的队列前，核对原 supervisor 及训练子进程状态，随后重复同一启动命令。测试文件、checkpoint 和完整日志从对应服务器目录导出。少量进度 JSON 由共享镜像转发。共享计划由 worker 在启动时读取。

### 恢复早停前的检查点

已有旧协议 `last.pt` 时，`--previous-project` 指向包含原项目源码及旧配置的 `$ROOT/project`。初始化已生成该树。它用于验证旧配置和代码指纹，只有早停规则与两个实现文件的已知改动会被接纳。早停的边界、旧权重恢复和完成判定可在仓库根用标准库测试。

~~~bash
python -B code/oatf_v2/ops/test_early_stop.py
~~~

[迁移前核验](ops/verify_early_stop_upgrade.py) 和 [一次性切换工具](ops/switch_early_stop.py) 对应曾由旧 supervisor 管理的运行，用于复核已经执行的早停切换。全新安装直接使用 `queue_earlystop.py`。

### MAESTRO 配方修正

旧 `maestro.json` 仍可追溯，使用 Adam 0.001 直接从随机权重训练。旧第 1 折有完整的独立测试产物，旧第 2 折观察到持续背景预测。当前队列使用新的 `maestro_lr1e4` 标识。旧配置记录与修正版使用独立的运行目录和完成标记。两者之间保留同一网络、批量、划分、混合精度和早停规则。

### MAESTRO 小块并行短测

正式配置仍为 `tile_batch=1`。隔离空闲的 GPU 后，可以用 [短测入口](ops/benchmark.py) 比较 1、2、4。它固定训练 batch 为 4，并用相同原图图块比较前反向和验证速度、显存峰值、同一初始权重下的数值差异。测试先读数据再计时。

~~~bash
python -B code/oatf_v2/ops/benchmark.py \
  --project "$(pwd)/code/oatf_v2/project_earlystop" --data-root "$DATA" \
  --method maestro --tiles 1 2 4 --reserve-mib 4096
~~~
