#!/usr/bin/env bash
set -euo pipefail
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT"
SUITE=""; DATA=""; RESULTS=""; BATCH=4; FOLDS=(1 2 3 4 5)
while [[ $# -gt 0 ]]; do
  case "$1" in
    --suite) SUITE="${2:?missing suite}"; shift 2;;
    --data-root) DATA="${2:?missing data root}"; shift 2;;
    --result-root) RESULTS="${2:?missing result root}"; shift 2;;
    --batch-size) BATCH="${2:?missing batch size}"; shift 2;;
    --folds)
      shift; FOLDS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do FOLDS+=("$1"); shift; done;;
    *) printf 'Unknown argument: %s\n' "$1"; exit 2;;
  esac
done
case "$SUITE" in m2_pair|m3_pair|m2_main|m3_main|m2_full) ;; *) echo '请选择 --suite m2_pair 或 m3_pair（也支持m2_main/m3_main/m2_full）'; exit 2;; esac
case "$BATCH" in 4|6|8) ;; *) echo 'batch只支持4/6/8'; exit 2;; esac
[[ -n "$DATA" && -d "$DATA" ]] || { echo '请用 --data-root 指向已经准备好的PASTIS-R目录'; exit 2; }
[[ ${#FOLDS[@]} -gt 0 ]] || { echo '至少指定一折'; exit 2; }
for f in "${FOLDS[@]}"; do [[ "$f" =~ ^[1-5]$ ]] || { echo 'fold只能1到5'; exit 2; }; done
PYTHON="${PYTHON:-$PROJECT/.venv/bin/python}"
[[ -x "$PYTHON" ]] || { echo '先执行 bash server/setup.sh'; exit 1; }
RESULTS="${RESULTS:-$PROJECT/outputs/server_results_b$BATCH}"
RESULTS="$("$PYTHON" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "$RESULTS")"
DATA="$("$PYTHON" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "$DATA")"
QUEUE_DIR="$RESULTS/queue/$SUITE"
mkdir -p "$QUEUE_DIR"
set +e
"$PYTHON" server/control.py is-running --queue-dir "$QUEUE_DIR"
RUNNING_STATUS=$?
set -e
if [[ "$RUNNING_STATUS" == 0 ]]; then echo '这个队列已经在运行'; exit 0; fi
if [[ "$RUNNING_STATUS" != 1 ]]; then echo '队列PID核对失败，请先检查，不覆盖旧PID文件。'; exit 1; fi
"$PYTHON" tools/check_dataset.py --data-root "$DATA" --output "$QUEUE_DIR/dataset_check.json"
"$PYTHON" tools/check_preflight.py --suite "$SUITE" --batch-size "$BATCH"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}" PYTHONUNBUFFERED=1
nohup "$PYTHON" -B -u "$PROJECT/server/run_queue.py" --suite "$SUITE" --data-root "$DATA" --result-root "$RESULTS" --batch-size "$BATCH" --folds "${FOLDS[@]}" --device cuda --resume >>"$QUEUE_DIR/launcher.log" 2>&1 &
QUEUE_PID=$!
printf '%s\n' "$QUEUE_PID" > "$QUEUE_DIR/queue.pid"
sleep 1
if ! kill -0 "$QUEUE_PID" 2>/dev/null; then tail -n 30 "$QUEUE_DIR/launcher.log"; exit 1; fi
printf '已启动 %s，PID=%s。关闭SSH窗口不影响训练。\n' "$SUITE" "$QUEUE_PID"
printf '查看：%q %q status --queue-dir %q\n' "$PYTHON" "$PROJECT/server/control.py" "$QUEUE_DIR"
printf '日志：tail -f %q\n' "$QUEUE_DIR/launcher.log"
