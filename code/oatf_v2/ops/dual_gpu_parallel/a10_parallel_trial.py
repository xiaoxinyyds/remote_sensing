"""Run one isolated SegMask smoke companion while the current A10 fold continues."""

from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import time


ROOT = Path("/home/ecs-user/oatf_v2_a10_20261201")
MODEL = "utae_segmask"
FORMAL_FOLD = 3
COMPANION_FOLD = 4
RESERVE_MIB = 4096
TRAIN_BATCHES = 160
VALIDATION_BATCHES = 24
STOP = False


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    if path.exists():
        return json.loads(path.read_text())
    return {}


def write(path, value):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(temp, path)


def epoch_time(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def capture(progress_path, events):
    progress = read(progress_path)
    stamp = progress.get("updated_at_utc")
    if stamp and (not events or events[-1]["updated_at_utc"] != stamp):
        events.append({name: progress.get(name) for name in
                       ("phase", "epoch", "batch", "total_batches", "updated_at_utc",
                        "best_epoch", "best_val_score", "elapsed_seconds")})
    return progress


def gpu_state():
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"],
        timeout=5, text=True)
    return tuple(int(value) for value in raw.strip().split(","))


def solo_baseline(log):
    method = re.compile(r"^\[([^\]]+)\] train epoch=(\d+)/\d+ batch=(\d+)/\d+ ")
    prior = None
    windows = []
    for line in log.read_text(errors="replace").splitlines():
        if found := method.match(line):
            sample = (epoch_time(found[1]), int(found[2]), int(found[3]))
            if prior:
                dt = sample[0] - prior[0]
                batches = sample[2] - prior[2]
                if sample[1] == prior[1] and 20 <= dt <= 60 and batches > 0 and prior[2] >= 30:
                    windows.append({"epoch": sample[1], "first_batch": prior[2],
                                    "last_batch": sample[2], "seconds": dt, "batches": batches})
            prior = sample
    return windows[-15:]


def interpolate(events, timestamp):
    for left, right in zip(events, events[1:]):
        if left[0] <= timestamp <= right[0]:
            portion = (timestamp - left[0]) / (right[0] - left[0])
            return left[1] + portion * (right[1] - left[1])
    raise ValueError("Timestamp is outside the known training progress window")


def overlap_metrics(result):
    solo = result["solo_windows"]
    gpu = result["gpu_samples"]
    answer = {}
    if gpu:
        answer.update(minimum_free_mib=min(s["free_mib"] for s in gpu),
                      median_gpu_util_pct=statistics.median(s["gpu_util_pct"] for s in gpu))
    if solo:
        base = sum(s["batches"] for s in solo) / sum(s["seconds"] for s in solo)
        answer["solo_formal_batch_per_second"] = base
    formal_epoch = result["formal_epoch_at_launch"]
    formal = [(epoch_time(e["updated_at_utc"]), e["batch"]) for e in result["formal_progress"]
              if e["phase"] == "train" and e["epoch"] == formal_epoch and isinstance(e["batch"], int)]
    companion = [(epoch_time(e["updated_at_utc"]), e["batch"]) for e in result["companion_progress"]
                 if e["phase"] == "train" and e["epoch"] == 1 and isinstance(e["batch"], int)]
    if len(formal) < 2 or len(companion) < 2:
        return answer
    start = max(formal[0][0], companion[0][0] + 5)
    end = min(formal[-1][0], companion[-1][0])
    if end <= start:
        return answer
    elapsed = end - start
    formal_rate = (interpolate(formal, end) - interpolate(formal, start)) / elapsed
    companion_rate = (interpolate(companion, end) - interpolate(companion, start)) / elapsed
    total = formal_rate + companion_rate
    answer.update(overlap_training_span_seconds=elapsed,
                  overlap_window_start_utc=datetime.fromtimestamp(start, timezone.utc).isoformat(),
                  overlap_window_end_utc=datetime.fromtimestamp(end, timezone.utc).isoformat(),
                  overlap_formal_batch_per_second=formal_rate,
                  overlap_companion_batch_per_second=companion_rate,
                  overlap_aggregate_batch_per_second=total)
    if solo:
        answer.update(estimated_training_speedup=total / base,
                      formal_rate_relative_to_solo=formal_rate / base)
    return answer


def stop(*_):
    global STOP
    STOP = True


def require_ownership():
    queue = read(ROOT / "queue_state.json")
    current = queue.get("current") or {}
    if current.get("id") != f"{MODEL}-f{FORMAL_FOLD}" or current.get("status") != "running":
        raise RuntimeError("Expected formal SegMask fold 3 is not currently training")
    peer = next(j for j in queue["jobs"] if j["id"] == f"{MODEL}-f{COMPANION_FOLD}")
    dispatched = {j["id"] for j in read(ROOT / "dispatch_authorized.json")["jobs"]}
    if (peer["status"] != "queued" or peer["id"] not in dispatched
            or (ROOT / "runs" / MODEL / f"fold_{COMPANION_FOLD}").exists()):
        raise RuntimeError("Companion fold does not meet the unstarted dispatch checks")
    return current["worker_pid"]


def run():
    model_dir = ROOT / "smoke" / "parallel_20261201_0931" / MODEL / f"fold_{COMPANION_FOLD}"
    model_dir.mkdir(parents=True, exist_ok=False)
    official = ROOT / "runs" / MODEL / f"fold_{FORMAL_FOLD}"
    sidecar = ROOT / "parallel_trial.json"
    report = model_dir / "benchmark.json"
    result = {"status": "running", "kind": "smoke_benchmark", "model": MODEL,
              "fold": COMPANION_FOLD, "formal_fold": FORMAL_FOLD,
              "phase": "waiting_for_train_window",
              "progress_path": str(model_dir / "progress.json"),
              "detail_path": str(report), "created_at_utc": now(),
              "instrumentation": "Shared observables, not a same-fold solo repeat",
              "training_batch_cap": TRAIN_BATCHES, "validation_batch_cap": VALIDATION_BATCHES,
              "reserve_mib": RESERVE_MIB,
              "gpu_samples": [], "solo_windows": [], "formal_progress": [], "companion_progress": [],
              "formal_epoch_at_launch": None, "metrics": {}}

    def publish():
        result["updated_at_utc"] = now()
        result["metrics"] = overlap_metrics(result)
        write(report, result)
        public = {k: v for k, v in result.items() if k not in
                  {"gpu_samples", "solo_windows", "formal_progress", "companion_progress", "smoke_history"}}
        write(sidecar, public)

    worker = None
    try:
        official_pid = require_ownership()
        result["formal_worker_pid"] = official_pid
        publish()
        deadline = time.monotonic() + 205
        while not STOP:
            progress = read(official / "progress.json")
            if progress.get("phase") == "train" and 40 <= (progress.get("batch") or 0) <= 125:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("No stable early training window before the test deadline")
            time.sleep(2)
        if STOP:
            raise RuntimeError("Benchmark stopped before launch")
        if official_pid != require_ownership():
            raise RuntimeError("Formal worker changed")
        result.update(solo_windows=solo_baseline(official / "queue_train.log"),
                      formal_epoch_at_launch=progress["epoch"], phase="launching")
        free, _, _ = gpu_state()
        if free < 12000:
            raise RuntimeError(f"Insufficient prelaunch headroom: {free} MiB")
        capture(official / "progress.json", result["formal_progress"])
        publish()
        args = [str(ROOT / ".venv" / "bin" / "python"), "-B", "-u", "train_v2.py",
                "--config", f"configs/{MODEL}.json", "--data-root", "/data/PASTIS-R",
                "--run-dir", str(model_dir), "--fold", str(COMPANION_FOLD),
                "--epochs", "1", "--max-train-batches", str(TRAIN_BATCHES),
                "--max-val-batches", str(VALIDATION_BATCHES), "--progress-seconds", "5"]
        with (model_dir / "benchmark.log").open("ab") as log:
            worker = subprocess.Popen(args, cwd=ROOT / "project_earlystop",
                                      stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                      env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
        result.update(worker_pid=worker.pid, launch_at_utc=now(), phase="training")
        publish()
        deadline = time.monotonic() + 445
        next_publish = time.monotonic()
        low_count = 0
        while worker.poll() is None:
            free, used, util = gpu_state()
            formal = capture(official / "progress.json", result["formal_progress"])
            companion = capture(model_dir / "progress.json", result["companion_progress"])
            result["gpu_samples"].append({"at_utc": now(), "free_mib": free, "used_mib": used,
                                         "gpu_util_pct": util, "formal_phase": formal.get("phase"),
                                         "companion_phase": companion.get("phase")})
            low_count = low_count + 1 if free < RESERVE_MIB else 0
            if STOP or low_count >= 2 or time.monotonic() >= deadline:
                reason = "stopped" if STOP else "low_gpu_memory" if low_count >= 2 else "trial_timeout"
                raise RuntimeError(reason)
            if require_ownership() != official_pid:
                raise RuntimeError("Formal worker changed during the benchmark")
            if formal and time.time() - epoch_time(formal["updated_at_utc"]) > 120:
                raise RuntimeError("Formal progress became stale during the benchmark")
            result["phase"] = companion.get("phase", "launching")
            if time.monotonic() >= next_publish:
                publish()
                next_publish = time.monotonic() + 5
            time.sleep(1.5)
        capture(official / "progress.json", result["formal_progress"])
        capture(model_dir / "progress.json", result["companion_progress"])
        history = json.loads((model_dir / "history.json").read_text()) if (model_dir / "history.json").exists() else []
        result.update(exit_code=worker.returncode, finished_at_utc=now())
        if worker.returncode or not history or not history[0].get("smoke_run"):
            raise RuntimeError(f"Companion exited {worker.returncode} without accepted smoke history")
        result.update(status="complete", phase="complete", smoke_history=history)
    except (RuntimeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        result.update(status="failed", phase="failed", reason=str(exc), finished_at_utc=now())
        if worker and worker.poll() is None:
            os.killpg(worker.pid, signal.SIGTERM)
            try:
                worker.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(worker.pid, signal.SIGKILL)
                worker.wait()
    finally:
        publish()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with (ROOT / "a10_parallel_trial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
