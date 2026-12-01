"""Bounded second-job trial on West B; the existing formal worker stays in place."""
from collections import deque
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
from statistics import median
import subprocess
import sys
import time


ROOT = Path("/root/autodl-tmp/oatf_v2_pastis_r_20261129")
SHARED = Path("/autodl-fs/data/oatf_v2_pastis_r_20261129")
DATA = Path("/root/autodl-tmp/remote_sensing/datasets/PASTIS-R")
FORMAL_DIR = ROOT / "runs" / "maestro_lr1e4" / "fold_1"
COMPANION = ROOT / "dual_gpu_trials" / "20261201_west_b_ours_fold3"
SIDECAR = SHARED / "west_b" / "parallel_trial.json"
MODEL, FOLD = "ours", 3
RESERVE_MIB = 4096


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish(path, record):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")
    os.replace(tmp, path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def gpu_sample():
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total,memory.free,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=5
    ).strip()
    total, free, used, busy = map(int, result.split(","))
    return {"timestamp": time.time(), "total_mib": total, "free_mib": free, "used_mib": used, "busy_pct": busy}


def gpu_pids():
    result = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True, timeout=5
    )
    return [int(x.strip()) for x in result.splitlines() if x.strip()]


def points(path, phase):
    regex = re.compile(r"^\[(.+)\] (train|val) epoch=(\d+)/\d+ batch=(\d+)/\d+")
    with path.open(encoding="utf-8", errors="replace") as stream:
        tail = deque(stream, maxlen=700)
    found = []
    for line in tail:
        match = regex.match(line)
        if match and match[2] == phase:
            stamp = datetime.fromisoformat(match[1]).timestamp()
            found.append((stamp, int(match[3]), int(match[4])))
    return found


def rate(values):
    pair = [(a, b) for a, b in zip(values, values[1:])
            if a[1] == b[1] and b[2] > a[2] and b[0] > a[0]]
    seconds = sum(b[0] - a[0] for a, b in pair)
    steps = sum(b[2] - a[2] for a, b in pair)
    return {"seconds": seconds, "batches": steps, "batches_per_second": steps / seconds if seconds else None,
            "first_at_utc": datetime.fromtimestamp(pair[0][0][0], timezone.utc).isoformat() if pair else None,
            "last_at_utc": datetime.fromtimestamp(pair[-1][1][0], timezone.utc).isoformat() if pair else None}


def signals(proc):
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)


def main():
    queue_path = ROOT / "queue_state.json"
    queue = read(queue_path)
    assert queue["current"]["id"] == "maestro_lr1e4-f1"
    assert any(j["id"] == "ours-f3" and j["status"] == "queued" for j in queue["jobs"])
    assert (SHARED / "completed_fold_1" / MODEL).is_file()
    assert not (ROOT / "runs" / MODEL / "fold_3").exists()
    running = gpu_pids()
    assert len(running) == 1
    formal_pid = running[0]
    assert os.fsencode(str(FORMAL_DIR)) in Path(f"/proc/{formal_pid}/cmdline").read_bytes().split(b"\0")
    current = read(FORMAL_DIR / "progress.json")
    assert current["phase"] == "train"
    assert current["total_batches"] - current["batch"] >= 150
    before = time.time()
    formal_log = FORMAL_DIR / "queue_train.log"
    baseline_points = [p for p in points(formal_log, "train") if before - 600 <= p[0] < before]
    baseline = rate(baseline_points)
    assert baseline["seconds"] >= 90
    prior = gpu_sample()
    assert prior["free_mib"] >= 20 * 1024
    COMPANION.mkdir(parents=True, exist_ok=False)
    companion_log = COMPANION / "trial_train.log"
    record = {"status": "running", "kind": "smoke", "label": "双跑测速", "model": MODEL, "fold": FOLD,
              "formal_model": "maestro_lr1e4", "formal_fold": 1, "formal_pid": formal_pid,
              "started_at_utc": utc(), "progress_path": str(COMPANION / "progress.json"),
              "minimum_free_mib": prior["free_mib"]}
    publish(SIDECAR, {**record, "updated_at_utc": utc()})
    samples = []
    real_overlap = []
    failure = None
    proc = None
    try:
        with companion_log.open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(
                [sys.executable, "-B", "train_v2.py", "--config", f"configs/{MODEL}.json",
                 "--data-root", str(DATA), "--run-dir", str(COMPANION), "--fold", str(FOLD),
                 "--epochs", "1", "--max-train-batches", "90", "--max-val-batches", "24",
                 "--progress-seconds", "5"],
                cwd=ROOT / "project_earlystop", stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True,
                env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONUNBUFFERED": "1"},
            )
            record["pid"] = proc.pid
            deadline = time.monotonic() + 600
            low_count = 0
            while proc.poll() is None:
                if time.monotonic() >= deadline:
                    failure = "companion_timeout"
                    break
                latest = gpu_sample()
                samples.append(latest)
                low_count = low_count + 1 if latest["free_mib"] < RESERVE_MIB else 0
                if low_count >= 3:
                    failure = "free_gpu_memory_below_4096_mib"
                    break
                if read(queue_path)["current"]["id"] != "maestro_lr1e4-f1":
                    failure = "formal_job_changed"
                    break
                companion_status_file = COMPANION / "progress.json"
                if companion_status_file.exists():
                    snap = read(companion_status_file)
                    record["progress"] = snap
                    if snap.get("phase") == "train" and read(FORMAL_DIR / "progress.json")["phase"] == "train":
                        real_overlap.append(latest["timestamp"])
                record["minimum_free_mib"] = min(record["minimum_free_mib"], latest["free_mib"])
                publish(SIDECAR, {**record, "updated_at_utc": utc()})
                time.sleep(2)
    finally:
        if proc is not None:
            signals(proc)

    companion_all_points = points(companion_log, "train")
    formal_train_points = points(formal_log, "train")
    if len(companion_all_points) >= 2 and real_overlap:
        lower = max(companion_all_points[0][0], real_overlap[0]) + 12
        upper = min(companion_all_points[-1][0], real_overlap[-1])
        formal_overlap = rate([p for p in formal_train_points if lower <= p[0] <= upper])
        companion_overlap = rate([p for p in companion_all_points if lower <= p[0] <= upper])
    else:
        formal_overlap, companion_overlap = rate([]), rate([])
    terminal = proc.returncode if proc is not None else None
    record.update(status="complete" if terminal == 0 and not failure else "failed",
                  exit_code=terminal, abort_reason=failure, finished_at_utc=utc(),
                  formal_solo=baseline, formal_overlap=formal_overlap,
                  companion_overlap=companion_overlap, companion_validation=rate(points(companion_log, "val")),
                  gpu_samples=len(samples),
                  gpu_median_busy_pct=median(x["busy_pct"] for x in samples) if samples else None)
    own_progress = COMPANION / "progress.json"
    if own_progress.exists():
        record["progress"] = read(own_progress)
    publish(SIDECAR, {**record, "updated_at_utc": utc()})
    publish(COMPANION / "trial_measurement.json",
            {**record, "gpu_observations": samples, "baseline_points": baseline_points,
             "overlap_formal_points": formal_train_points[-20:],
             "companion_train_points": companion_all_points, "gpu_pids_after": gpu_pids()})


if __name__ == "__main__":
    lock = ROOT / "west_b_companion_trial.lock"
    with lock.open("w", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
