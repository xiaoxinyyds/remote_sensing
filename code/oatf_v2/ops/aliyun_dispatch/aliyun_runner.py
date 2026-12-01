"""Run the reserved PASTIS-R folds on a single A10."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


DATA_ROOT = Path("/data/PASTIS-R")
DATA_UUID = "0a929e3d-6d16-4dc1-abd3-f4fa73e19607"
MODEL = "utae_segmask"
EXPERIMENT = "v2_pastis_utae_segmask"
RESERVE_MIB = 4096
STOP = False


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def stop(*_args):
    global STOP
    STOP = True


def read(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write(path, value):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def free_mib():
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
        timeout=8,
    )
    return int(result.strip())


def confirm_data_disk():
    uuid = subprocess.check_output(
        ["findmnt", "-rn", "-M", str(DATA_ROOT.parent), "-o", "UUID"], text=True
    ).strip()
    if uuid != DATA_UUID or not (DATA_ROOT / "metadata.geojson").is_file():
        raise RuntimeError("The verified PASTIS-R data disk is required")


def formal_result(run, fold):
    result = read(run / "test_results.json", {})
    return (
        result.get("experiment") == EXPERIMENT
        and result.get("experiment_fold") == fold
        and result.get("formal_result") is True
        and result.get("training_completion_verified") is True
        and result.get("scenarios", {}).get("none", {}).get("complete_coverage") is True
    )


def run_fold(root, fold, run, publish, lock_fd, smoke=False):
    confirm_data_disk()
    baseline = free_mib()
    if baseline < RESERVE_MIB + 512:
        raise RuntimeError(f"Insufficient free GPU memory before launch: {baseline} MiB")
    run.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-B", "-u", "train_v2.py",
        "--config", f"configs/{MODEL}.json", "--data-root", str(DATA_ROOT),
        "--run-dir", str(run), "--fold", str(fold),
        "--test-after-training", "--progress-seconds", "30",
    ]
    if smoke:
        command += [
            "--epochs", "1", "--max-train-batches", "8", "--max-val-batches", "4",
            "--max-test-batches", "4",
        ]
    else:
        command += ["--resume", "auto"]
    minimum = baseline
    low = 0
    cause = None
    with (run / "queue_train.log").open("ab") as log:
        worker = subprocess.Popen(
            command, cwd=root / "project_earlystop", stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
            pass_fds=(lock_fd,),
        )
        try:
            last_update = 0.0
            while worker.poll() is None:
                free = free_mib()
                minimum = min(minimum, free)
                low = low + 1 if free < RESERVE_MIB else 0
                if time.monotonic() - last_update >= 10:
                    publish(worker.pid, minimum)
                    last_update = time.monotonic()
                if STOP or low >= 3:
                    cause = "stopped" if STOP else "low_gpu_memory"
                    worker.terminate()
                    worker.wait()
                    break
                time.sleep(0.5 if smoke else 2)
        finally:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()
    return {"exit_code": worker.returncode, "minimum_free_mib": minimum, "reason": cause}


def preflight(root, folds, lock_fd):
    report = read(root / "preflight.json", {"folds": {}})
    for fold in folds:
        run = root / "smoke" / MODEL / f"fold_{fold}"
        result = run_fold(root, fold, run, lambda *_: None, lock_fd, smoke=True)
        test = read(run / "test_results.json", {})
        result["passed"] = (
            result["exit_code"] == 0
            and result["minimum_free_mib"] >= RESERVE_MIB
            and test.get("experiment_fold") == fold
            and test.get("smoke_run") is True
        )
        report["folds"][str(fold)] = result
        report["updated_at_utc"] = timestamp()
        write(root / "preflight.json", report)
        if STOP:
            break


def run_queue(root, lock_fd):
    activation = read(root / "dispatch_authorized.json")
    tests = read(root / "preflight.json", {"folds": {}})["folds"]
    if not activation or not activation.get("jobs"):
        raise RuntimeError("No acknowledged dispatch authorization")
    jobs = []
    for job in activation["jobs"]:
        fold = job["fold"]
        if (
            job["model"] != MODEL
            or job["id"] != f"{MODEL}-f{fold}"
            or job["original_queue"] not in {"west_e", "west_b"}
            or job.get("acknowledged_by") != job["original_queue"]
            or not tests.get(str(fold), {}).get("passed")
        ):
            raise RuntimeError(f"Invalid dispatch authorization for {job['id']}")
        jobs.append({**job, "status": "queued"})
    if len({job["id"] for job in jobs}) != len(jobs):
        raise RuntimeError("Duplicate fold in A10 authorization")

    def publish(status, current=None):
        write(root / "queue_state.json", {
            "status": status, "current": current, "jobs": jobs, "pid": os.getpid(),
            "total": len(jobs), "completed": sum(job["status"] == "complete" for job in jobs),
            "updated_at_utc": timestamp(),
        })

    def active(worker_pid, min_free):
        job.update(worker_pid=worker_pid, minimum_free_mib=min_free)
        publish("running", job)

    publish("queued")
    for job in jobs:
        if STOP:
            break
        fold = job["fold"]
        run = root / "runs" / MODEL / f"fold_{fold}"
        if formal_result(run, fold):
            job.update(status="complete", phase="complete")
            continue
        for attempt in range(1, 4):
            if STOP:
                break
            job.update(status="running", phase="training", attempt=attempt)
            publish("running", job)
            try:
                result = run_fold(root, fold, run, active, lock_fd)
            except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
                result = {"reason": type(exc).__name__, "error": str(exc)}
            job.update(result)
            if formal_result(run, fold):
                job.update(status="complete", phase="complete")
                break
            job.update(status="retrying", phase="failed_attempt")
            publish("retrying", job)
            if result.get("reason") == "low_gpu_memory" or attempt == 3:
                break
            for _ in range(30):
                if STOP:
                    break
                time.sleep(1)
        if job["status"] != "complete":
            job.update(status="queued" if STOP else "failed", phase="stopped" if STOP else "failed")
        publish("queued")
    final = "complete" if all(job["status"] == "complete" for job in jobs) else "attention"
    publish("stopped" if STOP else final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--preflight", type=int, nargs="+")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with (root / "a10_gpu.lock").open("a", encoding="ascii") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.preflight:
            preflight(root, args.preflight, lock.fileno())
        else:
            run_queue(root, lock.fileno())


if __name__ == "__main__":
    main()
