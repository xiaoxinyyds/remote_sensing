"""Durable, single-GPU PASTIS-R queue with small shared progress mirrors."""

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


STOP = False


def stop(*_args):
    global STOP
    STOP = True


def read(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def adapter_state(shared, model):
    return read(shared / "adapters" / f"{model}.json", {}).get("status", "pending")


def is_formal(run, fold):
    test = read(run / "test_results.json", {})
    return bool(test.get("formal_result") and test.get("experiment_fold") == fold
                and test.get("scenarios", {}).get("none", {}).get("complete_coverage"))


def fold_one_done(shared, model):
    return (shared / "completed_fold_1" / model).is_file()


def publish(root, mirror, jobs, status, current=None):
    payload = {
        "status": status, "total": len(jobs), "completed": sum(job["status"] == "complete" for job in jobs),
        "current": current, "jobs": jobs, "pid": os.getpid(),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    save(root / "queue_state.json", payload)
    if current is not None:
        subdir = Path("runs") / current["model"] / f"fold_{current['fold']}"
        progress = read(root / subdir / "progress.json")
        if progress is not None:
            save(mirror / subdir / "progress.json", progress)
        switch_path = mirror / "early_stop_switch.json"
        switch = read(switch_path, {})
        if switch.get("phase") == "starting_new_queue":
            resolved = read(root / subdir / "run_config.json", {})
            policy = resolved.get("config", {}).get("training", {}).get("early_stopping")
            if policy:
                save(switch_path, {**switch, "phase": "active", "policy": policy,
                                   "active_job": current["id"], "activated_at_utc": payload["updated_at_utc"]})
    save(mirror / "queue_state.json", payload)


def next_job(jobs, shared):
    for job in jobs:
        if job["status"] not in {"queued", "running", "waiting"}:
            continue
        if adapter_state(shared, job["model"]) != "ready":
            continue
        if job["fold"] != 1 and not fold_one_done(shared, job["model"]):
            continue
        return job
    return None


def execute(root, shared, mirror, jobs, job, data_root):
    model, fold = job["model"], job["fold"]
    project = root / "project_earlystop"
    run = root / "runs" / model / f"fold_{fold}"
    run.mkdir(parents=True, exist_ok=True)
    status = 0
    if not is_formal(run, fold):
        job.update(status="running", phase="training")
        publish(root, mirror, jobs, "running", job)
        cmd = [sys.executable, "-B", "-u", "train_v2.py", "--config", f"configs/{model}.json",
               "--data-root", str(data_root), "--run-dir", str(run), "--fold", str(fold),
               "--resume", "auto", "--previous-project", str(root / "project"),
               "--test-after-training", "--progress-seconds", "30"]
        with (run / "queue_train.log").open("ab") as log:
            worker = subprocess.Popen(cmd, cwd=project, stdout=log, stderr=subprocess.STDOUT,
                                      env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
            while worker.poll() is None:
                if STOP:
                    worker.terminate()
                    worker.wait()
                    job.update(status="queued", phase="stopped")
                    return
                publish(root, mirror, jobs, "running", job)
                try:
                    worker.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    pass
            status = worker.returncode
    if status == 0 and is_formal(run, fold):
        job.update(status="complete", phase="complete")
        if fold == 1:
            save(shared / "completed_fold_1" / model, {"model": model, "fold": fold, "id": job["id"]})
    else:
        job.update(status="failed", phase="failed", exit_code=status)


def run(root, shared, host, data_root):
    mirror = shared / host
    plan = read(shared / "queue_plan.json")
    previous = read(root / "queue_state.json", {}).get("jobs", [])
    states = {job["id"]: job for job in previous}
    while not STOP:
        jobs = [states.setdefault(job["id"], {**job, "status": "queued"})
                for job in plan[host] if not job.get("conditional") or adapter_state(shared, job["model"]) == "ready"]
        job = next_job(jobs, shared)
        if job is not None:
            execute(root, shared, mirror, jobs, job, data_root)
            publish(root, mirror, jobs, "queued")
            continue
        blocked = [job for job in jobs if job["status"] != "complete"]
        if not blocked:
            publish(root, mirror, jobs, "complete")
            return
        publish(root, mirror, jobs, "queued")
        time.sleep(15)
    publish(root, mirror, jobs, "stopped")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--host", choices=["west_e", "west_b"], required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with (args.root / "queue.lock").open("a", encoding="ascii") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.root, args.shared, args.host, args.data_root)


if __name__ == "__main__":
    main()
