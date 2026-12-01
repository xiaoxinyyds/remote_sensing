"""Order-preserving AutoDL queue with explicit Aliyun dispatch and live handoff."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


OWNER = "aliyun_a10"
ADOPTION_FILE = ".queue_aliyun_adoption.json"
JOB_ID = re.compile(r"[a-z0-9_]+-f[1-5]")
PYTHON = re.compile(r"python(?:[0-9]+(?:\.[0-9]+)?)?")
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


def read_dispatch(shared):
    assignments = read(shared / "aliyun_dispatch.json")
    if not isinstance(assignments, dict) or any(
        not JOB_ID.fullmatch(job_id) or owner != OWNER
        for job_id, owner in assignments.items()
    ):
        raise RuntimeError("Missing or invalid Aliyun dispatch ledger")
    return assignments


def adapter_state(shared, model):
    return read(shared / "adapters" / f"{model}.json", {}).get("status", "pending")


def valid_result(test, fold):
    if not isinstance(test, dict):
        return False
    scenarios = test.get("scenarios")
    normal = scenarios.get("none") if isinstance(scenarios, dict) else None
    return (
        test.get("formal_result") is True
        and type(test.get("experiment_fold")) is int
        and test["experiment_fold"] == fold
        and isinstance(normal, dict)
        and normal.get("complete_coverage") is True
    )


def is_formal(run, fold):
    return valid_result(read(run / "test_results.json"), fold)


def formal_receipt(shared, job):
    test = read(shared / "aliyun_a10_receipts" / f"{job['id']}.json")
    return valid_result(test, job["fold"]) and (
        test.get("model") == job["model"] and test.get("id", job["id"]) == job["id"]
    )


def fold_one_done(shared, model):
    return (shared / "completed_fold_1" / model).is_file()


def reconcile(jobs, assignments, shared, current=None):
    for job in jobs:
        if job is current:
            continue
        status = job["status"]
        previously_external = job.get("owner") == OWNER
        if job["id"] in assignments:
            if status == "complete" and not previously_external:
                raise RuntimeError(f"Local result and Aliyun assignment conflict for {job['id']}")
            if formal_receipt(shared, job):
                job.update(status="complete", phase="external_complete", owner=OWNER)
                if job["fold"] == 1 and not fold_one_done(shared, job["model"]):
                    save(shared / "completed_fold_1" / job["model"],
                         {"model": job["model"], "fold": 1, "id": job["id"], "owner": OWNER})
            else:
                if status == "complete":
                    raise RuntimeError(f"Previously verified Aliyun receipt missing for {job['id']}")
                job.update(status="delegated", phase="delegated_aliyun_a10", owner=OWNER)
        elif previously_external:
            if status == "complete":
                if not formal_receipt(shared, job):
                    raise RuntimeError(f"Previously verified Aliyun receipt missing for {job['id']}")
            elif status == "delegated":
                if formal_receipt(shared, job):
                    job.update(status="complete", phase="external_complete")
                else:
                    job.pop("owner")
                    job.update(status="queued", phase="dispatch_released")


def publish(root, mirror, jobs, status, current=None):
    assignments = {}
    dispatch_error = None
    try:
        assignments = read_dispatch(mirror.parent)
        reconcile(jobs, assignments, mirror.parent, current)
    except (OSError, ValueError, RuntimeError) as exc:
        if current is None:
            raise
        dispatch_error = str(exc)
    payload = {
        "status": status, "total": len(jobs), "completed": sum(job["status"] == "complete" for job in jobs),
        "current": current, "jobs": jobs, "pid": os.getpid(),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if current is not None and current["id"] in assignments:
        payload["dispatch_conflict"] = current["id"]
    if dispatch_error:
        payload["dispatch_error"] = dispatch_error
    save(root / "queue_state.json", payload)
    try:
        mirror_progress(root, mirror, current, payload)
    except OSError as exc:
        if current is None:
            raise
        print(f"Progress mirroring failed: {exc}", file=sys.stderr, flush=True)


def mirror_progress(root, mirror, current, payload):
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


def result_path(root, job):
    return root / "runs" / job["model"] / f"fold_{job['fold']}"


def complete(shared, job):
    job.update(status="complete", phase="complete")
    if job["fold"] == 1:
        save(shared / "completed_fold_1" / job["model"],
             {"model": job["model"], "fold": job["fold"], "id": job["id"]})


def worker_command(root, data_root, job):
    return [
        "-B", "-u", "train_v2.py", "--config", f"configs/{job['model']}.json",
        "--data-root", str(data_root), "--run-dir", str(result_path(root, job)),
        "--fold", str(job["fold"]), "--resume", "auto", "--previous-project", str(root / "project"),
        "--test-after-training", "--progress-seconds", "30",
    ]


def execute(root, shared, mirror, jobs, job, data_root):
    run = result_path(root, job)
    run.mkdir(parents=True, exist_ok=True)
    status = 0
    if not is_formal(run, job["fold"]):
        job.update(status="running", phase="training")
        publish(root, mirror, jobs, "running", job)
        with (run / "queue_train.log").open("ab") as log:
            worker = subprocess.Popen(
                [sys.executable, *worker_command(root, data_root, job)],
                cwd=root / "project_earlystop", stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
            )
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
    if status == 0 and is_formal(run, job["fold"]):
        complete(shared, job)
    else:
        job.update(status="failed", phase="failed", exit_code=status)


def process_stat(pid):
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    fields = raw.rpartition(")")[2].split()
    return fields[0], int(fields[1]), int(fields[19])


def process_invocation(pid):
    proc = Path("/proc") / str(pid)
    return (
        [os.fsdecode(part) for part in (proc / "cmdline").read_bytes().split(b"\0") if part],
        Path(os.readlink(proc / "cwd")),
    )


def verify_adopted_process(root, data_root, job, pid, start_ticks):
    stat = process_stat(pid)
    if stat is None or stat[2] != start_ticks or stat[0] in {"Z", "X"}:
        return False
    try:
        argv, cwd = process_invocation(pid)
    except (FileNotFoundError, ProcessLookupError):
        stat = process_stat(pid)
        if stat is None or stat[2] != start_ticks or stat[0] in {"Z", "X"}:
            return False
        raise
    if not (argv and PYTHON.fullmatch(Path(argv[0]).name)
            and argv[1:] == worker_command(root, data_root, job)
            and cwd == root / "project_earlystop"):
        stat = process_stat(pid)
        if stat is None or stat[2] != start_ticks or stat[0] in {"Z", "X"}:
            return False
        raise RuntimeError(f"PID {pid} does not match the recorded {job['id']} trainer")
    return True


def load_adoption(root, expected=None):
    marker = read(root / ADOPTION_FILE)
    if expected is not None and marker != expected:
        raise RuntimeError("Adoption record and handoff arguments differ")
    if marker is not None and not (
        isinstance(marker, dict)
        and type(marker.get("pid")) is int and marker["pid"] > 1
        and type(marker.get("start_ticks")) is int and marker["start_ticks"] > 0
        and isinstance(marker.get("job_id"), str) and JOB_ID.fullmatch(marker["job_id"])
    ):
        raise RuntimeError("Invalid Aliyun queue adoption record")
    return marker


def adopt(root, shared, mirror, jobs, data_root, marker):
    job = next((candidate for candidate in jobs if candidate["id"] == marker["job_id"]), None)
    if job is None or job["status"] == "delegated" or job.get("owner") == OWNER:
        raise RuntimeError("Adopted trainer has no matching local assignment")
    while verify_adopted_process(root, data_root, job, marker["pid"], marker["start_ticks"]):
        if STOP:
            publish(root, mirror, jobs, "stopped")
            return
        job.update(status="running", phase="training")
        publish(root, mirror, jobs, "running", job)
        time.sleep(12)
    if is_formal(result_path(root, job), job["fold"]):
        complete(shared, job)
    else:
        job.update(status="queued", phase="adopted_worker_exited")
    publish(root, mirror, jobs, "queued")
    (root / ADOPTION_FILE).unlink()


def run(root, shared, host, data_root, adoption):
    mirror = shared / host
    plan = read(shared / "queue_plan.json")
    previous = read(root / "queue_state.json", {}).get("jobs", [])
    states = {job["id"]: job for job in previous}
    while not STOP:
        jobs = [states.setdefault(job["id"], {**job, "status": "queued"})
                for job in plan[host] if not job.get("conditional") or adapter_state(shared, job["model"]) == "ready"]
        reconcile(jobs, read_dispatch(shared), shared)
        if adoption is not None:
            adopt(root, shared, mirror, jobs, data_root, adoption)
            adoption = None
            continue
        job = next_job(jobs, shared)
        if job is not None:
            execute(root, shared, mirror, jobs, job, data_root)
            publish(root, mirror, jobs, "queued")
            continue
        if all(job["status"] == "complete" for job in jobs):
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
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--adopt-pid", type=int)
    parser.add_argument("--adopt-start-ticks", type=int)
    parser.add_argument("--adopt-job")
    args = parser.parse_args()
    root, shared, data_root = (path.resolve(strict=True) for path in (args.root, args.shared, args.data_root))
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    expected = None
    if any(value is not None for value in (args.adopt_pid, args.adopt_start_ticks, args.adopt_job)):
        expected = {"pid": args.adopt_pid, "start_ticks": args.adopt_start_ticks, "job_id": args.adopt_job}
    adoption = load_adoption(root, expected)
    assignments = read_dispatch(shared)
    plan = read(shared / "queue_plan.json")
    if adoption is not None:
        job = next((job for job in plan[args.host] if job["id"] == adoption["job_id"]), None)
        if job is None or job["id"] in assignments:
            raise RuntimeError("The recorded trainer cannot be adopted by this host")
        verify_adopted_process(root, data_root, job, adoption["pid"], adoption["start_ticks"])
    with (root / "queue.lock").open("a", encoding="ascii") as lock:
        deadline = time.monotonic() + (90 if args.ready_file else 0)
        if args.ready_file:
            save(args.ready_file, {"pid": os.getpid(), "adoption": adoption})
        while not STOP:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.25)
            else:
                run(root, shared, args.host, data_root, adoption)
                return


if __name__ == "__main__":
    main()

