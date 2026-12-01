"""Supervise reserved A10 folds with two training slots and a serial memory fallback."""

import argparse
import fcntl
from pathlib import Path
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass

from aliyun_runner import (
    DATA_ROOT, MODEL, RESERVE_MIB, confirm_data_disk, formal_result, free_mib,
    read, timestamp, write,
)


SETTLED_HEADROOM_MIB = 12000
MAX_FAILURES = 3
STOP = False


def stop(*_):
    global STOP
    STOP = True


def gpu_workers():
    text = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        timeout=8, text=True,
    )
    return {int(value) for line in text.splitlines() if (value := line.strip()).isdigit()}


def reconcile(root):
    activation = read(root / "dispatch_authorized.json")
    ready = read(root / "preflight.json", {"folds": {}})["folds"]
    previous = read(root / "queue_state.json", {}) or {}
    saved = {job["id"]: job for job in previous.get("jobs", [])}
    if not activation or not activation.get("jobs"):
        raise RuntimeError("Missing acknowledged A10 dispatch")
    jobs = []
    seen = set()
    for job in activation["jobs"]:
        fold = job["fold"]
        identifier = job["id"]
        if (job["model"] != MODEL or identifier != f"{MODEL}-f{fold}"
                or job["original_queue"] not in {"west_e", "west_b"}
                or job.get("acknowledged_by") != job["original_queue"]
                or not ready.get(str(fold), {}).get("passed") or identifier in seen):
            raise RuntimeError(f"Invalid dispatch entry {identifier}")
        seen.add(identifier)
        done = formal_result(root / "runs" / MODEL / f"fold_{fold}", fold)
        prior = saved.get(identifier, {})
        job = {**job, "status": "complete" if done else "queued",
               "attempt": int(prior.get("attempt", 0)), "failures": int(prior.get("failures", 0))}
        if not done and prior.get("status") in {"complete", "failed"}:
            job.update(status="failed", reason=prior.get("reason") or "missing_verified_result")
        jobs.append(job)
    return jobs, previous.get("parallel_fallback")


@dataclass
class Worker:
    job: dict
    path: Path
    process: subprocess.Popen
    started: float
    minimum_free_mib: int
    stop_reason: str | None = None
    stop_started: float | None = None

    def observe(self, available):
        data = self.path / "progress.json"
        current = read(data, {}) if data.exists() and data.stat().st_mtime >= self.started else {}
        self.minimum_free_mib = min(available, self.minimum_free_mib)
        self.job.update(worker_pid=self.process.pid, minimum_free_mib=self.minimum_free_mib)
        if self.stop_reason is None:
            self.job["phase"] = (current or {}).get("phase") or "launching"
        return current or {}

    def request_stop(self, reason):
        if self.stop_reason is not None:
            return
        self.stop_reason, self.stop_started = reason, time.monotonic()
        self.job.update(status="stopping", phase=reason)
        if self.process.poll() is None:
            self.process.terminate()

    def settle_stop(self):
        if (self.stop_started is not None and self.process.poll() is None
                and time.monotonic() - self.stop_started > 35):
            self.force_stop()

    def force_stop(self):
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def launch(root, job, lock_fd, available):
    path = root / "runs" / MODEL / f"fold_{job['fold']}"
    path.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-B", "-u", "train_v2.py", "--config", f"configs/{MODEL}.json",
        "--data-root", str(DATA_ROOT), "--run-dir", str(path), "--fold", str(job["fold"]),
        "--test-after-training", "--progress-seconds", "30", "--resume", "auto",
    ]
    started = time.time()
    with (path / "queue_train.log").open("ab") as log:
        process = subprocess.Popen(
            command, cwd=root / "project_earlystop", stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
            pass_fds=(lock_fd,), start_new_session=True,
        )
    job.update(status="running", phase="launching", attempt=job["attempt"] + 1,
               worker_pid=process.pid, minimum_free_mib=available)
    job.pop("reason", None)
    return Worker(job, path, process, started, available)


def stale_cleanup(job):
    job.pop("worker_pid", None)


def supervise(root, lock_fd):
    jobs, fallback = reconcile(root)
    active = {}
    retry_after = {}
    low_room_samples = 0
    next_publish = 0.0

    def publish(status):
        running = [worker.job for worker in active.values()]
        write(root / "queue_state.json", {
            "status": status, "current": running[0] if running else None,
            "active_jobs": running, "jobs": jobs, "pid": os.getpid(),
            "total": len(jobs), "completed": sum(job["status"] == "complete" for job in jobs),
            "slot_limit": 1 if fallback else 2, "parallel_fallback": fallback,
            "updated_at_utc": timestamp(),
        })

    def select_fallback(reason):
        nonlocal fallback
        fallback = fallback or reason
        if len(active) == 2:
            list(active.values())[-1].request_stop("parallel_serial_fallback")

    confirm_data_disk()
    publish("queued")
    try:
        while True:
            available = free_mib()
            if STOP:
                for worker in active.values():
                    worker.request_stop("supervisor_stopping")
            if len(active) == 2:
                low_room_samples = low_room_samples + 1 if available < RESERVE_MIB else 0
                if low_room_samples >= 3:
                    select_fallback("gpu_free_below_reserve")
            else:
                low_room_samples = 0

            dirty = False
            for identifier, worker in list(active.items()):
                progress = worker.observe(available)
                worker.settle_stop()
                code = worker.process.poll()
                if code is None:
                    continue
                was_parallel = len(active) == 2
                job = worker.job
                if formal_result(worker.path, job["fold"]):
                    job.update(status="complete", phase="complete", exit_code=code)
                elif worker.stop_reason is not None:
                    job.update(status="queued", phase="resume_pending", reason=worker.stop_reason)
                else:
                    job["failures"] += 1
                    out_of_memory = progress.get("status") == "oom"
                    if out_of_memory and was_parallel:
                        select_fallback("parallel_worker_oom")
                    terminal = job["failures"] >= MAX_FAILURES
                    job.update(status="failed" if terminal else "queued",
                               phase="failed" if terminal else "retry_wait",
                               reason="out_of_memory" if out_of_memory else "worker_exit",
                               exit_code=code)
                    retry_after[identifier] = time.monotonic() + 25
                stale_cleanup(job)
                del active[identifier]
                dirty = True

            if STOP and not active:
                publish("stopped")
                return
            pending = [job for job in jobs if job["status"] == "queued"]
            if not active and not pending:
                publish("complete" if all(j["status"] == "complete" for j in jobs) else "attention")
                return

            if not STOP and pending and not any(worker.stop_reason for worker in active.values()):
                known_pids = {w.process.pid for w in active.values()}
                # The next worker gets its allocator limit after the first has settled.
                ready_gpu = not known_pids and available >= SETTLED_HEADROOM_MIB
                if len(known_pids) == 1 and not fallback and available >= SETTLED_HEADROOM_MIB:
                    first = next(iter(active.values()))
                    ready_gpu = (time.time() - first.started >= 15 and first.job["phase"] != "launching")
                if ready_gpu and gpu_workers() == known_pids:
                    job = pending[0]
                    if time.monotonic() >= retry_after.get(job["id"], 0):
                        active[job["id"]] = launch(root, job, lock_fd, available)
                        dirty = True

            if dirty or time.monotonic() >= next_publish:
                publish("stopping" if STOP else "running" if active else "queued")
                next_publish = time.monotonic() + 5
            time.sleep(2)
    finally:
        for worker in active.values():
            worker.request_stop("supervisor_stopping")
        for worker in active.values():
            try:
                worker.process.wait(timeout=25)
            except subprocess.TimeoutExpired:
                worker.force_stop()
                worker.process.wait()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if args.validate_only:
        confirm_data_disk()
        jobs, prior_fallback = reconcile(root)
        print({"jobs": [(j["id"], j["status"]) for j in jobs], "fallback": prior_fallback})
    else:
        with (root / "a10_gpu.lock").open("a", encoding="ascii") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            supervise(root, lock.fileno())
