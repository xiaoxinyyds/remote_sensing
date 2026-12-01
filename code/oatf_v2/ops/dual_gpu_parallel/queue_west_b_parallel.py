"""Run West B's existing plan in at most two compatible local slots."""
from dataclasses import dataclass
from datetime import datetime, timezone
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import queue_aliyun as queue


PAIR = frozenset(("maestro_lr1e4", "ours"))
RESERVE_MIB = 4096
SECONDARY_HEADROOM_MIB = {"ours": 19 * 1024, "maestro_lr1e4": 8 * 1024}
WORKERS_FILE = ".queue_west_b_parallel_workers.json"
FALLBACK_FILE = ".queue_west_b_parallel_fallback.json"


def now():
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Worker:
    job: dict
    pid: int
    start_ticks: int
    child: subprocess.Popen | None = None
    log_offset: int = 0
    stop_requested: bool = False

    def identity(self):
        return {
            "id": self.job["id"],
            "pid": self.pid,
            "start_ticks": self.start_ticks,
            "log_offset": self.log_offset,
            "stop_requested": self.stop_requested,
        }

    def live(self, root, data_root):
        if self.child is not None:
            return self.child.poll() is None
        return queue.verify_adopted_process(root, data_root, self.job, self.pid, self.start_ticks)

    def stop(self, root, data_root):
        if self.stop_requested or not self.live(root, data_root):
            return
        if self.child is not None:
            self.child.terminate()
        elif hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
            descriptor = os.pidfd_open(self.pid)
            try:
                if self.live(root, data_root):
                    signal.pidfd_send_signal(descriptor, signal.SIGTERM)
            finally:
                os.close(descriptor)
        else:
            os.kill(self.pid, signal.SIGTERM)
        self.stop_requested = True


def free_memory_and_compute_pids():
    memory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True, timeout=5,
    ).strip()
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True, timeout=5,
    ).splitlines()
    return int(memory), {int(pid.strip()) for pid in processes if pid.strip()}


def eligible(jobs, workers, shared):
    active = {member.job["id"] for member in workers}
    return queue.next_job([job for job in jobs if job["id"] not in active], shared)


def compatible(primary, candidate):
    return frozenset((primary["model"], candidate["model"])) == PAIR


def register(root, workers):
    queue.save(root / WORKERS_FILE, [member.identity() for member in workers])


def recover_workers(root, data_root, jobs):
    by_id = {job["id"]: job for job in jobs}
    restored = {}
    records = queue.read(root / WORKERS_FILE, [])
    old = queue.load_adoption(root)
    if old is not None:
        records.append({"id": old["job_id"], "pid": old["pid"], "start_ticks": old["start_ticks"]})
    for record in records:
        ident = record["id"]
        job = by_id[ident]
        pid, ticks = record["pid"], record["start_ticks"]
        if queue.verify_adopted_process(root, data_root, job, pid, ticks):
            if ident in restored and restored[ident].pid != pid:
                raise RuntimeError(f"Conflicting live worker identities for {ident}")
            restored.setdefault(ident, Worker(job, pid, ticks, log_offset=record.get("log_offset", 0),
                                               stop_requested=record.get("stop_requested", False)))

    # Recover children created just before a supervisor exit and registry commit.
    runs = {os.fsencode(str(queue.result_path(root, job))): job for job in jobs}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if not queue.PYTHON.fullmatch((proc / "comm").read_text(encoding="ascii").strip()):
                continue
            args = (proc / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError, UnicodeDecodeError):
            continue
        try:
            job = runs.get(args[args.index(b"--run-dir") + 1])
        except (ValueError, IndexError):
            continue
        if job is None or (job["id"] in restored and restored[job["id"]].pid == int(proc.name)):
            continue
        pid = int(proc.name)
        stat = queue.process_stat(pid)
        if stat is not None and queue.verify_adopted_process(root, data_root, job, pid, stat[2]):
            if job["id"] in restored:
                raise RuntimeError(f"Multiple live workers for {job['id']}")
            restored[job["id"]] = Worker(job, pid, stat[2])
    if len(restored) > 2 or (len(restored) == 2 and
                              frozenset(w.job["model"] for w in restored.values()) != PAIR):
        raise RuntimeError("Existing workers do not match West B's permitted pair")
    return list(restored.values())


def launch(root, data_root, job):
    run = queue.result_path(root, job)
    run.mkdir(parents=True, exist_ok=True)
    path = run / "queue_train.log"
    with path.open("ab") as log:
        offset = log.tell()
        child = subprocess.Popen(
            [sys.executable, *queue.worker_command(root, data_root, job)],
            cwd=root / "project_earlystop", start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
        )
    stat = queue.process_stat(child.pid)
    if stat is None:
        return Worker(job, child.pid, 0, child, offset)
    return Worker(job, child.pid, stat[2], child, offset)


def is_oom(root, worker):
    path = queue.result_path(root, worker.job) / "queue_train.log"
    if not path.is_file():
        return False
    with path.open("rb") as log:
        log.seek(0, os.SEEK_END)
        log.seek(max(worker.log_offset, log.tell() - 32768))
        ending = log.read().lower()
    return b"outofmemoryerror" in ending or b"cuda out of memory" in ending


def fallback(root, workers, data_root, reason):
    if not (root / FALLBACK_FILE).exists():
        queue.save(root / FALLBACK_FILE, {"at_utc": now(), "reason": reason})
        print(f"West B switching to one slot: {reason}", flush=True)
    if len(workers) == 2:
        workers[1].stop(root, data_root)
        register(root, workers)


def publish(root, mirror, jobs, workers, status=None, minimum_free_mib=None):
    active = []
    for number, member in enumerate(workers, 1):
        job = member.job
        job.update(status="running", phase="stopping" if member.stop_requested else "training")
        progress = queue.read(queue.result_path(root, job) / "progress.json")
        if progress is not None:
            target = mirror / "runs" / job["model"] / f"fold_{job['fold']}" / "progress.json"
            try:
                queue.save(target, progress)
            except OSError as error:
                print(f"Progress mirror error for {job['id']}: {error}", flush=True)
        info = {**job, "worker_pid": member.pid, "slot": number}
        if progress is not None:
            info["progress"] = progress
        active.append(info)
    payload = {
        "status": status or ("running" if active else "queued"), "total": len(jobs),
        "completed": sum(job["status"] == "complete" for job in jobs),
        "current": active[0] if active else None, "active_jobs": active, "jobs": jobs,
        "parallel_mode": "serial_fallback" if (root / FALLBACK_FILE).exists() else "maestro_ours",
        "parallel_minimum_free_mib": minimum_free_mib,
        "pid": os.getpid(), "updated_at_utc": now(),
    }
    queue.save(root / "queue_state.json", payload)
    try:
        queue.mirror_progress(root, mirror, payload["current"], payload)
    except OSError as error:
        if not active:
            raise
        print(f"Queue mirror error: {error}", flush=True)


def run(root, shared, data_root, ready):
    mirror = shared / "west_b"
    plan = queue.read(shared / "queue_plan.json")["west_b"]
    old = queue.read(root / "queue_state.json", {}).get("jobs", [])
    states = {job["id"]: job for job in old}
    jobs = [states.setdefault(row["id"], {**row, "status": "queued"})
            for row in plan if not row.get("conditional") or
            queue.adapter_state(shared, row["model"]) == "ready"]
    workers = recover_workers(root, data_root, jobs)
    register(root, workers)
    misses = 0
    low = 0
    minimum_free_mib = None
    while not queue.STOP:
        active_ids = {member.job["id"] for member in workers}
        jobs = [states.setdefault(row["id"], {**row, "status": "queued"})
                for row in plan if row["id"] in active_ids or not row.get("conditional") or
                queue.adapter_state(shared, row["model"]) == "ready"]
        assignments = queue.read_dispatch(shared)
        if active_ids.intersection(assignments):
            raise RuntimeError("Formal West B worker conflicts with Aliyun ownership")
        queue.reconcile([job for job in jobs if job["id"] not in active_ids], assignments, shared)
        for member in workers[:]:
            job = member.job
            if member.live(root, data_root):
                continue
            worker_result = queue.is_formal(queue.result_path(root, job), job["fold"])
            exhausted = is_oom(root, member)
            primary = workers[0] is member
            workers.remove(member)
            old_identity = queue.load_adoption(root)
            if old_identity is not None and old_identity["pid"] == member.pid:
                (root / queue.ADOPTION_FILE).unlink(missing_ok=True)
            if worker_result:
                queue.complete(shared, job)
            elif member.stop_requested or (exhausted and workers):
                job.update(status="queued", phase="resume_serial")
                fallback(root, workers, data_root, "CUDA OOM during parallel training" if exhausted
                         else "reserve pressure during parallel training")
                if exhausted and primary and workers:
                    workers[0].stop(root, data_root)
            elif member.child is None:
                job.update(status="queued", phase="adopted_worker_exited")
            else:
                job.update(status="failed", phase="failed", exit_code=member.child.returncode)
            register(root, workers)

        try:
            free, gpu_pids = free_memory_and_compute_pids()
            misses = 0
        except (OSError, ValueError, subprocess.SubprocessError):
            misses += 1
            free, gpu_pids = None, set()
        if len(workers) == 2:
            low = low + 1 if free is not None and free < RESERVE_MIB else 0
            if free is not None:
                minimum_free_mib = free if minimum_free_mib is None else min(free, minimum_free_mib)
            if low >= 3 or misses >= 3:
                fallback(root, workers, data_root,
                         f"minimum free device memory {free} MiB" if low >= 3 else "GPU telemetry unavailable")
        else:
            low = 0

        if ready is not None:
            publish(root, mirror, jobs, workers)
            queue.save(ready, {"pid": os.getpid(), "workers": [member.identity() for member in workers]})
            ready = None

        job = eligible(jobs, workers, shared)
        if not workers and job is not None:
            if gpu_pids or free is None:
                publish(root, mirror, jobs, workers)
                time.sleep(3)
                continue
            if queue.is_formal(queue.result_path(root, job), job["fold"]):
                queue.complete(shared, job)
                continue
            workers.append(launch(root, data_root, job))
            register(root, workers)
        elif (len(workers) == 1 and job is not None and compatible(workers[0].job, job)
              and not workers[0].stop_requested and not (root / FALLBACK_FILE).exists()
              and free is not None and gpu_pids == {workers[0].pid}
              and free >= RESERVE_MIB + SECONDARY_HEADROOM_MIB[job["model"]]):
            if queue.is_formal(queue.result_path(root, job), job["fold"]):
                queue.complete(shared, job)
                continue
            workers.append(launch(root, data_root, job))
            register(root, workers)

        finished = not workers and all(job["status"] == "complete" for job in jobs)
        publish(root, mirror, jobs, workers, "complete" if finished else None, minimum_free_mib)
        if finished:
            return
        time.sleep(3)
    publish(root, mirror, jobs, workers, "stopped")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args()
    root, shared, data_root = (path.resolve(strict=True) for path in (args.root, args.shared, args.data_root))
    signal.signal(signal.SIGTERM, queue.stop)
    signal.signal(signal.SIGINT, queue.stop)
    with (root / "queue.lock").open("a", encoding="ascii") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(root, shared, data_root, args.ready_file)


if __name__ == "__main__":
    main()
