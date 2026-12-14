"""Run this host's formal OATF-Net V2.1 folds on one Linux GPU."""

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time


TEST_COUNTS = {1: 496, 2: 487, 3: 494, 4: 474, 5: 482}
RESERVE_MIB = 4096
OVERHEAD_MIB = 512
MODEL = "ours_v21"
EXPERIMENT = "v21_pastis_final"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def save_json(path, payload):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def gpu_query(gpu, query):
    return subprocess.check_output(
        ["nvidia-smi", f"--id={gpu}", query, "--format=csv,noheader,nounits"],
        text=True, timeout=5,
    ).strip()


def gpu_state(gpu):
    memory = gpu_query(gpu, "--query-gpu=memory.free")
    pids = gpu_query(gpu, "--query-compute-apps=pid")
    return int(memory), {int(line.strip()) for line in pids.splitlines()}


def process_start_ticks(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
        fields = stat.rpartition(")")[2].split()
        if fields[0] not in {"Z", "X"}:
            return int(fields[19])
    except (FileNotFoundError, ProcessLookupError):
        pass
    return None


def process_matches(pid, start_ticks, command, cwd):
    if start_ticks is None or process_start_ticks(pid) != start_ticks:
        return False
    process = Path(f"/proc/{pid}")
    try:
        argv = [os.fsdecode(arg) for arg in (process / "cmdline").read_bytes().split(b"\0") if arg]
        actual_cwd = (process / "cwd").readlink()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return argv == command and actual_cwd == cwd and process_start_ticks(pid) == start_ticks


@dataclass
class Worker:
    fold: int
    pid: int
    start_ticks: int | None
    log_offset: int
    started_at: float
    overlap: bool = False
    stop_requested: bool = False
    child: subprocess.Popen | None = field(default=None, repr=False)

    def record(self):
        return {"fold": self.fold, "pid": self.pid, "start_ticks": self.start_ticks,
                "log_offset": self.log_offset, "started_at": self.started_at, "overlap": self.overlap,
                "stop_requested": self.stop_requested}


class Supervisor:
    def __init__(self, root, python, data_root, gpu, poll_seconds, host, folds):
        self.root = root
        self.python = python
        self.data_root = data_root
        self.project = (root / "project_v21").resolve(strict=True)
        self.gpu = gpu.strip()
        self.poll_seconds = poll_seconds
        self.host = host
        self.folds = tuple(sorted(folds))
        self.state_path = root / "queue_state.json"
        self.workers_path = root / ".v21_workers.json"
        self.fallback_path = root / ".v21_serial_fallback.json"
        self.decision_path = root / "benchmark" / "decision.json"
        self.jobs = {}
        self.workers = []
        self.free_mib = None
        self.minimum_parallel_free_mib = None
        self.stopping = False
        self.detaching = False

    def run_dir(self, fold):
        return self.root / "runs" / MODEL / f"fold_{fold}"

    def command(self, fold):
        return [str(self.python), "-B", "-u", "train_v2.py", "--config", "configs/ours_v21.json",
                "--data-root", str(self.data_root), "--fold", str(fold), "--run-dir", str(self.run_dir(fold)),
                "--resume", "auto", "--test-after-training"]

    def completed(self, fold):
        result = read_json(self.run_dir(fold) / "test_results.json", {})
        clean = result.get("scenarios", {}).get("none", {})
        ids = clean.get("expected_test_ids", [])
        seen = clean.get("patch_ids", [])
        count = TEST_COUNTS[fold]
        return (result.get("formal_result") is True
                and result.get("training_completion_verified") is True
                and result.get("completion_reason") in {"early_stopping", "max_epochs"}
                and result.get("experiment") == EXPERIMENT
                and result.get("experiment_fold") == fold
                and result.get("trained_run_identity", {}).get("model_variant") == "v21"
                and clean.get("complete_coverage") is True
                and clean.get("sample_count") == clean.get("expected_sample_count") == count
                and len(ids) == len(set(ids)) == count and sorted(seen) == sorted(ids))

    def adopt(self):
        old = read_json(self.state_path, {})
        if old.get("host", self.host) != self.host:
            raise RuntimeError("Queue state belongs to a different host")
        self.minimum_parallel_free_mib = old.get("minimum_parallel_free_mib")
        failures = {job["fold"]: job for job in old.get("jobs", []) if job["status"] == "failed"}
        for fold in self.folds:
            job = {"id": f"{MODEL}-f{fold}", "model": MODEL, "fold": fold, "status": "queued"}
            if self.completed(fold):
                job["status"] = "complete"
            elif fold in failures:
                job.update(failures[fold])
            self.jobs[fold] = job

        records = read_json(self.workers_path, {})
        if records and records.get("gpu") != self.gpu:
            raise RuntimeError("Recorded workers use a different GPU UUID")
        registered_host = records.get("host", "west_c")
        if records.get("workers") and registered_host != self.host:
            raise RuntimeError("Worker registry belongs to a different host")
        for record in records.get("workers", []):
            worker = Worker(**record)
            if worker.fold not in self.jobs:
                if process_matches(worker.pid, worker.start_ticks, self.command(worker.fold), self.project):
                    raise RuntimeError(f"Unassigned fold {worker.fold} still has a live worker on this host")
                continue
            if any(member.fold == worker.fold for member in self.workers):
                raise RuntimeError(f"Invalid or conflicting registry entries for fold {worker.fold}")
            # Reconcile dead records too, so an OOM while the supervisor was
            # offline still triggers a persistent fallback. Only live() can
            # certify an adopted process before signalling.
            self.workers.append(worker)
        if len(self.workers) > 2:
            raise RuntimeError("More than two live workers in the V2.1 registry")
        self.save_workers()

    def save_workers(self):
        save_json(self.workers_path, {"gpu": self.gpu, "host": self.host,
                   "workers": [worker.record() for worker in self.workers]})

    def live(self, worker):
        if worker.child is not None:
            return worker.child.poll() is None
        return process_matches(worker.pid, worker.start_ticks, self.command(worker.fold), self.project)

    def stop_worker(self, worker):
        if worker.stop_requested or not self.live(worker):
            return
        try:
            if worker.child is not None:
                worker.child.terminate()
            elif hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
                descriptor = os.pidfd_open(worker.pid)
                try:
                    if self.live(worker):
                        signal.pidfd_send_signal(descriptor, signal.SIGTERM)
                finally:
                    os.close(descriptor)
            elif self.live(worker):
                os.kill(worker.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        worker.stop_requested = True
        self.save_workers()

    def launch(self, fold):
        run_dir = self.run_dir(fold)
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / "queue_train.log").open("ab") as log:
            offset = log.tell()
            started_at = time.time()
            child = subprocess.Popen(
                self.command(fold), cwd=self.project,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": self.gpu,
                     "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
            )
        overlap = bool(self.workers)
        for worker in self.workers:
            worker.overlap = True
        self.workers.append(Worker(fold, child.pid, process_start_ticks(child.pid), offset,
                                   started_at, overlap, child=child))
        self.jobs[fold].update(status="running", phase="starting")
        self.save_workers()
        print(f"{utc_now()} started V2.1 fold {fold} as pid {child.pid}", flush=True)

    def exit_status(self, worker):
        log_path = self.run_dir(worker.fold) / "queue_train.log"
        if log_path.is_file():
            with log_path.open("rb") as log:
                log.seek(0, os.SEEK_END)
                log.seek(max(worker.log_offset, log.tell() - 32_768))
                ending = log.read().lower()
            if b"outofmemoryerror" in ending or b"cuda out of memory" in ending:
                return "oom"
        return "error"

    def fallback(self, reason):
        if not self.fallback_path.exists():
            save_json(self.fallback_path, {"at_utc": utc_now(), "reason": reason})
            print(f"{utc_now()} switched to serial V2.1: {reason}", flush=True)

    def collect_finished(self):
        for worker in self.workers[:]:
            if self.live(worker):
                continue
            job = self.jobs[worker.fold]
            self.workers.remove(worker)
            code = worker.child.returncode if worker.child is not None else None
            problem = self.exit_status(worker)
            if self.completed(worker.fold):
                job.update(status="complete", phase="complete")
            elif worker.stop_requested or code == 75:
                job.update(status="queued", phase="resume_pending")
            elif problem == "oom" and worker.overlap:
                job.update(status="queued", phase="resume_serial")
                self.fallback(f"CUDA OOM during overlapping fold {worker.fold}")
                for survivor in self.workers:
                    self.stop_worker(survivor)
            elif code is None and problem != "oom":
                # An adopted process has no observable wait status. Resume the
                # last complete epoch only if there is no reported failure.
                progress = read_json(self.run_dir(worker.fold) / "progress.json", {})
                if progress.get("status") == "error":
                    job.update(status="failed", phase="error", exit_code=None)
                else:
                    job.update(status="queued", phase="resume_pending")
            else:
                job.update(status="failed", phase=problem, exit_code=code)
            self.save_workers()

    def benchmark_decision(self):
        decision = read_json(self.decision_path, {})
        if (decision.get("status") == "complete" and decision.get("serial_verified") is True
                and decision.get("gpu_uuid", self.gpu) == self.gpu):
            return decision
        return None

    def admission_threshold(self, decision):
        if self.host == "west_b" or self.fallback_path.exists():
            return None
        if decision is None or decision.get("recommended_parallelism") != 2:
            return None
        headroom = decision.get("secondary_headroom_mib")
        threshold = decision.get("parallel_admission_free_mib")
        if type(headroom) in (int, float) and math.isfinite(headroom) and headroom > 0:
            return RESERVE_MIB + OVERHEAD_MIB + headroom
        if (type(threshold) in (int, float) and math.isfinite(threshold)
                and threshold > RESERVE_MIB + OVERHEAD_MIB):
            return threshold
        return None

    def publish(self, status, *, reason=None):
        active = []
        for worker in self.workers:
            progress = read_json(self.run_dir(worker.fold) / "progress.json", {})
            job = self.jobs[worker.fold]
            phase = "stopping" if worker.stop_requested else progress.get("phase", "starting")
            job.update(status="running", phase=phase)
            active.append({**job, "worker_pid": worker.pid, "progress": progress})
        save_json(self.state_path, {"status": status, "reason": reason, "pid": os.getpid(),
            "host": self.host, "assigned_folds": list(self.folds),
            "updated_at_utc": utc_now(), "gpu_uuid": self.gpu,
            "gpu_free_mib": self.free_mib, "minimum_parallel_free_mib": self.minimum_parallel_free_mib,
            "parallel_mode": "serial_fallback" if self.fallback_path.exists() else (
                "two_slots_admitted" if self.admission_threshold(self.benchmark_decision()) is not None else "serial"),
            "completed": sum(job["status"] == "complete" for job in self.jobs.values()),
            "total": len(self.folds), "current": active[0] if active else None,
            "jobs": list(self.jobs.values()), "active_jobs": active})

    def next_fold(self):
        first = self.folds[0]
        if self.jobs[first]["status"] != "complete":
            return first if not self.workers and self.jobs[first]["status"] == "queued" else None
        active = {worker.fold for worker in self.workers}
        return next((fold for fold, job in self.jobs.items()
                     if job["status"] == "queued" and fold not in active), None)

    def run_lock_available(self, fold):
        path = self.run_dir(fold) / ".training.lock"
        if not path.is_file():
            return True
        with path.open("rb") as run_lock:
            try:
                fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
        return True

    def warmed_up(self, worker):
        path = self.run_dir(worker.fold) / "progress.json"
        try:
            if path.stat().st_mtime < worker.started_at:
                return False
        except FileNotFoundError:
            return False
        progress = read_json(path, {})
        return (progress.get("phase") == "train" and progress.get("batch", 0) >= 2
                and progress.get("optimizer_steps", 0) > 0)

    def run(self):
        self.adopt()
        misses = 0
        stopping_started = None
        while True:
            if self.detaching:
                self.publish("detached", reason="Controller detached; existing trainers continue")
                return 0
            self.collect_finished()
            if self.stopping:
                stopping_started = stopping_started or time.monotonic()
                for worker in self.workers:
                    self.stop_worker(worker)
                self.publish("stopping" if self.workers else "stopped")
                if not self.workers or time.monotonic() - stopping_started >= 120:
                    return 75
                time.sleep(self.poll_seconds)
                continue

            if all(job["status"] == "complete" for job in self.jobs.values()) and not self.workers:
                self.publish("complete")
                return 0
            failed = any(job["status"] == "failed" for job in self.jobs.values())
            if failed and not self.workers:
                self.publish("failed", reason="At least one formal fold did not finish; inspect its queue_train.log")
                return 1

            try:
                self.free_mib, compute_pids = gpu_state(self.gpu)
                misses = 0
            except (OSError, ValueError, subprocess.SubprocessError):
                misses += 1
                self.free_mib, compute_pids = None, set()
            if len(self.workers) == 2:
                if self.free_mib is not None:
                    previous = self.minimum_parallel_free_mib
                    self.minimum_parallel_free_mib = self.free_mib if previous is None else min(previous, self.free_mib)
                low = self.free_mib is not None and self.free_mib < RESERVE_MIB
                if low or misses >= 3:
                    reason = "GPU telemetry unavailable" if misses >= 3 else f"GPU free {self.free_mib} MiB"
                    self.fallback(reason)
                if compute_pids - {worker.pid for worker in self.workers}:
                    self.fallback("Other GPU compute processes appeared during parallel training")
                if self.fallback_path.exists():
                    self.stop_worker(self.workers[1])

            decision = self.benchmark_decision()
            fold = None if failed or decision is None else self.next_fold()
            threshold = self.admission_threshold(decision)
            if (not self.detaching and not self.stopping and fold is not None
                    and self.free_mib is not None and self.run_lock_available(fold)):
                if not self.workers and not compute_pids and self.free_mib > RESERVE_MIB + OVERHEAD_MIB:
                    self.launch(fold)
                elif (len(self.workers) == 1 and threshold is not None and self.free_mib >= threshold
                      and compute_pids == {self.workers[0].pid} and not self.workers[0].stop_requested
                      and self.warmed_up(self.workers[0])):
                    self.launch(fold)
            status = "running" if self.workers else ("waiting_benchmark" if decision is None else "waiting_gpu")
            self.publish(status)
            time.sleep(self.poll_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--host", required=True, choices=("west_b", "west_c"))
    parser.add_argument("--folds", required=True, type=int, choices=TEST_COUNTS, nargs="+")
    parser.add_argument("--gpu", default="0", help="Physical nvidia-smi GPU index or UUID")
    parser.add_argument("--poll-seconds", type=float, default=3)
    args = parser.parse_args()
    if not math.isfinite(args.poll_seconds) or args.poll_seconds <= 0:
        parser.error("--poll-seconds must be positive")
    if len(set(args.folds)) != len(args.folds):
        parser.error("--folds must list each assigned fold once")
    root = args.root.resolve(strict=True)
    python = Path(os.path.abspath(args.python))
    data = args.data_root.resolve(strict=True)
    if not python.is_file() or not (data / "metadata.geojson").is_file():
        parser.error("The Python executable and PASTIS-R metadata must exist")
    with (root / ".v21_queue.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu_uuid = gpu_query(args.gpu, "--query-gpu=uuid")
        queue = Supervisor(root, python, data, gpu_uuid, args.poll_seconds, args.host, args.folds)

        def stop(_signum, _frame):
            queue.stopping = True

        def detach(_signum, _frame):
            queue.detaching = True

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGUSR1, detach)
        raise SystemExit(queue.run())


if __name__ == "__main__":
    main()
