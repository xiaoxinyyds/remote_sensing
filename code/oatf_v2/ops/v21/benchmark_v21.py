#!/usr/bin/env python3
"""Measure isolated and paired OATF-Net V2.1 smoke runs on one GPU."""

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time


RESERVE_MIB = 4096
CUDA_MARGIN_MIB = 512
MIN_GAIN = 1.10
FOLDS = (1, 2)


class TrialError(RuntimeError):
    pass


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_json(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def gpu_state():
    command = [
        "nvidia-smi", "--query-gpu=uuid,name,memory.total,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    output = subprocess.check_output(command, text=True, timeout=5)
    rows = list(csv.reader(output.splitlines(), skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != 5:
        raise TrialError("This benchmark requires one GPU visible in nvidia-smi")
    uuid, name, total, free, utilization = rows[0]
    shm = os.statvfs("/dev/shm")
    return {
        "at_utc": utc_now(), "gpu_uuid": uuid, "gpu_name": name,
        "total_mib": int(total), "free_mib": int(free), "gpu_busy_pct": int(utilization),
        "shm_free_mib": shm.f_bavail * shm.f_frsize // 2**20,
    }


class SmokeRun:
    def __init__(self, args, project, trial_dir, fold):
        self.fold = fold
        self.path = trial_dir / f"fold_{fold}"
        self.path.mkdir()
        self.progress = {}
        self.peak_allocated_mib = 0.0
        command = [
            args.python, "-B", "-u", "train_v2.py", "--device", "cuda",
            "--config", "configs/ours_v21.json", "--data-root", str(args.data_root),
            "--fold", str(fold), "--run-dir", str(self.path), "--epochs", "1",
            "--max-train-batches", str(args.batches), "--max-val-batches", "2",
            "--progress-seconds", "1",
        ]
        self.started = time.monotonic()
        self.finished = None
        with (self.path / "worker.log").open("wb") as log:
            self.process = subprocess.Popen(
                command, cwd=project, stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "2",
                     "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"},
                start_new_session=True,
            )
        self.command = command

    def record_launch(self):
        atomic_json(
            self.path / "launch.json",
            {"pid": self.process.pid, "command": self.command, "at_utc": utc_now()},
        )

    def observe(self):
        progress_path = self.path / "progress.json"
        if progress_path.is_file():
            self.progress = read_json(progress_path)
            self.peak_allocated_mib = max(
                self.peak_allocated_mib, self.progress.get("gpu_peak_allocated_mib", 0.0),
            )
        code = self.process.poll()
        if code is not None and self.finished is None:
            self.finished = time.monotonic()
        return code

    def verify(self, train_batches):
        history = read_json(self.path / "history.json")
        if len(history) != 1 or history[0].get("smoke_run") is not True or history[0].get("epoch") != 1:
            raise TrialError(f"Fold {self.fold} has no completed smoke epoch")
        if self.progress.get("status") != "trained" or not (self.path / "best.pt").is_file():
            raise TrialError(f"Fold {self.fold} did not save a completed smoke checkpoint")
        phases = {
            "train": history[0]["train"],
            "val": history[0]["validation"]["none"],
        }
        for name, count in (("train", train_batches), ("val", 2)):
            phase = phases[name]
            if (phase.get("interrupted") is not False or phase.get("batch_count") != count
                    or phase.get("valid_pixels", 0) <= 0 or phase.get("sample_count") != count * 4
                    or len(set(phase.get("patch_ids", ()))) != count * 4):
                raise TrialError(f"Fold {self.fold} did not complete the expected real {name} batches")
        if phases["train"].get("optimizer_steps", 0) < 1:
            raise TrialError(f"Fold {self.fold} had no successful optimizer updates")
        return {
            "fold": self.fold, "pid": self.process.pid, "run_dir": str(self.path),
            "wall_seconds": round(self.finished - self.started, 3),
            "peak_allocated_mib": round(self.peak_allocated_mib, 2),
            **{
                name: {
                    key: phase[key] for key in (
                        "batch_count", "sample_count", "valid_pixels", "optimizer_steps",
                        "elapsed_seconds", "patch_ids",
                    )
                }
                for name, phase in phases.items()
            },
        }


def stop_own_workers(runs):
    live = [run.process for run in runs if run.process.poll() is None]
    for proc in live:
        proc.terminate()
    deadline = time.monotonic() + 30
    for proc in live:
        try:
            proc.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            # Only signal a live process group created by this benchmark.
            try:
                if os.getpgid(proc.pid) == proc.pid:
                    os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)


def trial(args, project, attempt, tag, folds, *, gpu_uuid, second_required_mib=None):
    trial_dir = attempt / tag
    trial_dir.mkdir()
    runs = []
    baseline = gpu_state()
    minimum_free = baseline["free_mib"]
    minimum_shm = baseline["shm_free_mib"]
    failure = None
    workers = []
    end = time.monotonic()
    start = end
    try:
        if baseline["gpu_uuid"] != gpu_uuid:
            raise TrialError("GPU identity differs from the benchmark device")
        if minimum_free < RESERVE_MIB + CUDA_MARGIN_MIB:
            raise TrialError("Device free memory is insufficient for the PyTorch reserve")
        if minimum_shm < RESERVE_MIB:
            raise TrialError("Less than 4 GiB is available on /dev/shm before launch")
        with (trial_dir / "telemetry.jsonl").open("w", encoding="utf-8", buffering=1) as stream:
            start = time.monotonic()
            runs.append(SmokeRun(args, project, trial_dir, folds[0]))
            runs[-1].record_launch()
            while True:
                codes = [run.observe() for run in runs]
                sample = gpu_state()
                end = time.monotonic()
                if sample["gpu_uuid"] != baseline["gpu_uuid"]:
                    raise TrialError("GPU identity changed during the trial")
                minimum_free = min(minimum_free, sample["free_mib"])
                minimum_shm = min(minimum_shm, sample["shm_free_mib"])
                sample["workers"] = [
                    {
                        "fold": run.fold, "pid": run.process.pid, "returncode": code,
                        **{
                            k: run.progress.get(k)
                            for k in ("status", "phase", "batch", "optimizer_steps", "gpu_peak_allocated_mib")
                        },
                    }
                    for run, code in zip(runs, codes)
                ]
                stream.write(json.dumps(sample, allow_nan=False) + "\n")
                if sample["free_mib"] < RESERVE_MIB:
                    raise TrialError(f"GPU free memory dipped to {sample['free_mib']} MiB")
                if sample["shm_free_mib"] < CUDA_MARGIN_MIB:
                    raise TrialError(f"/dev/shm free memory dipped to {sample['shm_free_mib']} MiB")
                for run, code in zip(runs, codes):
                    if code not in (None, 0):
                        raise TrialError(f"Fold {run.fold} exited {code}; see {run.path / 'worker.log'}")
                if end - start > args.timeout:
                    raise TrialError(f"Trial exceeded {args.timeout}s")
                if len(folds) == 2 and len(runs) == 1:
                    first = runs[0].progress
                    if codes[0] == 0 or first.get("phase") in ("val", "training_complete", "test", "complete"):
                        raise TrialError("First smoke advanced too far for a valid overlap measurement")
                    if first.get("phase") == "train" and first.get("optimizer_steps", 0) >= 1:
                        if sample["free_mib"] < second_required_mib:
                            raise TrialError(
                                f"Staged companion requires {second_required_mib} MiB free; "
                                f"only {sample['free_mib']} MiB remains"
                            )
                        runs.append(SmokeRun(args, project, trial_dir, folds[1]))
                        runs[-1].record_launch()
                if len(codes) == len(folds) and all(code == 0 for code in codes):
                    break
                time.sleep(args.sample_seconds)
        workers = [run.verify(args.batches) for run in runs]
    except (TrialError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        failure = str(error)
    finally:
        stop_own_workers(runs)
    footprints = [run.peak_allocated_mib for run in runs]
    report = {
        "status": "complete" if failure is None else "failed", "reason": failure,
        "started_gpu": baseline, "wall_seconds": round(end - start, 3),
        "minimum_free_mib": minimum_free, "minimum_shm_free_mib": minimum_shm,
        "peak_device_delta_mib": max(baseline["free_mib"] - minimum_free, *footprints) if footprints else 0,
        "runs": workers, "trial_dir": str(trial_dir),
    }
    atomic_json(trial_dir / "measurement.json", report)
    return report


def equivalent_batches(solo, dual):
    for serial, paired in zip(solo, dual):
        for phase in ("train", "val"):
            for field in ("patch_ids", "optimizer_steps", "valid_pixels"):
                if serial[phase][field] != paired[phase][field]:
                    return False
    return True


def handle_term(_signum, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=14)
    parser.add_argument("--timeout", type=int, default=480, help="Seconds per trial")
    parser.add_argument("--sample-seconds", type=float, default=1.0)
    args = parser.parse_args()
    if args.batches < 6 or args.timeout < 1 or not 0.25 <= args.sample_seconds <= 10:
        parser.error("Use at least six batches, a positive timeout, and sample every 0.25–10 seconds")
    root = args.root.resolve()
    project = root / "project_v21"
    args.data_root = args.data_root.resolve(strict=True)
    if not (project / "train_v2.py").is_file() or not (project / "configs/ours_v21.json").is_file():
        parser.error(f"V2.1 project missing at {project}")
    # Preserve the invoked path to a virtual environment's interpreter.
    if "/" in args.python:
        args.python = os.path.abspath(os.path.expanduser(args.python))
    benchmark = root / "benchmark"
    benchmark.mkdir(parents=True, exist_ok=True)
    with (benchmark / "benchmark.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "Another benchmark already holds the lock\n")
        attempt = benchmark / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{os.getpid()}"
        attempt.mkdir()
        path = benchmark / "decision.json"
        decision = {
            "status": "running", "serial_verified": False, "recommended_parallelism": 1,
            "started_at_utc": utc_now(), "attempt_dir": str(attempt), "batches_per_fold": args.batches,
            "train_budget_epochs": 1, "validation_batches_per_fold": 2,
            "minimum_gain": MIN_GAIN, "device_reserve_mib": RESERVE_MIB, "serial": [],
        }
        atomic_json(path, decision)
        signal.signal(signal.SIGTERM, handle_term)
        try:
            gpu_uuid = gpu_state()["gpu_uuid"]
            decision["gpu_uuid"] = gpu_uuid
            for fold in FOLDS:
                report = trial(args, project, attempt, f"solo_{fold}", (fold,), gpu_uuid=gpu_uuid)
                decision["serial"].append(report)
                atomic_json(path, decision)
                if report["status"] != "complete":
                    raise TrialError(f"Solo fold {fold} failed: {report['reason']}")
            decision["serial_verified"] = True
            current = gpu_state()
            if current["gpu_uuid"] != gpu_uuid:
                raise TrialError("GPU identity changed before paired admission")
            per_fold = [report["peak_device_delta_mib"] for report in decision["serial"]]
            needed = RESERVE_MIB + sum(per_fold) + 2 * CUDA_MARGIN_MIB
            decision["parallel_admission"] = {"free_mib": current["free_mib"], "required_mib": needed}
            decision["parallel_admission_free_mib"] = RESERVE_MIB + CUDA_MARGIN_MIB + max(per_fold)
            if current["free_mib"] < needed:
                decision["reason"] = "serial_peaks_leave_insufficient_parallel_headroom"
            else:
                paired = trial(
                    args, project, attempt, "dual", FOLDS, gpu_uuid=gpu_uuid,
                    second_required_mib=RESERVE_MIB + CUDA_MARGIN_MIB + per_fold[1],
                )
                decision["dual"] = paired
                if paired["status"] != "complete":
                    decision["reason"] = "paired_smoke_failed_or_hit_guard"
                elif not equivalent_batches([x["runs"][0] for x in decision["serial"]], paired["runs"]):
                    decision["reason"] = "solo_and_dual_batch_evidence_differs"
                else:
                    solo_seconds = sum(report["wall_seconds"] for report in decision["serial"])
                    speedup = solo_seconds / paired["wall_seconds"]
                    decision.update(serial_wall_seconds=round(solo_seconds, 3), paired_wall_speedup=round(speedup, 4))
                    if speedup >= MIN_GAIN:
                        decision.update(recommended_parallelism=2, reason="validated_parallel_throughput")
                    else:
                        decision["reason"] = "parallel_throughput_gain_below_10_percent"
            decision["status"] = "complete"
        except KeyboardInterrupt:
            decision.update(status="interrupted", reason="benchmark_interrupted")
        except (TrialError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            decision.update(status="failed", reason=str(error))
        decision["finished_at_utc"] = utc_now()
        atomic_json(attempt / "decision.json", decision)
        atomic_json(path, decision)
        print(json.dumps({
            "status": decision["status"], "recommended_parallelism": decision["recommended_parallelism"],
            "reason": decision["reason"], "paired_wall_speedup": decision.get("paired_wall_speedup"),
            "decision": str(path),
        }), flush=True)
        return 0 if decision["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
