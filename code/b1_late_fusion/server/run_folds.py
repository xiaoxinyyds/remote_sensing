"""Serial B1-only five-fold queue, adopting an existing fold without stopping it.

Run with the project's Python. Training source files are never modified here.
Only trusted checkpoints produced by this project are loaded for completion
verification. SIGINT/SIGTERM stop this queue, leaving its current child alive.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import threading
import time


FOLDS = (1, 2, 3, 4, 5)
NOTIFY_FOLDS = (2, 4, 5)
FAILURE_STATUSES = {"error", "oom", "stopped", "failed"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class FileLock:
    def __init__(self, path):
        self.path = Path(path)
        self.stream = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self.stream.seek(0)
                if not self.stream.read(1):
                    self.stream.write(b"0")
                    self.stream.flush()
                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.stream.close()
            self.stream = None
            raise
        return self

    def __exit__(self, *unused):
        if self.stream is not None:
            self.stream.close()
            self.stream = None


def probe_training_lock(run_dir):
    """True means another process holds the run's writer lock."""
    path = Path(run_dir) / ".training.lock"
    if not path.exists():
        return False
    try:
        with FileLock(path):
            return False
    except OSError:
        return True


def process_cmdline(pid):
    if not isinstance(pid, int) or pid <= 0 or os.name == "nt":
        return None
    try:
        raw = (Path("/proc") / str(pid) / "cmdline").read_bytes()
        return [item.decode("utf-8", errors="replace") for item in raw.split(b"\0") if item]
    except (OSError, ValueError):
        return None


def _argument(tokens, name):
    for index, token in enumerate(tokens):
        if token == name and index + 1 < len(tokens):
            return tokens[index + 1]
        if token.startswith(name + "="):
            return token[len(name) + 1:]
    return None


def matching_training_pid(pid, run_dir, project_root):
    """Verify an exact run-dir and this project's train_b1.py, never PID alone."""
    tokens = process_cmdline(pid)
    if not tokens:
        return False
    try:
        cwd = (Path("/proc") / str(pid) / "cwd").resolve(strict=True)
        script = next((token for token in tokens if Path(token).name == "train_b1.py"), None)
        if script is None:
            return False
        script_path = Path(script)
        script_path = script_path if script_path.is_absolute() else cwd / script_path
        if script_path.resolve() != (Path(project_root) / "train_b1.py").resolve():
            return False
        directory = _argument(tokens, "--run-dir")
        if directory is None:
            return False
        candidate = Path(directory)
        candidate = candidate if candidate.is_absolute() else cwd / candidate
        return candidate.resolve() == Path(run_dir).resolve()
    except (OSError, ValueError):
        return False


def process_started_at(pid):
    """Linux process start time, so an old progress error is not blamed on resume."""
    if os.name == "nt":
        return None
    try:
        content = (Path("/proc") / str(pid) / "stat").read_text()
        fields = content.rpartition(")")[2].split()
        ticks = int(fields[19])  # field22; fields begins with field3 (state).
        boot = next(int(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines() if line.startswith("btime "))
        return boot + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, StopIteration, IndexError):
        return None


def _load_checkpoint(path):
    import torch
    # Only this project's trusted last.pt/best.pt, never arbitrary external pickle.
    return torch.load(Path(path), map_location="cpu", weights_only=False, mmap=True)


def _identity_error(identity, fold):
    if not isinstance(identity, dict):
        return "Missing run_identity"
    expected = {"baseline": "B1-late", "experiment_fold": fold, "smoke_run": False, "effective_epochs": 100}
    for key, value in expected.items():
        if identity.get(key) != value:
            return f"Invalid run_identity.{key}"
    if identity.get("max_train_batches") is not None or identity.get("max_val_batches") is not None:
        return "Partial/smoke epoch limits cannot certify a formal fold"
    return None


def training_evidence(run_dir, fold):
    """Certify 100 complete train+validation epochs, never merely a dead PID."""
    run_dir = Path(run_dir)
    progress = read_json(run_dir / "progress.json", {})
    result = {"status": "incomplete", "reason": "Training is not certified complete", "progress": progress}
    config = read_json(run_dir / "run_config.json")
    if config is None:
        return result
    identity = config.get("run_identity")
    error = _identity_error(identity, fold)
    if error:
        return {**result, "status": "failed", "reason": error}
    if config.get("smoke_run", False) or config.get("effective_epochs", 100) != 100:
        return {**result, "status": "failed", "reason": "Run configuration is not a full 100-epoch experiment"}
    if not (run_dir / "last.pt").is_file() or not (run_dir / "best.pt").is_file():
        return result
    checkpoint = _load_checkpoint(run_dir / "last.pt")
    if checkpoint.get("run_identity") != identity:
        return {**result, "status": "failed", "reason": "last.pt identity differs from run_config"}
    epoch = checkpoint.get("epoch")
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch != 100:
        return {**result, "reason": f"last.pt has completed epoch {epoch}, not 100"}
    best = _load_checkpoint(run_dir / "best.pt")
    best_epoch = best.get("epoch")
    if best.get("run_identity") != identity or not isinstance(best_epoch, int) or not 1 <= best_epoch <= 100:
        return {**result, "status": "failed", "reason": "Invalid best.pt identity/epoch"}
    if checkpoint.get("best_epoch") != best_epoch:
        return {**result, "status": "failed", "reason": "best.pt epoch differs from last.pt best_epoch"}
    # evaluate-only changes progress.epoch to BEST epoch. last.pt remains the
    # authority for training completion; do not demand progress.epoch==100 here.
    phase = progress.get("phase")
    complete_progress = progress.get("status") == "complete" and phase in {"complete", "test_complete"}
    epoch_boundary = phase == "epoch_complete" and progress.get("epoch") == 100
    if not (complete_progress or epoch_boundary):
        return {**result, "reason": "Checkpoint100 exists but completion progress needs recovery", "run_identity": identity}
    return {"status": "complete", "reason": "100 complete epochs and best checkpoint verified", "progress": progress,
            "run_identity": identity, "best_epoch": best_epoch,
            "best_checkpoint": str((run_dir / "best.pt").resolve())}


def validate_test_results(run_dir, fold, training=None):
    """Return a full verified best-checkpoint test report, or None if stale/missing."""
    run_dir = Path(run_dir)
    training = training or training_evidence(run_dir, fold)
    if training.get("status") != "complete":
        return None
    report = read_json(run_dir / "test_results.json")
    ids = read_json(run_dir / "split_patch_ids.json")
    if not isinstance(report, dict) or not isinstance(ids, dict) or not isinstance(ids.get("test"), list):
        return None
    test_ids = ids["test"]
    if not test_ids or len(set(test_ids)) != len(test_ids):
        return None
    identity = training["run_identity"]
    if identity.get("split_ids_sha256", {}).get("test") != canonical_sha256(test_ids):
        return None
    best = (run_dir / "best.pt").resolve()
    if report.get("phase") != "test" or Path(report.get("checkpoint", "")).resolve() != best:
        return None
    if report.get("checkpoint_sha256") != file_sha256(best) or report.get("checkpoint_epoch") != training["best_epoch"]:
        return None
    if report.get("trained_run_identity") != identity:
        return None
    if report.get("sample_count") != len(test_ids) or report.get("expected_sample_count") != len(test_ids):
        return None
    matrix = report.get("confusion_matrix")
    if not isinstance(matrix, list) or len(matrix) != 19 or any(not isinstance(row, list) or len(row) != 19 for row in matrix):
        return None
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for row in matrix for x in row):
        return None
    metrics = report.get("metrics", {})
    if any(isinstance(metrics.get(key), bool) or not isinstance(metrics.get(key), (int, float))
           or not math.isfinite(metrics[key]) or not 0 <= metrics[key] <= 100 for key in ("mIoU", "OA")):
        return None
    if metrics.get("valid_pixels") != sum(sum(row) for row in matrix):
        return None
    return report


def aggregate_results(result_root, folds=FOLDS):
    """Sum full-test confusion matrices; also report fold mean/sample std."""
    result_root = Path(result_root)
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "src"))
    import torch
    from oatf.training.metrics import ConfusionMatrix
    matrix = ConfusionMatrix()
    reports, all_ids = [], []
    for fold in folds:
        run_dir = result_root / f"fold_{fold}"
        report = validate_test_results(run_dir, fold)
        if report is None:
            raise RuntimeError(f"Fold {fold} has no verified full best-checkpoint test")
        ids = read_json(run_dir / "split_patch_ids.json")["test"]
        if set(all_ids) & set(ids):
            raise RuntimeError("Fold test patch IDs overlap")
        all_ids.extend(ids)
        matrix.matrix += torch.tensor(report["confusion_matrix"], dtype=torch.int64)
        reports.append({"fold": fold, "test_mIoU": report["metrics"]["mIoU"], "test_OA": report["metrics"]["OA"],
                        "sample_count": report["sample_count"], "best_epoch": report["checkpoint_epoch"],
                        "checkpoint_sha256": report["checkpoint_sha256"]})
    scores = [report["test_mIoU"] for report in reports]
    result = {"baseline": "B1-late", "status": "complete", "created_at_utc": utc_now(), "folds": reports,
              "total_test_samples": len(all_ids), "unique_test_samples": len(set(all_ids)),
              "primary": {"aggregation": "sum_confusion_matrices_then_compute", **matrix.compute()},
              "secondary": {"aggregation": "arithmetic_fold_mean_and_sample_std", "fold_mean_mIoU": statistics.mean(scores),
                            "fold_sample_std_mIoU": statistics.stdev(scores) if len(scores) > 1 else None,
                            "units": "percent_0_to_100"},
              "confusion_matrix_file": "overall_confusion_matrix.json"}
    atomic_json(result_root / "overall_confusion_matrix.json", matrix.matrix.tolist())
    atomic_json(result_root / "overall_results.json", result)
    return result


class QueueFailure(RuntimeError):
    pass


class QueueStopped(Exception):
    pass


class QueueRunner:
    def __init__(self, project_root, data_root, result_root, *, poll_seconds=30,
                 state_dir=None, credential_file=None, notifier=None,
                 popen_factory=subprocess.Popen, sleep_fn=None, stop_requested=None,
                 preflight_fn=None):
        self.project_root = Path(project_root).resolve()
        self.data_root = Path(data_root).resolve()
        self.result_root = Path(result_root).resolve()
        self.state_dir = Path(state_dir).resolve() if state_dir else self.result_root / "queue"
        self.credential_file = Path(credential_file) if credential_file else self.project_root / "server/secrets/serverchan_sendkey.txt"
        if poll_seconds <= 0:
            raise ValueError("poll_seconds must be positive")
        self.poll_seconds = poll_seconds
        self.python = self.project_root / ".venv/bin/python"
        self.popen_factory = popen_factory
        self._stop_event = threading.Event()
        self.sleep_fn = sleep_fn or self._stop_event.wait
        self.stop_requested = stop_requested or self._stop_event.is_set
        self.preflight_fn = preflight_fn
        self.notifier = notifier
        self.current_process = None
        self.current_pid = None
        self.current_fold = None
        self.state_dir.mkdir(parents=True, exist_ok=True)
        old_state = read_json(self.state_dir / "state.json", {})
        self.state = {"baseline": "B1-late", "queue_pid": os.getpid(), "started_at_utc": utc_now(),
                      "status": "starting", "current_fold": None, "process_pid": None,
                      "done_folds": [], "notifications": old_state.get("notifications", {}),
                      "previous_status": old_state.get("status"), "result_root": str(self.result_root),
                      "progress_summary": {}}

    def request_stop(self, *unused):
        self._stop_event.set()

    def _check_stop(self):
        if self.stop_requested():
            raise QueueStopped()

    def _write(self, status=None, **details):
        if status:
            self.state["status"] = status
        self.state.update(details)
        self.state["updated_at_utc"] = utc_now()
        atomic_json(self.state_dir / "state.json", self.state)

    def _log(self, message):
        line = f"[{utc_now()}] {message}"
        print(line, flush=True)
        with (self.state_dir / "queue.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def _notification_summary(self, value):
        if not isinstance(value, dict):
            return {"status": "unknown"}
        # Provider output only; do not persist URLs, keys or arbitrary exceptions.
        return {key: value[key] for key in ("status", "event_id", "attempts", "next_retry_at") if key in value}

    def _notify(self, event_id, title, description):
        try:
            result = self.notifier.notify(event_id, title, description)
            self.state["notifications"][event_id] = self._notification_summary(result)
        except Exception as exc:
            self.state["notifications"][event_id] = {"status": "pending", "error_type": type(exc).__name__}
        self._write()

    def _flush_notifications(self):
        try:
            self.notifier.flush_pending()
        except Exception:
            pass  # Notification transport cannot stop GPU work.

    def _init_notifier(self):
        if self.notifier is None:
            sys.path.insert(0, str(self.project_root / "server"))
            from serverchan_notify import ServerChanNotifier
            self.notifier = ServerChanNotifier(self.credential_file, self.state_dir / "notification_outbox.json")

    def _progress_summary(self, run_dir):
        progress = read_json(Path(run_dir) / "progress.json", {})
        return {key: progress[key] for key in ("status", "phase", "epoch", "epochs", "batch", "total_batches", "loss",
                                               "best_epoch", "best_val_miou", "updated_at_utc") if key in progress}

    def _preflight(self):
        self._check_stop()
        if self.preflight_fn is not None:
            self.preflight_fn(self.project_root, self.python)
            return
        checked = subprocess.run([str(self.python), "-B", "tools/check_b1_preflight.py"], cwd=self.project_root,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        if checked.returncode != 0:
            raise QueueFailure("GPU preflight check failed before starting the next child; inspect server preflight reports")
        self._log(checked.stdout.strip())

    def _launch(self, fold, *, evaluate):
        self._preflight()
        self._check_stop()
        run_dir = self.result_root / f"fold_{fold}"
        run_dir.mkdir(parents=True, exist_ok=True)
        command = [str(self.python), "-B", "-u", "train_b1.py", "--config", "configs/b1_late_fusion.json",
                   "--data-root", str(self.data_root), "--run-dir", str(run_dir), "--fold", str(fold), "--device", "cuda"]
        command += ["--evaluate-only", "--checkpoint", "best"] if evaluate else ["--resume", "auto"]
        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "4")
        env.setdefault("MKL_NUM_THREADS", "4")
        env["PYTHONUNBUFFERED"] = "1"
        options = {"cwd": self.project_root, "env": env, "stdin": subprocess.DEVNULL,
                   "stderr": subprocess.STDOUT}
        if os.name == "nt":
            options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        else:
            options["start_new_session"] = True
        started = time.time()
        with (run_dir / "launcher.log").open("ab", buffering=0) as log:
            process = self.popen_factory(command, stdout=log, **options)
        (run_dir / "launcher.pid").write_text(str(process.pid) + "\n", encoding="ascii")
        self.current_process = process
        self.current_pid = process.pid
        self._write("evaluating" if evaluate else "training", process_pid=process.pid, child_mode="test" if evaluate else "train")
        self._log(f"Fold {fold}: launched {'best-checkpoint test' if evaluate else 'training/resume'} PID {process.pid}")
        self._wait_for_child(process, fold, started=started)

    def _wait_tick(self, fold, status):
        self._check_stop()
        self._write(status, current_fold=fold, process_pid=self.current_pid,
                    progress_summary=self._progress_summary(self.result_root / f"fold_{fold}"))
        self._flush_notifications()
        self.sleep_fn(self.poll_seconds)

    def _new_failure_progress(self, run_dir, started):
        path = Path(run_dir) / "progress.json"
        progress = read_json(path, {})
        if progress.get("status") not in FAILURE_STATUSES:
            return None
        if started is None or path.stat().st_mtime >= started:
            return progress
        return None

    def _wait_for_child(self, process, fold, *, started):
        run_dir = self.result_root / f"fold_{fold}"
        while True:
            self._check_stop()
            code = process.poll()
            failure = self._new_failure_progress(run_dir, started)
            if failure:
                raise QueueFailure(f"Fold {fold} child reported {failure['status']}; inspect {run_dir / 'console.log'}")
            if code is not None:
                if code != 0:
                    raise QueueFailure(f"Fold {fold} child exited with code {code}; queue will not silently restart it")
                break
            self._wait_tick(fold, self.state["status"])
        self.current_process = None
        self.current_pid = None
        self._write(process_pid=None)
        if probe_training_lock(run_dir):
            raise QueueFailure("Child exited but the run lock remains held by another process")

    def _wait_existing(self, fold):
        run_dir = self.result_root / f"fold_{fold}"
        pid_path = run_dir / "launcher.pid"
        try:
            pid = int(pid_path.read_text().strip()) if pid_path.is_file() else None
        except (OSError, ValueError):
            pid = None
        matched = pid is not None and matching_training_pid(pid, run_dir, self.project_root)
        held = probe_training_lock(run_dir)
        if not matched and not held:
            return False
        self.current_pid = pid if matched else None
        started = process_started_at(pid) if matched else time.time()
        self._log(f"Fold {fold}: adopting {'verified PID ' + str(pid) if matched else 'the active run lock; PID unconfirmed'}")
        while matched or held:
            self._check_stop()
            failure = self._new_failure_progress(run_dir, started)
            if failure:
                raise QueueFailure(f"Existing fold {fold} reported {failure['status']}")
            self._wait_tick(fold, "waiting_existing")
            matched = pid is not None and matching_training_pid(pid, run_dir, self.project_root)
            held = probe_training_lock(run_dir)
        self.current_pid = None
        self._write(process_pid=None)
        progress = read_json(run_dir / "progress.json", {})
        if progress.get("status") in FAILURE_STATUSES:
            raise QueueFailure(f"Existing fold {fold} ended with status {progress['status']}")
        return True

    def _complete_fold(self, fold, report):
        if fold not in self.state["done_folds"]:
            self.state["done_folds"].append(fold)
        self._write("fold_complete", process_pid=None,
                    progress_summary={"test_mIoU": report["metrics"]["mIoU"], "test_OA": report["metrics"]["OA"],
                                      "best_epoch": report["checkpoint_epoch"], "sample_count": report["sample_count"]})
        self._log(f"Fold {fold}: full best-checkpoint test verified, mIoU={report['metrics']['mIoU']:.6f}%, OA={report['metrics']['OA']:.6f}%")
        if fold in (2, 4):
            next_step = f"接下来自动运行第{fold + 1}折。" if fold < 5 else "五折全部完成，即将汇总五折混淆矩阵。"
            self._notify(f"b1_fold_{fold}_complete", f"B1 第{fold}折完成", (
                f"第{fold}折100轮训练和完整测试已完成。\n\n"
                f"测试mIoU：{report['metrics']['mIoU']:.6f}%\n\n测试OA：{report['metrics']['OA']:.6f}%\n\n"
                f"最佳验证epoch：{report['checkpoint_epoch']}；测试样本：{report['sample_count']}。\n\n"
                f"{next_step}\n\n结果目录：{self.result_root / f'fold_{fold}'}"))

    def _run_fold(self, fold):
        self.current_fold = fold
        self._write("checking", current_fold=fold, process_pid=None)
        run_dir = self.result_root / f"fold_{fold}"
        had_existing = self._wait_existing(fold)
        evidence = training_evidence(run_dir, fold)
        if evidence["status"] == "failed":
            raise QueueFailure(f"Fold {fold}: {evidence['reason']}")
        if evidence["status"] != "complete":
            if had_existing:
                raise QueueFailure(f"Fold {fold} process ended without certified 100-epoch completion: {evidence['reason']}")
            # An explicit new queue invocation can resume a previous failed/stopped
            # run. A failure observed DURING this invocation always stops it.
            self._launch(fold, evaluate=False)
            evidence = training_evidence(run_dir, fold)
            if evidence["status"] != "complete":
                raise QueueFailure(f"Fold {fold} training ended without full completion evidence: {evidence['reason']}")
        report = validate_test_results(run_dir, fold, evidence)
        if report is None:
            self._launch(fold, evaluate=True)
            evidence = training_evidence(run_dir, fold)
            report = validate_test_results(run_dir, fold, evidence)
        if report is None:
            raise QueueFailure(f"Fold {fold} test exited without verified full coverage and best-checkpoint identity")
        self._complete_fold(fold, report)

    def run(self):
        try:
            with FileLock(self.state_dir / ".queue.lock"):
                self._init_notifier()
                self._write("running")
                self._log("B1-only serial queue started; existing training will be adopted, never killed")
                try:
                    for fold in FOLDS:
                        self._check_stop()
                        self._run_fold(fold)
                    summary = aggregate_results(self.result_root)
                    self._flush_notifications()
                    self._write("complete", current_fold=None, process_pid=None,
                                overall_results=str(self.result_root / "overall_results.json"),
                                overall_mIoU=summary["primary"]["mIoU"], overall_OA=summary["primary"]["OA"])
                    self._notify("b1_fold_5_complete", "B1 五折训练全部完成", (
                        f"五折100轮训练与完整测试均已完成。\n\n"
                        f"累计混淆矩阵mIoU：{summary['primary']['mIoU']:.6f}%\n\n"
                        f"累计OA：{summary['primary']['OA']:.6f}%\n\n"
                        f"完整结果：{self.result_root / 'overall_results.json'}"))
                    self._log("All five folds have complete verified tests; overall results saved")
                    return 0
                except QueueStopped:
                    self._write("queue_stopped", process_pid=self.current_pid,
                                message="Only the queue stopped; the current training/evaluation process was left running")
                    self._log("Queue stopped; current child was left running and can be adopted on restart")
                    return 0
                except Exception as exc:
                    self._write("failed", process_pid=self.current_pid, error_type=type(exc).__name__, message=str(exc))
                    self._log(f"Queue failed: {exc}")
                    event = f"b1_queue_error_fold_{self.current_fold}_{canonical_sha256({'type': type(exc).__name__, 'message': str(exc)})[:16]}"
                    self._notify(event, f"B1 队列异常：第{self.current_fold}折", (
                        f"队列已停止自动推进，没有改变batch或删除日期。\n\n折：{self.current_fold}；异常：{type(exc).__name__}。\n\n"
                        f"请检查：{self.state_dir / 'queue.log'}\n\n当前进程没有被队列强行终止。"))
                    return 1
        except OSError as exc:
            print(f"Queue lock unavailable ({type(exc).__name__}); another queue may be active.", file=sys.stderr, flush=True)
            return 2


def build_parser():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=project)
    parser.add_argument("--data-root", type=Path, default=Path("/root/autodl-tmp/remote_sensing/datasets/PASTIS-R"))
    parser.add_argument("--result-root", type=Path, default=Path("/root/autodl-tmp/remote_sensing/results/b1_late"))
    parser.add_argument("--poll-seconds", type=float, default=30)
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("--credential-file", type=Path)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    queue = QueueRunner(args.project_root, args.data_root, args.result_root, poll_seconds=args.poll_seconds,
                        state_dir=args.state_dir, credential_file=args.credential_file)
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for sig in previous:
            signal.signal(sig, queue.request_stop)
        return queue.run()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
