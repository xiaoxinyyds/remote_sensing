"""B2/M1 five-fold serial queue with strict, offline-verifiable evidence.

The result root is shared: run directories are RESULT_ROOT/{B2,M1}/fold_N and
queue state is RESULT_ROOT/queue/{b2,m1}. Stopping this queue never kills the
current training child; a later invocation can adopt or resume that exact run.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import threading
import time


FOLDS = (1, 2, 3, 4, 5)
NOTIFY_FOLDS = (2, 4)
VARIANTS = {
    "b2": {"label": "B2", "config": "b2_full_candidate.json"},
    "m1": {"label": "M1", "config": "m1_full_candidate.json"},
}
EXPECTED_EPOCHS = 100
NUM_CLASSES = 19
METRIC_KEYS = ("mIoU", "OA", "macro_F1")
METRIC_TOLERANCE = 1e-4
FAILURE_STATUSES = {"error", "oom", "stopped", "failed"}
RUN_IDENTITY_KEY = "run_identity"
RUN_VARIANT_KEYS = ("variant", "experiment")
RUN_FOLD_KEY = "fold"
TEST_IDS_KEY = "test_ids"
EXPECTED_TEST_IDS_KEY = "expected_test_ids"
TEST_MATRIX_FILE = "test_confusion_matrix.json"
INTEGRATION_CHECKS = (
    "run_config.json must contain run_identity with variant or experiment=B2/M1, fold, "
    "effective_epochs=100, smoke_run=false and explicit null batch limits",
    "last.pt/best.pt must contain matching run_identity; last.epoch=100 and last.best_epoch=best.epoch",
    "test_results.json must contain test_ids and expected_test_ids, with full set equality, "
    "sample counts, best checkpoint path/SHA/epoch and trained_run_identity",
    "run_identity.split_ids_sha256.test must bind expected_test_ids; test_confusion_matrix.json "
    "must be a raw 19x19 nonnegative integer matrix consistent with mIoU/OA/macro_F1",
)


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
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_error_summary(exc, credential_file=None):
    """Bounded diagnostics for state/logs/messages, with credentials removed."""
    text = f"{type(exc).__name__}: {exc}"
    try:
        key = Path(credential_file).read_text(encoding="utf-8").strip() if credential_file else ""
        if key:
            text = text.replace(key, "[REDACTED_SENDKEY]")
    except (OSError, UnicodeError):
        pass
    text = re.sub(r"https://sctapi\.ftqq\.com/[^\s]+", "[REDACTED_PROVIDER_URL]", text)
    text = re.sub(r"\bSCT[A-Za-z0-9_-]{8,256}\b", "[REDACTED_SENDKEY]", text)
    return text.replace("\x00", "")[:800]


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
    path = Path(run_dir) / ".training.lock"
    if not path.exists():
        return False
    try:
        with FileLock(path):
            return False
    except OSError:
        return True


def process_cmdline(pid):
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0 or os.name == "nt":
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


def _resolve_process_path(value, cwd):
    path = Path(value)
    return (path if path.is_absolute() else cwd / path).resolve()


def matching_training_pid(pid, run_dir, project_root, variant):
    """Match this project's script, exact run dir and exact variant config."""
    tokens = process_cmdline(pid)
    if not tokens or os.name == "nt":
        return False
    try:
        cwd = (Path("/proc") / str(pid) / "cwd").resolve(strict=True)
        script = next((token for token in tokens if Path(token).name == "train_experiment.py"), None)
        if script is None:
            return False
        expected_script = Path(project_root) / "train_experiment.py"
        if _resolve_process_path(script, cwd) != expected_script.resolve():
            return False
        directory = _argument(tokens, "--run-dir")
        config = _argument(tokens, "--config")
        if directory is None or config is None:
            return False
        expected_config = Path(project_root) / "configs" / VARIANTS[variant]["config"]
        return (_resolve_process_path(directory, cwd) == Path(run_dir).resolve()
                and _resolve_process_path(config, cwd) == expected_config.resolve())
    except (OSError, ValueError, KeyError):
        return False


def process_started_at(pid):
    if os.name == "nt":
        return None
    try:
        content = (Path("/proc") / str(pid) / "stat").read_text()
        fields = content.rpartition(")")[2].split()
        ticks = int(fields[19])
        boot = next(int(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines()
                    if line.startswith("btime "))
        return boot + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, StopIteration, IndexError):
        return None


def _load_checkpoint(path):
    import torch
    # Only checkpoints in this project's own run directory are trusted.
    return torch.load(Path(path), map_location="cpu", weights_only=False, mmap=True)


def _identity_error(identity, fold, variant):
    if not isinstance(identity, dict):
        return "Missing run_identity"
    label = VARIANTS[variant]["label"]
    present = [key for key in RUN_VARIANT_KEYS if key in identity]
    if not present:
        return "run_identity requires variant or experiment"
    if any(identity.get(key) != label for key in present):
        return "run_identity variant/experiment differs from queue variant"
    expected = {RUN_FOLD_KEY: fold, "effective_epochs": EXPECTED_EPOCHS}
    for key, value in expected.items():
        if key not in identity or identity.get(key) != value or isinstance(identity.get(key), bool):
            return f"Invalid run_identity.{key}"
    if identity.get("smoke_run") is not False:
        return "run_identity.smoke_run must be false"
    for key in ("max_train_batches", "max_val_batches"):
        if key not in identity or identity[key] is not None:
            return f"run_identity.{key} must be explicitly null"
    return None


def training_evidence(run_dir, fold, variant):
    """Strict adapter for full training completion; never infer from a dead PID."""
    run_dir = Path(run_dir)
    progress = read_json(run_dir / "progress.json", {})
    result = {"status": "incomplete", "reason": "Training is not certified complete",
              "progress": progress, "integration_checks": INTEGRATION_CHECKS}
    config = read_json(run_dir / "run_config.json")
    if not isinstance(config, dict):
        return result
    identity = config.get(RUN_IDENTITY_KEY)
    error = _identity_error(identity, fold, variant)
    if error:
        return {**result, "status": "failed", "reason": error}
    for key, expected in (("smoke_run", False), ("effective_epochs", EXPECTED_EPOCHS)):
        if key in config and config[key] != expected:
            return {**result, "status": "failed", "reason": f"run_config.{key} is not formal"}
    if not (run_dir / "last.pt").is_file() or not (run_dir / "best.pt").is_file():
        return result
    last = _load_checkpoint(run_dir / "last.pt")
    if not isinstance(last, dict) or last.get(RUN_IDENTITY_KEY) != identity:
        return {**result, "status": "failed", "reason": "last.pt identity differs from run_config"}
    epoch = last.get("epoch")
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch != EXPECTED_EPOCHS:
        return {**result, "reason": f"last.pt completed epoch is {epoch}, not {EXPECTED_EPOCHS}"}
    best = _load_checkpoint(run_dir / "best.pt")
    best_epoch = best.get("epoch") if isinstance(best, dict) else None
    if (not isinstance(best, dict) or best.get(RUN_IDENTITY_KEY) != identity
            or not isinstance(best_epoch, int) or isinstance(best_epoch, bool)
            or not 1 <= best_epoch <= EXPECTED_EPOCHS):
        return {**result, "status": "failed", "reason": "Invalid best.pt identity/epoch"}
    if last.get("best_epoch") != best_epoch:
        return {**result, "status": "failed", "reason": "best.pt epoch differs from last.pt best_epoch"}
    phase = progress.get("phase") if isinstance(progress, dict) else None
    complete = (isinstance(progress, dict) and progress.get("status") == "complete"
                and phase in {"complete", "test_complete"})
    epoch_boundary = phase == "epoch_complete" and progress.get("epoch") == EXPECTED_EPOCHS
    if not (complete or epoch_boundary):
        return {**result, "reason": "Checkpoint 100 exists but completion progress is absent"}
    return {"status": "complete", "reason": "100 epochs and best checkpoint verified",
            "progress": progress, "run_identity": identity, "best_epoch": best_epoch,
            "best_checkpoint": str((run_dir / "best.pt").resolve()),
            "integration_checks": INTEGRATION_CHECKS}


def _valid_ids(value):
    return (isinstance(value, list) and bool(value)
            and all(isinstance(item, (str, int)) and not isinstance(item, bool)
                    and (not isinstance(item, str) or bool(item)) for item in value)
            and len(set(value)) == len(value))


def _valid_matrix(matrix):
    return (isinstance(matrix, list) and len(matrix) == NUM_CLASSES
            and all(isinstance(row, list) and len(row) == NUM_CLASSES for row in matrix)
            and all(isinstance(value, int) and not isinstance(value, bool) and value >= 0
                    for row in matrix for value in row)
            and sum(sum(row) for row in matrix) > 0)


def metrics_from_confusion_matrix(matrix):
    """Percent metrics from rows=true and columns=predicted counts."""
    if not _valid_matrix(matrix):
        raise ValueError("Expected a nonempty 19x19 nonnegative integer confusion matrix")
    total = sum(sum(row) for row in matrix)
    ious, f1s = [], []
    for index in range(NUM_CLASSES):
        true_positive = matrix[index][index]
        actual = sum(matrix[index])
        predicted = sum(row[index] for row in matrix)
        union = actual + predicted - true_positive
        if union:
            ious.append(true_positive / union)
            f1s.append(2 * true_positive / (actual + predicted))
    return {
        "mIoU": 100.0 * statistics.mean(ious),
        "OA": 100.0 * sum(matrix[i][i] for i in range(NUM_CLASSES)) / total,
        "macro_F1": 100.0 * statistics.mean(f1s),
        "valid_pixels": total,
    }


def validate_test_results(run_dir, fold, variant, training=None):
    """Return a verified full best-checkpoint test report, otherwise None."""
    run_dir = Path(run_dir)
    try:
        training = training or training_evidence(run_dir, fold, variant)
        if training.get("status") != "complete":
            return None
        report = read_json(run_dir / "test_results.json")
        matrix = read_json(run_dir / TEST_MATRIX_FILE)
        if not isinstance(report, dict) or not _valid_matrix(matrix):
            return None
        ids = report.get(TEST_IDS_KEY)
        expected_ids = report.get(EXPECTED_TEST_IDS_KEY)
        if not _valid_ids(ids) or not _valid_ids(expected_ids) or set(ids) != set(expected_ids):
            return None
        identity = training["run_identity"]
        split_hashes = identity.get("split_ids_sha256", {})
        if split_hashes.get("test") != canonical_sha256(expected_ids):
            return None
        best = (run_dir / "best.pt").resolve()
        if report.get("phase") != "test" or Path(report.get("checkpoint", "")).resolve() != best:
            return None
        if (report.get("checkpoint_sha256") != file_sha256(best)
                or report.get("checkpoint_epoch") != training["best_epoch"]
                or report.get("trained_run_identity") != identity):
            return None
        if report.get("sample_count") != len(ids) or report.get("expected_sample_count") != len(expected_ids):
            return None
        if "confusion_matrix" in report and report["confusion_matrix"] != matrix:
            return None
        metrics = report.get("metrics", {})
        if not isinstance(metrics, dict):
            return None
        computed = metrics_from_confusion_matrix(matrix)
        for key in METRIC_KEYS:
            value = metrics.get(key)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not 0 <= value <= 100
                    or not math.isclose(value, computed[key], rel_tol=0, abs_tol=METRIC_TOLERANCE)):
                return None
        if metrics.get("valid_pixels") != computed["valid_pixels"]:
            return None
        return {**report, "confusion_matrix": matrix}
    except (OSError, UnicodeError, ValueError, TypeError, AttributeError):
        return None


def aggregate_results(result_root, variant, folds=FOLDS):
    """Sum verified full-test matrices first; fold mean/std are secondary."""
    result_root = Path(result_root)
    reports, all_ids = [], []
    overall_matrix = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]
    for fold in folds:
        report = validate_test_results(result_root / f"fold_{fold}", fold, variant)
        if report is None:
            raise RuntimeError(f"Fold {fold} has no verified full best-checkpoint test; " + INTEGRATION_CHECKS[-1])
        ids = report[TEST_IDS_KEY]
        if set(all_ids) & set(ids):
            raise RuntimeError("Fold test IDs overlap")
        all_ids.extend(ids)
        for row in range(NUM_CLASSES):
            for column in range(NUM_CLASSES):
                overall_matrix[row][column] += report["confusion_matrix"][row][column]
        reports.append({
            "fold": fold,
            **{f"test_{key}": report["metrics"][key] for key in METRIC_KEYS},
            "sample_count": report["sample_count"],
            "best_epoch": report["checkpoint_epoch"],
            "checkpoint_sha256": report["checkpoint_sha256"],
            "test_ids_sha256": canonical_sha256(ids),
        })
    secondary = {"aggregation": "arithmetic_fold_mean_and_sample_std", "units": "percent_0_to_100"}
    for key in METRIC_KEYS:
        scores = [report[f"test_{key}"] for report in reports]
        secondary[f"fold_mean_{key}"] = statistics.mean(scores)
        secondary[f"fold_sample_std_{key}"] = statistics.stdev(scores) if len(scores) > 1 else None
    result = {
        "variant": VARIANTS[variant]["label"], "variant_id": variant, "status": "complete",
        "created_at_utc": utc_now(), "folds": reports,
        "total_test_samples": len(all_ids), "unique_test_samples": len(set(all_ids)),
        "primary": {"aggregation": "sum_confusion_matrices_then_compute", **metrics_from_confusion_matrix(overall_matrix)},
        "secondary": secondary, "confusion_matrix_file": "overall_confusion_matrix.json",
        "evidence_contract": list(INTEGRATION_CHECKS),
    }
    atomic_json(result_root / "overall_confusion_matrix.json", overall_matrix)
    atomic_json(result_root / "overall_results.json", result)
    return result


class QueueFailure(RuntimeError):
    pass


class QueueStopped(Exception):
    pass


class QueueRunner:
    def __init__(self, project_root, data_root, result_root, variant, *, poll_seconds=30,
                 state_dir=None, credential_file=None, notifier=None,
                 popen_factory=subprocess.Popen, sleep_fn=None, stop_requested=None,
                 preflight_fn=None):
        if variant not in VARIANTS:
            raise ValueError("variant must be b2 or m1")
        self.variant = variant
        self.variant_label = VARIANTS[variant]["label"]
        self.project_root = Path(project_root).resolve()
        self.data_root = Path(data_root).resolve()
        self.result_root = Path(result_root).resolve()
        self.variant_root = self.result_root / self.variant_label
        self.state_dir = Path(state_dir).resolve() if state_dir else self.result_root / "queue" / variant
        self.credential_file = (Path(credential_file) if credential_file
                                else self.project_root / "server/secrets/serverchan_sendkey.txt")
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
        self.current_stage = "starting"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        old_state = read_json(self.state_dir / "state.json", {})
        self.state = {
            "variant": variant, "variant_label": self.variant_label, "queue_pid": os.getpid(),
            "started_at_utc": utc_now(), "status": "starting", "stage": "starting",
            "current_fold": None, "process_pid": None, "done_folds": [],
            "notifications": old_state.get("notifications", {}), "previous_status": old_state.get("status"),
            "result_root": str(self.result_root), "variant_result_root": str(self.variant_root),
            "progress_summary": {},
        }

    def request_stop(self, *unused):
        self._stop_event.set()

    def _check_stop(self):
        if self.stop_requested():
            raise QueueStopped()

    def _write(self, status=None, **details):
        if status:
            self.state["status"] = status
        self.state.update(details, stage=self.current_stage, updated_at_utc=utc_now())
        atomic_json(self.state_dir / "state.json", self.state)

    def _log(self, message):
        line = f"[{utc_now()}] {message}"
        print(line, flush=True)
        with (self.state_dir / "queue.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def _notification_summary(self, value):
        if not isinstance(value, dict):
            return {"status": "unknown"}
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
            pass

    def _init_notifier(self):
        if self.notifier is None:
            sys.path.insert(0, str(self.project_root / "server"))
            from serverchan_notify import ServerChanNotifier
            self.notifier = ServerChanNotifier(self.credential_file, self.state_dir / "notification_outbox.json")

    def _event(self, suffix):
        return f"oatf_b2_m1_{self.variant}_{suffix}"

    def _progress_summary(self, run_dir):
        progress = read_json(Path(run_dir) / "progress.json", {})
        if not isinstance(progress, dict):
            return {}
        keys = ("status", "phase", "epoch", "epochs", "batch", "total_batches", "loss",
                "best_epoch", "best_val_miou", "updated_at_utc")
        return {key: progress[key] for key in keys if key in progress}

    def _preflight(self):
        self._check_stop()
        if self.preflight_fn is not None:
            self.preflight_fn(self.project_root, self.python)
            return
        config = self.project_root / "configs" / VARIANTS[self.variant]["config"]
        required = (self.python, self.project_root / "train_experiment.py", config)
        if any(not path.is_file() for path in required) or not self.data_root.is_dir():
            raise QueueFailure("Preflight requires project venv, train_experiment.py, selected config and data root")

    def _launch(self, fold, stage):
        self.current_stage = stage
        self._preflight()
        self._check_stop()
        run_dir = self.variant_root / f"fold_{fold}"
        run_dir.mkdir(parents=True, exist_ok=True)
        config = (self.project_root / "configs" / VARIANTS[self.variant]["config"]).resolve()
        command = [
            str(self.python), "-B", "train_experiment.py", "--config", str(config),
            "--data-root", str(self.data_root), "--run-dir", str(run_dir.resolve()),
            "--fold", str(fold), "--device", "cuda", "--resume", "auto", "--test-after-training",
        ]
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
        self._write("testing" if stage == "best_test" else "training", process_pid=process.pid)
        self._log(f"{self.variant_label} fold {fold}: launched {stage} PID {process.pid}")
        self._wait_for_child(process, fold, started=started)

    def _wait_tick(self, fold, status):
        self._check_stop()
        self._write(status, current_fold=fold, process_pid=self.current_pid,
                    progress_summary=self._progress_summary(self.variant_root / f"fold_{fold}"))
        self._flush_notifications()
        self.sleep_fn(self.poll_seconds)

    def _new_failure_progress(self, run_dir, started):
        path = Path(run_dir) / "progress.json"
        progress = read_json(path, {})
        if not isinstance(progress, dict) or progress.get("status") not in FAILURE_STATUSES:
            return None
        if started is None or path.stat().st_mtime >= started:
            return progress
        return None

    def _wait_for_child(self, process, fold, *, started):
        run_dir = self.variant_root / f"fold_{fold}"
        while True:
            self._check_stop()
            code = process.poll()
            failure = self._new_failure_progress(run_dir, started)
            if failure:
                raise QueueFailure(f"Fold {fold} child reported {failure['status']}; inspect {run_dir / 'launcher.log'}")
            if code is not None:
                if code != 0:
                    raise QueueFailure(f"Fold {fold} child exited with code {code}; no automatic duplicate restart")
                break
            self._wait_tick(fold, self.state["status"])
        self.current_process = None
        self.current_pid = None
        self._write(process_pid=None)
        if probe_training_lock(run_dir):
            raise QueueFailure("Child exited but this run's training lock remains held")

    def _wait_existing(self, fold):
        run_dir = self.variant_root / f"fold_{fold}"
        pid_path = run_dir / "launcher.pid"
        try:
            pid = int(pid_path.read_text().strip()) if pid_path.is_file() else None
        except (OSError, ValueError):
            pid = None
        matched = pid is not None and matching_training_pid(pid, run_dir, self.project_root, self.variant)
        held = probe_training_lock(run_dir)
        if not matched and not held:
            return False
        self.current_pid = pid if matched else None
        started = process_started_at(pid) if matched else time.time()
        self._log(f"{self.variant_label} fold {fold}: adopting an exact matching active run")
        while matched or held:
            self._check_stop()
            failure = self._new_failure_progress(run_dir, started)
            if failure:
                raise QueueFailure(f"Existing fold {fold} reported {failure['status']}")
            self._wait_tick(fold, "waiting_existing")
            matched = pid is not None and matching_training_pid(pid, run_dir, self.project_root, self.variant)
            held = probe_training_lock(run_dir)
        self.current_pid = None
        self._write(process_pid=None)
        progress = read_json(run_dir / "progress.json", {})
        if isinstance(progress, dict) and progress.get("status") in FAILURE_STATUSES:
            raise QueueFailure(f"Existing fold {fold} ended with status {progress['status']}")
        return True

    def _complete_fold(self, fold, report):
        if fold not in self.state["done_folds"]:
            self.state["done_folds"].append(fold)
        self._write("fold_complete", process_pid=None, progress_summary={
            **{f"test_{key}": report["metrics"][key] for key in METRIC_KEYS},
            "best_epoch": report["checkpoint_epoch"], "sample_count": report["sample_count"],
        })
        self._log(f"{self.variant_label} fold {fold}: verified full best-checkpoint test")
        if fold in NOTIFY_FOLDS:
            metrics = "\n\n".join(f"测试{key}：{report['metrics'][key]:.6f}%" for key in METRIC_KEYS)
            self._notify(self._event(f"fold_{fold}_complete"), f"{self.variant_label} 第{fold}折完成", (
                f"变体：{self.variant_label}\n\n第{fold}折100轮训练和完整测试已完成。\n\n{metrics}\n\n"
                f"最佳验证epoch：{report['checkpoint_epoch']}；测试样本：{report['sample_count']}。\n\n"
                f"接下来自动运行第{fold + 1}折。\n\n结果目录：{self.variant_root / f'fold_{fold}'}"))

    def _run_fold(self, fold):
        self.current_fold = fold
        self.current_stage = "checking"
        self._write("checking", current_fold=fold, process_pid=None)
        run_dir = self.variant_root / f"fold_{fold}"
        had_existing = self._wait_existing(fold)
        self.current_stage = "training_evidence"
        evidence = training_evidence(run_dir, fold, self.variant)
        if evidence["status"] == "failed":
            raise QueueFailure(f"Fold {fold}: {evidence['reason']}")
        if evidence["status"] != "complete":
            if had_existing:
                raise QueueFailure(f"Fold {fold} active run ended without certified completion: {evidence['reason']}")
            self._launch(fold, "training")
            self.current_stage = "training_evidence"
            evidence = training_evidence(run_dir, fold, self.variant)
            if evidence["status"] != "complete":
                raise QueueFailure(f"Fold {fold} training evidence rejected: {evidence['reason']}")
        self.current_stage = "test_evidence"
        report = validate_test_results(run_dir, fold, self.variant, evidence)
        if report is None:
            self._launch(fold, "best_test")
            self.current_stage = "training_evidence"
            evidence = training_evidence(run_dir, fold, self.variant)
            self.current_stage = "test_evidence"
            report = validate_test_results(run_dir, fold, self.variant, evidence)
        if report is None:
            raise QueueFailure(f"Fold {fold} test evidence rejected; check best SHA, test IDs and complete coverage")
        self.current_stage = "fold_complete"
        self._complete_fold(fold, report)

    def run(self):
        try:
            with FileLock(self.state_dir / ".queue.lock"):
                self._init_notifier()
                self.current_stage = "running"
                self._write("running")
                self._log(f"{self.variant_label}-only serial queue started; no foreign process will be adopted")
                try:
                    for fold in FOLDS:
                        self._check_stop()
                        self._run_fold(fold)
                    self.current_stage = "aggregate"
                    summary = aggregate_results(self.variant_root, self.variant)
                    self._flush_notifications()
                    self.current_stage = "complete"
                    self._write("complete", current_fold=None, process_pid=None,
                                overall_results=str(self.variant_root / "overall_results.json"),
                                overall_mIoU=summary["primary"]["mIoU"], overall_OA=summary["primary"]["OA"],
                                overall_macro_F1=summary["primary"]["macro_F1"])
                    primary = "\n\n".join(f"五折累计混淆矩阵{key}：{summary['primary'][key]:.6f}%"
                                           for key in METRIC_KEYS)
                    secondary = "\n\n".join(
                        f"折均值{key}：{summary['secondary'][f'fold_mean_{key}']:.6f}% "
                        f"(样本标准差 {summary['secondary'][f'fold_sample_std_{key}']:.6f})" for key in METRIC_KEYS)
                    self._notify(self._event("fold_5_complete"), f"{self.variant_label} 五折训练全部完成", (
                        f"变体：{self.variant_label}\n\n五折100轮训练与完整测试均已完成。\n\n{primary}\n\n"
                        f"{secondary}\n\n完整结果：{self.variant_root / 'overall_results.json'}"))
                    self._log("All five folds verified; overall results saved")
                    return 0
                except QueueStopped:
                    self.current_stage = "queue_stopped"
                    self._write("queue_stopped", process_pid=self.current_pid,
                                message="Only the queue stopped; current child and notification worker remain")
                    self._log("Queue stopped without terminating the current child")
                    return 0
                except Exception as exc:
                    summary = safe_error_summary(exc, self.credential_file)
                    failed_stage = self.current_stage
                    self.current_stage = "failed"
                    self._write("failed", process_pid=self.current_pid, failed_stage=failed_stage,
                                error_type=type(exc).__name__, message=summary)
                    self._log(f"Queue failed at fold={self.current_fold}, stage={failed_stage}: {summary}")
                    event = self._event("queue_error_fold_%s_%s" % (
                        self.current_fold, canonical_sha256({"type": type(exc).__name__, "message": summary})[:16]))
                    self._notify(event, f"{self.variant_label} 队列异常：第{self.current_fold}折", (
                        f"变体：{self.variant_label}\n\n折：{self.current_fold}\n\n阶段：{failed_stage}\n\n"
                        f"错误摘要：{summary}\n\n队列已停止自动推进；当前子进程未被强行终止。\n\n"
                        f"结果目录：{self.variant_root}\n\n队列日志：{self.state_dir / 'queue.log'}"))
                    return 1
        except OSError as exc:
            print(f"Queue lock unavailable ({type(exc).__name__}); this variant may already be active.",
                  file=sys.stderr, flush=True)
            return 2


def build_parser():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=tuple(VARIANTS))
    parser.add_argument("--project-root", type=Path, default=project)
    parser.add_argument("--data-root", type=Path, default=Path("/root/autodl-tmp/remote_sensing/datasets/PASTIS-R"))
    parser.add_argument("--result-root", type=Path, default=Path("/root/autodl-tmp/remote_sensing/results/oatf_b2_m1"))
    parser.add_argument("--poll-seconds", type=float, default=30)
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("--credential-file", type=Path)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    queue = QueueRunner(args.project_root, args.data_root, args.result_root, args.variant,
                        poll_seconds=args.poll_seconds, state_dir=args.state_dir,
                        credential_file=args.credential_file)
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
