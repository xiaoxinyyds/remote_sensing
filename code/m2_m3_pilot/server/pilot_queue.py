"""Run every fixed-holdout pilot setting once, serially and fail closed."""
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
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(tmp, path)


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def implementation_fingerprint():
    from oatf.pilot.training import implementation_fingerprint as implementation
    return implementation()


def runtime_signature():
    from oatf.pilot.training import runtime_signature as signature
    return signature()


def load_checkpoint(path):
    import torch
    value = torch.load(Path(path), map_location="cpu", weights_only=False)
    if value.get("checkpoint_version") != 1:
        raise ValueError("Unsupported checkpoint version")
    return value


class FileLock:
    """A persistent inode and a kernel lock; stale PID text never owns a lock."""
    def __init__(self, path):
        self.path = Path(path); self.stream = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self.stream.seek(0)
                if not self.stream.read(1):
                    self.stream.write(b"0"); self.stream.flush()
                self.stream.seek(0); msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.stream.close()
            raise RuntimeError(f"Another controller owns {self.path}") from exc
        return self

    def __exit__(self, *args):
        if self.stream is not None:
            if os.name == "nt":
                import msvcrt
                self.stream.seek(0); msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            self.stream.close()


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=["m2", "m3"], required=True)
    p.add_argument("--plan", type=Path, default=PROJECT / "configs/pilot_plan.json")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--result-root", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--queue-dir", type=Path)
    p.add_argument("--preflight-each", action="store_true", help="Refresh each GPU capacity certificate before its job")
    p.add_argument("--dry-run", action="store_true")
    return p


def selected_configs(args):
    plan = read_json(args.plan)
    if plan.get("schema_version") != 1 or not plan.get("protocol_id"):
        raise ValueError("Expected a version-1 plan with protocol_id")
    paths = plan["suites"][args.suite]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("Pilot plan must contain unique config paths")
    configs = []
    for value in paths:
        path = Path(value)
        path = path if path.is_absolute() else PROJECT / path
        config = read_json(path)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", config.get("experiment", "")):
            raise ValueError("Unsafe experiment output name")
        if config.get("training", {}).get("batch_size") != 4:
            raise ValueError("The pilot requires the certified physical batch size 4")
        configs.append((path.resolve(), config))
    if len({c["experiment"] for _, c in configs}) != len(configs):
        raise ValueError("Experiment output names collide")
    return configs


def child_command(args, path, config):
    folder = args.result_root / config["experiment"] / "fold_1"
    command = [sys.executable, "-B", "-u", str(PROJECT / "train_pilot.py"),
               "--config", str(path), "--data-root", str(args.data_root),
               "--run-dir", str(folder), "--device", args.device]
    if args.resume:
        command += ["--resume", "auto"]
    return command, folder


def validate_preflight(config):
    path = PROJECT / "outputs/pilot_preflight" / (config["experiment"] + ".json")
    stamp = read_json(path)
    if (stamp.get("passed") is not True or stamp.get("tiny") is not False
            or stamp.get("native_size") != 128 or stamp.get("batch_size") != 4
            or stamp.get("config_sha256") != canonical_sha256(config)
            or stamp.get("source_fingerprint") != implementation_fingerprint()):
        raise ValueError(f"Failed, tiny, or stale pilot preflight: {path}")
    if (stamp.get("reserve_required_mib", 0) < 4096
            or stamp.get("minimum_estimated_free_mib", -1) < 4096
            or stamp.get("observed_min_free_mib", -1) < 4096
            or stamp.get("runtime_signature") != runtime_signature()):
        raise ValueError("Pilot preflight must match this runtime and reserve 4 GiB")
    return stamp


def _validate_coverage(scenario, *, expected_count, expected_key):
    ids, expected = scenario.get("patch_ids", []), scenario.get(expected_key, [])
    if (scenario.get("complete_coverage") is not True or len(ids) != expected_count
            or len(expected) != expected_count or len(set(ids)) != expected_count
            or len(set(expected)) != expected_count or sorted(ids) != sorted(expected)
            or scenario.get("sample_count") != expected_count
            or scenario.get("expected_sample_count") != expected_count):
        raise ValueError(f"Incomplete {expected_count}-patch evaluation coverage")


def validate_metrics(scenario):
    """Recompute the three reported scores without importing a GPU runtime."""
    cm = scenario.get("confusion_matrix", [])
    if (len(cm) != 19 or any(not isinstance(row, list) or len(row) != 19 for row in cm)
            or any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for row in cm for v in row)):
        raise ValueError("Invalid 19-class confusion matrix")
    rows = [sum(row) for row in cm]; cols = [sum(cm[i][j] for i in range(19)) for j in range(19)]
    included = [i for i in range(19) if rows[i] + cols[i] - cm[i][i] > 0]
    if not included or not sum(rows):
        raise ValueError("Evaluation contains no valid labeled pixels")
    scores = {"mIoU": sum(cm[i][i] / (rows[i] + cols[i] - cm[i][i]) for i in included) / len(included) * 100,
              "OA": sum(cm[i][i] for i in range(19)) / sum(rows) * 100,
              "macro_F1": sum(2 * cm[i][i] / (rows[i] + cols[i]) for i in included) / len(included) * 100}
    for key, expected in scores.items():
        value = scenario.get("metrics", {}).get(key)
        if not isinstance(value, (float, int)) or not math.isfinite(value) or abs(value - expected) > 1e-9:
            raise ValueError(f"Reported {key} differs from the confusion matrix")


def validate_report(report, config):
    if (report.get("status") != "complete" or report.get("pilot_result") is not True
            or report.get("formal_result") is not False
            or report.get("experiment") != config["experiment"] or report.get("smoke_run") is not False):
        raise ValueError("Expected a complete pilot validation result")
    if report.get("experiment_fold", 1) != 1:
        raise ValueError("Pilot results must have only fold_1")
    identity = report.get("trained_run_identity", {})
    if (identity.get("config_sha256") != canonical_sha256(config)
            or identity.get("implementation_fingerprint") != implementation_fingerprint()):
        raise ValueError("Pilot result has stale config/source identity")
    budget, last = config["training"]["epochs"], report.get("last_epoch_completed")
    reason = report.get("stop_reason")
    if not isinstance(last, int) or isinstance(last, bool) or not 1 <= last <= budget:
        raise ValueError("Invalid completed epoch budget")
    early = config["training"].get("early_stopping", {})
    if reason == "early_stopping_patience_exhausted":
        recorded = report.get("early_stopping", {})
        if (not early or last < early.get("min_epochs", budget)
                or recorded.get("bad_epochs", -1) < early.get("patience", budget)
                or any(recorded.get(k) != early.get(k) for k in ("min_epochs", "patience", "min_delta"))):
            raise ValueError("Short run lacks verified configured early stopping")
    elif last != budget or reason != "max_epochs_reached":
        raise ValueError("Missing completed training stop reason")
    best = report.get("best_epoch")
    if not isinstance(best, int) or isinstance(best, bool) or not 1 <= best <= last:
        raise ValueError("Invalid best epoch")
    scenarios = report.get("scenarios", {})
    expected_scenarios = config.get("evaluation", {}).get("validation_scenarios", config.get("evaluation", {}).get("scenarios", []))
    if not scenarios or (expected_scenarios and set(scenarios) != set(expected_scenarios)):
        raise ValueError("Incomplete pilot validation scenario grid")
    reference_ids = None
    for scenario in scenarios.values():
        _validate_coverage(scenario, expected_count=482, expected_key="expected_validation_ids")
        validate_metrics(scenario)
        ids = sorted(scenario["patch_ids"])
        if reference_ids is not None and reference_ids != ids:
            raise ValueError("Validation scenario patch IDs differ")
        reference_ids = ids
    if identity.get("validation_ids_sha256") != canonical_sha256(reference_ids):
        raise ValueError("Validation coverage differs from the trained split identity")
    return report


def validate_result_files(run_dir, report, config):
    folder = Path(run_dir); best_path, last_path = folder / "best.pt", folder / "last.pt"
    if not best_path.is_file() or not last_path.is_file():
        raise ValueError("Pilot result lacks best.pt or last.pt")
    if sha256(best_path) != report.get("checkpoint_sha256"):
        raise ValueError("Evaluated best checkpoint digest differs")
    identity = report["trained_run_identity"]
    best, last = load_checkpoint(best_path), load_checkpoint(last_path)
    for value in (best, last):
        if value.get("run_identity") != identity or value.get("complete_epoch") is not True:
            raise ValueError("Pilot checkpoint identity differs from validation result")
    if (best.get("epoch") != report["best_epoch"]
            or last.get("epoch") != report["last_epoch_completed"]
            or last.get("best_epoch") != report["best_epoch"]):
        raise ValueError("Pilot checkpoint epoch bookkeeping differs")
    if report["stop_reason"] == "early_stopping_patience_exhausted" and last.get("early_stopping") != report.get("early_stopping"):
        raise ValueError("Early stopping state differs from last checkpoint")
    if report.get("last_checkpoint_sha256") and sha256(last_path) != report["last_checkpoint_sha256"]:
        raise ValueError("Last checkpoint digest differs")
    return report


def run_queue(args, *, process_factory=None, poll_seconds=5.0):
    configs = selected_configs(args)
    jobs = [(path, config, *child_command(args, path, config)) for path, config in configs]
    if args.dry_run:
        return {"status": "dry_run", "jobs": [{"experiment": config["experiment"], "fold": 1,
                "argv": command, "run_dir": str(folder)} for _, config, command, folder in jobs]}
    if not args.data_root.is_dir():
        raise FileNotFoundError(args.data_root)
    folder = args.queue_dir or args.result_root / "queue" / (args.suite + "_pilot")
    folder.mkdir(parents=True, exist_ok=True)
    state = {"status": "starting", "queue": args.suite + "_pilot", "suite": args.suite,
             "queue_pid": os.getpid(), "started_at_utc": utc_now(), "batch_size": 4,
             "current_experiment": None, "current_fold": None, "child_pid": None,
             "done_jobs": [], "experiments": [c["experiment"] for _, c in configs],
             "folds": [1], "device": args.device, "result_root": str(args.result_root.resolve()),
             "pilot_result": True, "formal_result": False, "plan": str(args.plan.resolve())}
    if os.name != "nt":
        state["controller_start_ticks"] = int(Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()[19])
    def write(**updates):
        state.update(updates, updated_at_utc=utc_now()); atomic_json(folder / "state.json", state)
    stop = {"requested": False}; child = {"process": None}; handlers = {}
    def stop_signal(signum, frame):
        stop["requested"] = True
        process = child["process"]
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGTERM)
    create = process_factory or subprocess.Popen
    # Same lock pathname as the old controller also excludes accidentally
    # running the old and new queue in a single project simultaneously.
    with FileLock(PROJECT / f".queue_{args.device}.lock"):
        try:
            for signum in (signal.SIGINT, signal.SIGTERM):
                handlers[signum] = signal.getsignal(signum); signal.signal(signum, stop_signal)
            (folder / "queue.pid").write_text(str(os.getpid()) + "\n", encoding="ascii")
            write(status="running")
            for path, config, command, run_dir in jobs:
                if stop["requested"]:
                    break
                write(current_experiment=config["experiment"], current_fold=1, progress_summary={})
                result_path = run_dir / "validation_results.json"
                if result_path.is_file():
                    validate_result_files(run_dir, validate_report(read_json(result_path), config), config)
                    state["done_jobs"].append({"experiment": config["experiment"], "fold": 1, "status": "already_complete"})
                    write(); continue
                if args.device == "cuda" and args.preflight_each:
                    preflight = [sys.executable, "-B", "-u", str(PROJECT / "tools/preflight_pilot.py"),
                                 "--config", str(path), "--data-root", str(args.data_root)]
                    write(status="preflight")
                    _run_child(preflight, run_dir, create, child, state, write, stop, poll_seconds, "preflight.log")
                    if stop["requested"]:
                        break
                if args.device == "cuda":
                    validate_preflight(config)
                code = _run_child(command, run_dir, create, child, state, write, stop, poll_seconds, "launcher.log")
                if stop["requested"]:
                    break
                if code != 0:
                    raise RuntimeError(f"{config['experiment']} exited {code}; see {run_dir / 'launcher.log'}")
                validate_result_files(run_dir, validate_report(read_json(result_path), config), config)
                state["done_jobs"].append({"experiment": config["experiment"], "fold": 1, "status": "complete"})
                write(status="running")
            write(status="stopped" if stop["requested"] else "complete", current_experiment=None, current_fold=None, child_pid=None)
            return state
        except Exception as exc:
            write(status="error", error_type=type(exc).__name__, message=str(exc)); raise
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)


def _run_child(command, folder, create, child, state, write, stop, poll_seconds, log_name):
    folder.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy(); env.setdefault("OMP_NUM_THREADS", "2"); env.setdefault("MKL_NUM_THREADS", "2"); env["PYTHONUNBUFFERED"] = "1"
    options = {"cwd": PROJECT, "env": env, "stdin": subprocess.DEVNULL, "stderr": subprocess.STDOUT}
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        options["start_new_session"] = True
    with (folder / log_name).open("ab", buffering=0) as log:
        process = create(command, stdout=log, **options); child["process"] = process
        (folder / "launcher.pid").write_text(str(process.pid) + "\n", encoding="ascii")
        write(status="training" if log_name == "launcher.log" else "preflight", child_pid=process.pid, child_argv=command)
        if stop["requested"] and process.poll() is None:
            process.send_signal(signal.SIGTERM)
        while process.poll() is None:
            try:
                progress = read_json(folder / "progress.json")
            except (OSError, ValueError):
                progress = {}
            write(progress_summary={k: progress.get(k) for k in ["status", "phase", "epoch", "epochs", "scenario", "batch", "total_batches", "loss", "best_epoch", "best_val_score"]})
            time.sleep(poll_seconds)
        code = process.wait(); child["process"] = None; write(child_pid=None)
    if log_name == "preflight.log" and code != 0 and not stop["requested"]:
        raise RuntimeError(f"Pilot preflight exited {code}")
    return code


def main(argv=None):
    result = run_queue(build_parser().parse_args(argv))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
