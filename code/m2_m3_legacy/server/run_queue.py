"""Serial, resumable fold queue. Separate servers can run independent suites."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import torch
from oatf.protocol import canonical_sha256
from oatf.training.checkpoint import RunLock, atomic_json, load_checkpoint
from oatf.training.metrics import ConfusionMatrix
from oatf.nextstage.runner import implementation_fingerprint, STANDARD_SCENARIOS, sha256, required_test_scenarios, validate_identity, runtime_signature

SUITES = {
    "m2_pair": ["m2_features", "m2_gap"],
    "m3_pair": ["m3_shared", "m3_orbit"],
    "m2_main": ["m2_gap"], "m3_main": ["m3_orbit"],
    "m2_full": ["m2_aug", "m2_features", "m2_gap", "m2_kd"],
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--suite", choices=sorted(SUITES))
    choice.add_argument("--experiments", nargs="+")
    p.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=[1, 2, 3, 4, 5])
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--result-root", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--batch-size", type=int, choices=[4, 6, 8], default=4)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--queue-name")
    p.add_argument("--dry-run", action="store_true")
    return p


def selected_configs(args):
    names = SUITES[args.suite] if args.suite else args.experiments
    if len(names) != len(set(names)) or len(args.folds) != len(set(args.folds)):
        raise ValueError("Experiment and fold lists cannot contain duplicates")
    configs = []
    for name in names:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("Experiment names must contain only letters, numbers, _ or -")
        path = (PROJECT / "configs" / f"{name}.json" if args.batch_size == 4 else
                PROJECT / "configs" / "batch_candidates" / f"{name}_b{args.batch_size}.json")
        config = read_json(path)
        if config["training"]["batch_size"] != args.batch_size:
            raise ValueError("Selected batch config does not match --batch-size")
        configs.append((path, config))
    if len({c["experiment"] for _, c in configs}) != len(configs):
        raise ValueError("Selected configs have colliding experiment output names")
    return configs


def child_command(args, config_path, config, fold):
    run_dir = args.result_root / config["experiment"] / f"fold_{fold}"
    command = [sys.executable, "-B", "-u", str(PROJECT / "train.py"),
        "--config", str(config_path), "--data-root", str(args.data_root),
        "--run-dir", str(run_dir), "--fold", str(fold), "--device", args.device,
        "--test-after-training"]
    if args.resume:
        command.extend(["--resume", "auto"])
    if args.num_workers is not None:
        command.extend(["--num-workers", str(args.num_workers)])
    return command, run_dir


def validate_preflight(config):
    stamp_path = PROJECT / "outputs" / "preflight" / (config["experiment"] + ".json")
    if not stamp_path.is_file():
        raise ValueError(f"Run the full native-128 GPU preflight first: {stamp_path}")
    stamp = read_json(stamp_path)
    if (stamp.get("passed") is not True or stamp.get("tiny") is not False
            or stamp.get("native_size") != 128
            or stamp.get("batch_size") != config["training"]["batch_size"]
            or stamp.get("config_sha256") != canonical_sha256(config)
            or stamp.get("source_fingerprint") != implementation_fingerprint()):
        raise ValueError("GPU preflight is tiny, failed, stale, or belongs to a different config")
    if (stamp.get("reserve_required_mib", 0) < 4096
            or stamp.get("minimum_estimated_free_mib", -1) < 4096
            or stamp.get("observed_min_free_mib", -1) < 4096
            or stamp.get("runtime_signature") != runtime_signature()):
        raise ValueError("Preflight does not reserve 4GiB or belongs to another GPU/runtime")
    return stamp


def validate_fold_report(report, config, fold):
    if (report.get("status") != "complete" or report.get("formal_result") is not True
            or report.get("experiment") != config["experiment"]
            or report.get("experiment_fold") != fold
            or report.get("last_epoch_completed") != config["training"]["epochs"]):
        raise ValueError("Fold did not produce a complete formal result")
    identity = report.get("trained_run_identity", {})
    if identity.get("config_sha256") != canonical_sha256(config):
        raise ValueError("Saved fold belongs to a different experiment config")
    if identity.get("implementation_fingerprint") != implementation_fingerprint():
        raise ValueError("Saved fold was produced by different source files")
    scenarios = report.get("scenarios", {})
    if set(scenarios) != set(config["evaluation"]["test_scenarios"]) or set(scenarios) != required_test_scenarios(config):
        raise ValueError("Fold does not include the complete fixed test grid")
    for name, r in scenarios.items():
        seen, expected = r.get("patch_ids", []), r.get("expected_test_ids", [])
        if (r.get("complete_coverage") is not True or not expected
                or r.get("sample_count") != r.get("expected_sample_count")
                or len(seen) != len(set(seen)) or sorted(seen) != sorted(expected)):
            raise ValueError(f"Incomplete sample coverage: {name}")
        cm = torch.as_tensor(r["confusion_matrix"], dtype=torch.int64)
        if tuple(cm.shape) != (19, 19) or bool((cm < 0).any()):
            raise ValueError("Invalid confusion matrix")
        counter = ConfusionMatrix(); counter.matrix = cm
        metrics = counter.compute()
        if any(abs(metrics[k] - r["metrics"][k]) > 1e-9 for k in ["mIoU", "OA", "macro_F1"]):
            raise ValueError("Saved fold scores do not match its confusion matrix")
    return report


def aggregate_reports(reports, *, expected_patch_count=2433):
    if not reports:
        raise ValueError("No fold reports")
    names = list(reports[0]["scenarios"])
    if any(set(r["scenarios"]) != set(names) for r in reports):
        raise ValueError("Fold scenario grids differ")
    result = {}
    folds = [r["experiment_fold"] for r in reports]
    if len(folds) != len(set(folds)):
        raise ValueError("Duplicate experiment folds")
    for name in names:
        cm = torch.zeros((19, 19), dtype=torch.int64)
        ids, values, per_fold = [], [], []
        for report in reports:
            r = report["scenarios"][name]
            cm += torch.tensor(r["confusion_matrix"], dtype=torch.int64)
            ids.extend(r["patch_ids"]); values.append(r["metrics"]["mIoU"])
            per_fold.append({"fold": report["experiment_fold"], "mIoU": r["metrics"]["mIoU"],
                             "OA": r["metrics"]["OA"], "macro_F1": r["metrics"]["macro_F1"],
                             "best_epoch": report["best_epoch"], "sample_count": r["sample_count"]})
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate cross-fold test IDs: {name}")
        counter = ConfusionMatrix(); counter.matrix = cm
        scores = torch.tensor(values, dtype=torch.float64)
        full = set(folds) == set(range(1, 6)) and len(ids) == expected_patch_count
        result[name] = {"metrics": counter.compute(), "confusion_matrix": cm.tolist(),
            "aggregation": "sum_confusion_matrices_before_metric",
            "fold_mean_mIoU": float(scores.mean()),
            "fold_sample_std_mIoU": float(scores.std(unbiased=True)) if len(scores) > 1 else None,
            "test_patch_count": len(ids), "unique_test_patch_count": len(set(ids)),
            "complete_five_fold_coverage": full, "folds": per_fold}
        if set(folds) == set(range(1, 6)) and not full:
            raise ValueError(f"Five folds did not cover {expected_patch_count} unique patches")
    return {"status": "complete" if all(r["complete_five_fold_coverage"] for r in result.values()) else "partial",
            "formal_result": all(r["complete_five_fold_coverage"] for r in result.values()),
            "experiment": reports[0]["experiment"], "completed_folds": folds,
            "scenarios": result, "created_at_utc": utc_now()}


def validate_fold_files(run_dir, report, config):
    last_path, best_path = Path(run_dir) / "last.pt", Path(run_dir) / "best.pt"
    if not last_path.is_file() or not best_path.is_file():
        raise ValueError("Formal fold is missing its best.pt or last.pt")
    if sha256(best_path) != report.get("checkpoint_sha256"):
        raise ValueError("Best checkpoint bytes differ from the evaluated checkpoint")
    last = load_checkpoint(last_path, device="cpu")
    validate_identity(last.get("run_identity", {}), report["trained_run_identity"], evaluation=True)
    best = load_checkpoint(best_path, device="cpu")
    validate_identity(best.get("run_identity", {}), report["trained_run_identity"], evaluation=True)
    if (last.get("epoch") != config["training"]["epochs"]
            or last.get("best_epoch") != report["best_epoch"]
            or last.get("run_identity", {}).get("config_sha256") != canonical_sha256(config)):
        raise ValueError("Last checkpoint does not verify the configured complete training budget")
    return report


def run_queue(args, *, process_factory=None, poll_seconds=5.0):
    configs = selected_configs(args)
    name = args.queue_name or args.suite or "custom"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Invalid --queue-name")
    commands = [(fold, path, cfg, *child_command(args, path, cfg, fold))
                for fold in args.folds for path, cfg in configs]
    if args.dry_run:
        result = {"status": "dry_run", "queue": name, "fold_order": "fold_outer_experiment_inner",
            "jobs": [{"fold": fold, "experiment": cfg["experiment"], "argv": cmd, "run_dir": str(folder)}
                     for fold, path, cfg, cmd, folder in commands]}
        print(json.dumps(result, ensure_ascii=False, indent=2)); return result
    if not args.data_root.is_dir():
        raise FileNotFoundError(args.data_root)
    if args.num_workers is not None and args.num_workers < 0:
        raise ValueError("num_workers cannot be negative")
    args.result_root.mkdir(parents=True, exist_ok=True)
    folder = args.result_root / "queue" / name; folder.mkdir(parents=True, exist_ok=True)
    state = {"status": "starting", "queue": name, "queue_pid": os.getpid(),
        "started_at_utc": utc_now(), "current_fold": None, "current_experiment": None,
        "child_pid": None, "done_jobs": [], "batch_size": args.batch_size,
        "experiments": [cfg["experiment"] for _, cfg in configs], "folds": args.folds,
        "device": args.device, "result_root": str(args.result_root.resolve())}
    def write(**updates):
        state.update(updates, updated_at_utc=utc_now()); atomic_json(folder / "state.json", state)
    stop = {"requested": False}; child = {"process": None}; handlers = {}
    def stop_signal(signum, frame):
        del signum, frame
        stop["requested"] = True
        process = child["process"]
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGTERM)
    create_process = process_factory or subprocess.Popen
    # Per-project/device lock is independent of result_root and suite. Thus
    # accidentally starting M2 and M3 suites on one GPU is rejected.
    lock_path = PROJECT / f".queue_{args.device}.lock"
    with _FileLock(lock_path):
        try:
            for signum in (signal.SIGINT, signal.SIGTERM):
                handlers[signum] = signal.getsignal(signum); signal.signal(signum, stop_signal)
            (folder / "queue.pid").write_text(str(os.getpid()) + "\n", encoding="ascii")
            write(status="running")
            for fold, path, config, command, run_dir in commands:
                if stop["requested"]:
                    break
                write(current_fold=fold, current_experiment=config["experiment"])
                result_path = run_dir / "test_results.json"
                if result_path.is_file():
                    validate_fold_files(run_dir, validate_fold_report(read_json(result_path), config, fold), config)
                    state["done_jobs"].append({"experiment": config["experiment"], "fold": fold, "status": "already_complete"})
                    write(); continue
                if args.device == "cuda":
                    validate_preflight(config)
                run_dir.mkdir(parents=True, exist_ok=True)
                env = os.environ.copy(); env.setdefault("OMP_NUM_THREADS", "2"); env.setdefault("MKL_NUM_THREADS", "2"); env["PYTHONUNBUFFERED"] = "1"
                options = {"cwd": PROJECT, "env": env, "stdin": subprocess.DEVNULL, "stderr": subprocess.STDOUT}
                if os.name == "nt":
                    options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
                else:
                    options["start_new_session"] = True
                with (run_dir / "launcher.log").open("ab", buffering=0) as log:
                    process = create_process(command, stdout=log, **options)
                    child["process"] = process
                    (run_dir / "launcher.pid").write_text(str(process.pid) + "\n", encoding="ascii")
                    write(status="training", child_pid=process.pid)
                    while process.poll() is None:
                        progress_path = run_dir / "progress.json"
                        if progress_path.is_file():
                            try:
                                progress = read_json(progress_path)
                            except (OSError, json.JSONDecodeError):
                                progress = {}
                            write(progress_summary={k: progress.get(k) for k in
                                ["status", "phase", "epoch", "epochs", "scenario", "batch", "total_batches", "loss", "best_epoch", "best_val_score"]})
                        time.sleep(poll_seconds)
                    code = process.wait(); child["process"] = None; write(child_pid=None)
                if stop["requested"]:
                    break
                if code != 0:
                    raise RuntimeError(f"{config['experiment']} fold{fold} exited {code}; see {run_dir / 'launcher.log'}")
                validate_fold_files(run_dir, validate_fold_report(read_json(result_path), config, fold), config)
                state["done_jobs"].append({"experiment": config["experiment"], "fold": fold, "status": "complete"}); write(status="running")
            if stop["requested"]:
                write(status="stopped", child_pid=None); return state
            for _, config in configs:
                root = args.result_root / config["experiment"]
                reports = [validate_fold_files(root / f"fold_{f}", validate_fold_report(read_json(root / f"fold_{f}/test_results.json"), config, f), config) for f in args.folds]
                overall = aggregate_reports(reports)
                atomic_json(root / "overall_results.json", overall)
                for scenario, r in overall["scenarios"].items():
                    atomic_json(root / f"overall_confusion_matrix_{scenario}.json", r["confusion_matrix"])
                if "none" in overall["scenarios"]:
                    atomic_json(root / "overall_confusion_matrix.json", overall["scenarios"]["none"]["confusion_matrix"])
            write(status="complete", current_fold=None, current_experiment=None, child_pid=None)
            return state
        except Exception as exc:
            write(status="error", error_type=type(exc).__name__, message=str(exc))
            raise
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)


class _FileLock:
    """Use the existing tested OS lock implementation with an explicit file."""
    def __init__(self, path):
        self.inner = RunLock(path.parent); self.inner.path = path
    def __enter__(self):
        return self.inner.__enter__()
    def __exit__(self, *args):
        return self.inner.__exit__(*args)


def main(argv=None):
    result = run_queue(build_parser().parse_args(argv))
    if result["status"] != "dry_run":
        print(json.dumps({k: result.get(k) for k in ["status", "queue", "done_jobs"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
