"""Wait for the held old first fold, validate it, then launch the pilot.

The old queue controller is SIGSTOP-held by the boundary request. Its current
training child is never signalled by this module. A stopped controller is only
continued after SIGTERM is pending and its current child has actually exited.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_queue import FileLock, atomic_json, canonical_sha256, load_checkpoint, read_json, sha256, utc_now, _validate_coverage, validate_metrics

PROJECT = Path(__file__).resolve().parents[1]
STANDARD_SCENARIOS = {"none", "random_keep_75", "random_keep_50", "random_keep_25",
    "block_drop_15d", "block_drop_30d", "block_drop_45d", "block_drop_60d",
    "random_matched_30d", "random_matched_45d", "optical_missing", "sar_missing"}


def process_info(pid, proc_root=Path("/proc")):
    """Read Linux process identity, retaining zombie state and start ticks."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
        raise ValueError("Unsafe process PID")
    folder = Path(proc_root) / str(pid)
    try:
        raw = (folder / "stat").read_text()
        fields = raw.rsplit(")", 1)[1].strip().split()
        tokens = [token.decode("utf-8") for token in (folder / "cmdline").read_bytes().split(b"\0") if token]
    except FileNotFoundError:
        return None
    return {"pid": pid, "state": fields[0], "ppid": int(fields[1]), "start_ticks": int(fields[19]), "argv": tokens}


def _option(argv, key):
    if argv.count(key) != 1 or argv.index(key) + 1 >= len(argv):
        raise ValueError(f"Cannot verify process argument {key}")
    return argv[argv.index(key) + 1]


def _check_old_process(info, boundary, *, child):
    if info is None:
        return
    if child and info["ppid"] != boundary["queue_pid"]:
        raise RuntimeError("Old child parent PID differs from held queue")
    if info["state"] in {"Z", "X", "x"}:
        # The start-tick comparison remains mandatory even for a zombie.
        return
    args = info["argv"]; old_project = Path(boundary["old_project"]).resolve()
    if child:
        if str(old_project / "train.py") not in args:
            raise RuntimeError("Old child PID belongs to another command; refusing transition")
        if Path(_option(args, "--run-dir")).resolve() != Path(boundary["run_dir"]).resolve():
            raise RuntimeError("Old child PID belongs to another run directory")
        if int(_option(args, "--fold")) != 1 or "--test-after-training" not in args:
            raise RuntimeError("Old child is not the complete first-fold training/test command")
        if info["ppid"] != boundary["queue_pid"]:
            raise RuntimeError("Old child parent PID differs from held queue")
    else:
        if str(old_project / "server/run_queue.py") not in args:
            raise RuntimeError("Old queue PID belongs to another command; refusing to signal")
        queue_dir = Path(boundary["old_queue_dir"]).resolve()
        if Path(_option(args, "--result-root")).resolve() != queue_dir.parent.parent:
            raise RuntimeError("Old queue result root differs from boundary request")
        if _option(args, "--suite") != queue_dir.name:
            raise RuntimeError("Old queue suite differs from boundary request")


def check_boundary(boundary, identities=None, *, inspector=process_info):
    if boundary.get("fold") != 1:
        raise ValueError("Only the explicitly requested first fold may be drained")
    if boundary.get("queue_pid") == boundary.get("child_pid"):
        raise ValueError("Boundary parent and child PIDs must differ")
    parent = inspector(boundary["queue_pid"])
    child = inspector(boundary["child_pid"])
    identities = identities or {}
    for label, info, is_child in (("parent", parent, False), ("child", child, True)):
        _check_old_process(info, boundary, child=is_child)
        if info is not None and label in identities and info["start_ticks"] != identities[label]:
            raise RuntimeError(f"Old {label} PID was reused; refusing transition")
    return parent, child


def old_child_finished(child):
    return child is None or child["state"] in {"Z", "X", "x"}


def validate_old_fold(boundary):
    """Validate old artifacts against old source/config; never use pilot source."""
    project, folder = Path(boundary["old_project"]), Path(boundary["run_dir"])
    experiment = boundary["current_experiment"]
    if folder.name != "fold_1" or folder.parent.name != experiment:
        raise ValueError("Old run directory differs from boundary experiment/fold")
    config = read_json(project / "configs" / (experiment + ".json"))
    report = read_json(folder / "test_results.json")
    if (report.get("status") != "complete" or report.get("formal_result") is not True
            or report.get("experiment") != experiment or report.get("experiment_fold") != 1
            or report.get("last_epoch_completed") != 100 or config["training"]["epochs"] != 100):
        raise ValueError("Old first fold has not completed all 100 epochs and formal tests")
    identity = report.get("trained_run_identity", {})
    source_root = project / "src/oatf"
    fingerprint = canonical_sha256({p.relative_to(source_root).as_posix(): sha256(p) for p in sorted(source_root.rglob("*.py"))})
    if (not source_root.is_dir() or not list(source_root.rglob("*.py"))
            or identity.get("config_sha256") != canonical_sha256(config)
            or identity.get("implementation_fingerprint") != fingerprint):
        raise ValueError("Old result identity differs from its original config/source")
    scenarios = STANDARD_SCENARIOS | ({"s1a_missing", "s1d_missing"} if config.get("modules", {}).get("sar_mode") in {"shared", "orbit"} else set())
    if set(config["evaluation"]["test_scenarios"]) != scenarios or set(report.get("scenarios", {})) != scenarios:
        raise ValueError("Old first-fold result lacks its complete 12/14-scenario grid")
    reference_ids = None
    for name, scenario in report["scenarios"].items():
        expected = scenario.get("expected_test_ids", [])
        if not expected:
            raise ValueError(f"Old first-fold test lacks expected IDs: {name}")
        _validate_coverage(scenario, expected_count=len(expected), expected_key="expected_test_ids")
        validate_metrics(scenario)
        ids = sorted(expected)
        if reference_ids is not None and reference_ids != ids:
            raise ValueError("Old test scenario patch IDs differ")
        reference_ids = ids
    if identity.get("split_ids_sha256", {}).get("test") != canonical_sha256(reference_ids):
        raise ValueError("Old test coverage differs from its trained split identity")
    normalization = project / config["data"]["normalization_dir"] / "fold_1.json"
    if sha256(normalization) != identity.get("normalization_sha256"):
        raise ValueError("Old normalization identity differs")
    best, last = folder / "best.pt", folder / "last.pt"
    if not best.is_file() or not last.is_file() or sha256(best) != report.get("checkpoint_sha256"):
        raise ValueError("Old first fold lacks verified best/last checkpoints")
    best_value, last_value = load_checkpoint(best), load_checkpoint(last)
    if (best_value.get("run_identity") != identity or last_value.get("run_identity") != identity
            or best_value.get("epoch") != report.get("best_epoch")
            or last_value.get("epoch") != 100 or last_value.get("best_epoch") != report.get("best_epoch")):
        raise ValueError("Old best/last checkpoint identities or epochs differ from test result")
    return {"experiment": experiment, "fold": 1, "last_epoch_completed": 100,
            "scenario_count": len(scenarios), "test_patch_count": len(reference_ids),
            "best_epoch": report["best_epoch"], "test_results_sha256": sha256(folder / "test_results.json"),
            "checkpoint_sha256": report["checkpoint_sha256"], "validated_at_utc": utc_now()}


def terminate_held_parent(boundary, identities, *, inspector=process_info, kill=os.kill, sleep=time.sleep, timeout=30):
    """Pending SIGTERM precedes SIGCONT. Never signal the old training child."""
    parent, child = check_boundary(boundary, identities, inspector=inspector)
    if not old_child_finished(child):
        raise RuntimeError("Refusing to release old controller while its child is alive")
    if parent is None or parent["state"] in {"Z", "X", "x"}:
        return
    if parent["state"] not in {"T", "t"}:
        raise RuntimeError("Old controller is not safely held; refusing termination sequence")
    kill(boundary["queue_pid"], signal.SIGTERM)
    # Recheck PID identity before the only SIGCONT in this implementation.
    parent, child = check_boundary(boundary, identities, inspector=inspector)
    if not old_child_finished(child):
        raise RuntimeError("Old child changed identity before controller release")
    if parent is not None and parent["state"] not in {"Z", "X", "x"}:
        if parent["state"] not in {"T", "t"}:
            raise RuntimeError("Held parent state changed unexpectedly")
        kill(boundary["queue_pid"], signal.SIGCONT)
    deadline = time.monotonic() + timeout
    while True:
        parent = inspector(boundary["queue_pid"])
        if parent is None or parent["state"] in {"Z", "X", "x"}:
            return
        _check_old_process(parent, boundary, child=False)
        if parent["start_ticks"] != identities.get("parent", parent["start_ticks"]):
            raise RuntimeError("Old controller PID was reused after termination")
        if time.monotonic() >= deadline:
            raise RuntimeError("Old controller did not terminate; pilot remains blocked")
        sleep(.2)


def validate_command(value, name):
    if not isinstance(value, list) or not value or not all(isinstance(token, str) and token and "\0" not in token for token in value):
        raise ValueError(f"{name} must be a nonempty argv array; shell strings are forbidden")
    return value


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--loop", action="store_true", help="Compatibility flag; the watcher always monitors until completion")
    return parser


def run_transition(config_path, *, inspector=process_info, validator=validate_old_fold, terminator=terminate_held_parent, process_factory=None, sleep=time.sleep):
    config_path = Path(config_path).resolve(); config = read_json(config_path)
    folder = Path(config.get("state_dir", config_path.parent / "transition"))
    project = Path(config.get("project_root", PROJECT)).resolve()
    boundary = read_json(config["boundary_request"])
    prepare = validate_command(config["prepare_command"], "prepare_command")
    preflights = [validate_command(value, "preflight_commands") for value in config.get("preflight_commands", [])]
    queue = validate_command(config["queue_command"], "queue_command")
    poll_seconds = float(config.get("poll_seconds", 15))
    if not 0 < poll_seconds <= 60:
        raise ValueError("poll_seconds must be in (0, 60]")
    folder.mkdir(parents=True, exist_ok=True)
    prior = read_json(folder / "state.json") if (folder / "state.json").is_file() else {}
    if prior.get("stage") == "error":
        raise RuntimeError("Transition is latched in error; inspect and archive its state before retrying")
    if prior.get("stage") == "completed":
        return prior
    if prior.get("child_pid"):
        prior_child = inspector(prior["child_pid"])
        if prior_child is not None and prior_child["state"] not in {"Z", "X", "x"}:
            prior.update(stage="error", status="error", message="Prior transition child still runs; refusing duplicate launch", updated_at_utc=utc_now())
            atomic_json(folder / "state.json", prior)
            raise RuntimeError(prior["message"])
    state = {"stage": "waiting_old_fold", "status": "waiting", "transition_pid": os.getpid(),
             "config_path": str(config_path), "boundary_request": boundary, "started_at_utc": utc_now(),
             "child_pid": None, "old_process_identities": prior.get("old_process_identities", {})}
    if os.name != "nt":
        state["controller_start_ticks"] = inspector(os.getpid())["start_ticks"]
    def write(**updates):
        state.update(updates, updated_at_utc=utc_now(), heartbeat_at_utc=utc_now())
        atomic_json(folder / "state.json", state)
    create = process_factory or subprocess.Popen
    stopped = {"requested": False}; active = {"child": None}; handlers = {}
    def request_stop(signum, frame):
        stopped["requested"] = True
        process = active["child"]
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGTERM)
    def command(argv, stage, log_name):
        options = {"cwd": project, "stdin": subprocess.DEVNULL, "stderr": subprocess.STDOUT}
        env = os.environ.copy(); env["PYTHONUNBUFFERED"] = "1"
        if stage == "preparing" and log_name == "prepare.log":
            env["CUDA_VISIBLE_DEVICES"] = ""
        options["env"] = env
        if os.name == "nt":
            options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        else:
            options["start_new_session"] = True
        write(stage=stage, status="running", command_argv=argv, command_log=str(folder / log_name))
        with (folder / log_name).open("ab", buffering=0) as log:
            process = create(argv, stdout=log, **options); active["child"] = process
            write(child_pid=process.pid)
            if stopped["requested"] and process.poll() is None:
                process.send_signal(signal.SIGTERM)
            while process.poll() is None:
                write(); sleep(poll_seconds)
            code = process.wait(); active["child"] = None; write(child_pid=None, last_exit_code=code)
        if stopped["requested"]:
            raise InterruptedError("Transition stopped by explicit controller request")
        if code != 0:
            raise RuntimeError(f"{stage} command exited {code}: {argv}")
    with FileLock(folder / ".transition.lock"):
        try:
            # One transition controller per project, independent of output path.
            with FileLock(project / ".pilot_transition.lock"):
                for signum in (signal.SIGTERM, signal.SIGINT):
                    handlers[signum] = signal.getsignal(signum); signal.signal(signum, request_stop)
                (folder / "transition.pid").write_text(str(os.getpid()) + "\n", encoding="ascii")
                while True:
                    if stopped["requested"]:
                        raise InterruptedError("Transition stopped; old queue remains held")
                    parent, child = check_boundary(boundary, state["old_process_identities"], inspector=inspector)
                    identities = state["old_process_identities"]
                    for name, value in (("parent", parent), ("child", child)):
                        if value is not None:
                            identities.setdefault(name, value["start_ticks"])
                    if parent is not None and parent["state"] not in {"T", "t", "Z", "X", "x"}:
                        raise RuntimeError("Old queue controller is no longer held; refusing overlapping work")
                    try:
                        progress = read_json(Path(boundary["run_dir"]) / "progress.json")
                    except (OSError, ValueError):
                        progress = {}
                    write(stage="waiting_old_fold", old_parent=parent, old_child=child, old_progress=progress)
                    if old_child_finished(child):
                        break
                    sleep(poll_seconds)
                write(stage="validating_old_fold", status="validating")
                certificate = validator(boundary)
                write(old_fold_validation=certificate)
                terminator(boundary, identities, inspector=inspector)
                write(old_queue_terminated=True, stage="preparing")
                command(prepare, "preparing", "prepare.log")
                for index, preflight in enumerate(preflights):
                    command(preflight, "preparing", f"preflight_{index + 1}.log")
                command(queue, "queue_running", "queue.log")
                # A graceful queue stop also exits zero: it must not become a
                # successful transition. Require its monitor-compatible state.
                queue_state_path = config.get("queue_state")
                if not queue_state_path:
                    queue_state_path = (_option(queue, "--queue-dir") if "--queue-dir" in queue else
                        Path(_option(queue, "--result-root")) / "queue" / (_option(queue, "--suite") + "_pilot") / "state.json")
                    if "--queue-dir" in queue:
                        queue_state_path = Path(queue_state_path) / "state.json"
                queue_state = read_json(queue_state_path)
                if queue_state.get("status") != "complete":
                    raise RuntimeError("Pilot queue exited without completing every selected job")
                write(stage="completed", status="complete", completed_at_utc=utc_now())
                return state
        except Exception as exc:
            write(stage="error", status="error", error_type=type(exc).__name__, message=str(exc)); raise
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)


def main(argv=None):
    args = build_parser().parse_args(argv)
    result = run_transition(args.config)
    print(result["stage"])


if __name__ == "__main__":
    main()
