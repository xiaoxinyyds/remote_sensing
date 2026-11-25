"""CPU-only scheduler and held-controller boundary regression tests."""
import copy
import importlib.util
import json
from pathlib import Path
import signal
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "server"))
import pilot_queue as queue
import pilot_transition as transition
import pilot_control as control


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def config_for(name="pilot_a"):
    return {"schema_version": 1, "experiment": name,
            "training": {"epochs": 100, "batch_size": 4,
                         "early_stopping": {"min_epochs": 40, "patience": 15, "min_delta": 0.0}},
            "evaluation": {"validation_scenarios": ["none"]}}


def scenario_for(ids=None, expected_key="expected_validation_ids"):
    ids = list(range(482)) if ids is None else list(ids)
    cm = [[0] * 19 for _ in range(19)]; cm[0][0] = len(ids)
    return {"patch_ids": ids, expected_key: ids.copy(), "sample_count": len(ids),
            "expected_sample_count": len(ids), "complete_coverage": True,
            "confusion_matrix": cm, "metrics": {"mIoU": 100.0, "OA": 100.0, "macro_F1": 100.0}}


def report_for(config):
    return {"status": "complete", "pilot_result": True, "formal_result": False,
            "smoke_run": False, "experiment": config["experiment"], "experiment_fold": 1,
            "last_epoch_completed": 100, "best_epoch": 47, "stop_reason": "max_epochs_reached",
            "trained_run_identity": {"config_sha256": queue.canonical_sha256(config),
                "implementation_fingerprint": "source", "validation_ids_sha256": queue.canonical_sha256(list(range(482)))},
            "scenarios": {"none": scenario_for()}}


def write_result(folder, config):
    folder.mkdir(parents=True, exist_ok=True)
    report = report_for(config)
    (folder / "best.pt").write_bytes(b"best"); (folder / "last.pt").write_bytes(b"last")
    report["checkpoint_sha256"] = queue.sha256(folder / "best.pt")
    write_json(folder / "validation_results.json", report)
    values = {"best.pt": {"checkpoint_version": 1, "complete_epoch": True, "epoch": 47,
                           "run_identity": report["trained_run_identity"]},
              "last.pt": {"checkpoint_version": 1, "complete_epoch": True, "epoch": 100,
                           "best_epoch": 47, "run_identity": report["trained_run_identity"]}}
    return report, values


def setup_plan(root, names=("pilot_a", "pilot_b")):
    configs = [config_for(name) for name in names]
    for config in configs:
        write_json(root / "configs" / (config["experiment"] + ".json"), config)
    plan = root / "plan.json"
    write_json(plan, {"schema_version": 1, "protocol_id": "fixture", "suites": {
        "m2": [str(root / "configs" / (c["experiment"] + ".json")) for c in configs]}})
    args = queue.build_parser().parse_args(["--suite", "m2", "--plan", str(plan),
        "--data-root", str(root), "--result-root", str(root / "results"), "--device", "cpu", "--resume"])
    return args, configs


def boundary_for(root):
    old = root / "old"
    return {"old_project": str(old), "old_queue_dir": str(root / "old_results/queue/m2_pair"),
            "queue_pid": 321, "child_pid": 322, "run_dir": str(root / "old_results/m2_features/fold_1"),
            "current_experiment": "m2_features", "fold": 1}


def process_for(boundary, *, child=False, state=None, start_ticks=None):
    if child:
        argv = ["python", str(Path(boundary["old_project"]) / "train.py"), "--run-dir", boundary["run_dir"], "--fold", "1", "--test-after-training"]
    else:
        argv = ["python", str(Path(boundary["old_project"]) / "server/run_queue.py"), "--result-root",
                str(Path(boundary["old_queue_dir"]).parent.parent), "--suite", "m2_pair"]
    return {"pid": boundary["child_pid"] if child else boundary["queue_pid"], "argv": argv,
            "state": state or ("S" if child else "T"), "ppid": boundary["queue_pid"] if child else 1,
            "start_ticks": start_ticks or (1002 if child else 1001)}


class QueueTests(unittest.TestCase):
    def test_actual_plan_runs_every_setting_once_without_test_or_fold_loop(self):
        for suite, count in (("m2", 8), ("m3", 9)):
            args = queue.build_parser().parse_args(["--suite", suite, "--data-root", "unused",
                "--result-root", "unused", "--resume", "--dry-run"])
            result = queue.run_queue(args)
            self.assertEqual(len(result["jobs"]), count)
            self.assertEqual({j["fold"] for j in result["jobs"]}, {1})
            for job in result["jobs"]:
                self.assertNotIn("--test-after-training", job["argv"])
                self.assertEqual(job["argv"][job["argv"].index("--resume") + 1], "auto")
                self.assertEqual(Path(job["run_dir"]).name, "fold_1")

    def test_failed_job_halts_before_next_config(self):
        class Failed:
            pid = 98765
            def poll(self): return 7
            def wait(self): return 7
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); args, _ = setup_plan(root); commands = []
            def create(argv, **kwargs):
                commands.append(argv); return Failed()
            with patch.object(queue, "PROJECT", root), self.assertRaisesRegex(RuntimeError, "exited 7"):
                queue.run_queue(args, process_factory=create, poll_seconds=.001)
            self.assertEqual(len(commands), 1)
            state = queue.read_json(root / "results/queue/m2_pilot/state.json")
            self.assertEqual(state["status"], "error")
            self.assertEqual(state["done_jobs"], [])

    def test_existing_results_validate_before_skipping(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); args, configs = setup_plan(root, ("pilot_a",))
            _, checkpoints = write_result(root / "results/pilot_a/fold_1", configs[0])
            with patch.object(queue, "PROJECT", root), patch.object(queue, "implementation_fingerprint", return_value="source"), patch.object(queue, "load_checkpoint", side_effect=lambda p: checkpoints[Path(p).name]):
                result = queue.run_queue(args, process_factory=lambda *a, **k: self.fail("Completed job relaunched"))
                self.assertEqual(result["status"], "complete")
                self.assertEqual(result["done_jobs"][0]["status"], "already_complete")
                (root / "results/pilot_a/fold_1/best.pt").write_bytes(b"altered")
                with self.assertRaisesRegex(ValueError, "digest"):
                    queue.run_queue(args, process_factory=lambda *a, **k: self.fail("Bad artifacts relaunched"))

    def test_bad_coverage_smoke_source_and_epoch_rejected(self):
        config = config_for(); report = report_for(config)
        with patch.object(queue, "implementation_fingerprint", return_value="source"):
            queue.validate_report(report, config)
            for key, value in (("pilot_result", False), ("formal_result", True), ("smoke_run", True), ("last_epoch_completed", 30)):
                bad = copy.deepcopy(report); bad[key] = value
                with self.assertRaises(ValueError): queue.validate_report(bad, config)
            bad = copy.deepcopy(report); bad["scenarios"]["none"]["patch_ids"][0] = 1
            with self.assertRaisesRegex(ValueError, "coverage"): queue.validate_report(bad, config)
            bad = copy.deepcopy(report); bad["trained_run_identity"]["implementation_fingerprint"] = "stale"
            with self.assertRaisesRegex(ValueError, "stale"): queue.validate_report(bad, config)
            bad = copy.deepcopy(report); bad["scenarios"]["none"]["metrics"]["OA"] = 99
            with self.assertRaisesRegex(ValueError, "confusion"): queue.validate_report(bad, config)

    def test_early_stopping_requires_minimum_epochs_and_patience_evidence(self):
        config = config_for(); report = report_for(config)
        report.update(last_epoch_completed=50, stop_reason="early_stopping_patience_exhausted",
                      early_stopping={**config["training"]["early_stopping"], "bad_epochs": 15})
        with patch.object(queue, "implementation_fingerprint", return_value="source"):
            queue.validate_report(report, config)
            report["early_stopping"]["bad_epochs"] = 14
            with self.assertRaisesRegex(ValueError, "early stopping"): queue.validate_report(report, config)
            report["early_stopping"]["bad_epochs"] = 15; report["last_epoch_completed"] = 39
            with self.assertRaisesRegex(ValueError, "early stopping"): queue.validate_report(report, config)

    def test_preflight_binds_source_config_runtime_and_memory_reserve(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); config = config_for()
            stamp = {"passed": True, "tiny": False, "native_size": 128, "batch_size": 4,
                "config_sha256": queue.canonical_sha256(config), "source_fingerprint": "source",
                "runtime_signature": {"gpu": "fixture"}, "reserve_required_mib": 4096,
                "minimum_estimated_free_mib": 5000, "observed_min_free_mib": 5000}
            path = root / "outputs/pilot_preflight/pilot_a.json"
            with patch.object(queue, "PROJECT", root), patch.object(queue, "implementation_fingerprint", return_value="source"), patch.object(queue, "runtime_signature", return_value={"gpu": "fixture"}):
                write_json(path, stamp); queue.validate_preflight(config)
                for key, value in (("passed", False), ("tiny", True), ("observed_min_free_mib", 4095), ("runtime_signature", {"gpu": "other"}), ("source_fingerprint", "old")):
                    write_json(path, {**stamp, key: value})
                    with self.assertRaises(ValueError): queue.validate_preflight(config)

    def test_duplicate_controller_lock_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with queue.FileLock(Path(td) / "gpu.lock"):
                with self.assertRaises(RuntimeError):
                    with queue.FileLock(Path(td) / "gpu.lock"): pass


class BoundaryTests(unittest.TestCase):
    def test_still_live_child_never_releases_parent(self):
        with tempfile.TemporaryDirectory() as td:
            boundary = boundary_for(Path(td)); signals = []
            inspector = lambda pid: process_for(boundary, child=pid == boundary["child_pid"])
            with self.assertRaisesRegex(RuntimeError, "child is alive"):
                transition.terminate_held_parent(boundary, {}, inspector=inspector,
                    kill=lambda *args: signals.append(args))
            self.assertEqual(signals, [])

    def test_zombie_child_allows_only_term_then_continue_to_parent(self):
        with tempfile.TemporaryDirectory() as td:
            boundary = boundary_for(Path(td)); signals = []
            def inspector(pid):
                if pid == boundary["child_pid"]: return process_for(boundary, child=True, state="Z")
                return None if len(signals) == 2 else process_for(boundary)
            with patch.object(signal, 'SIGCONT', getattr(signal, 'SIGCONT', 18), create=True):
                transition.terminate_held_parent(boundary, {"parent": 1001, "child": 1002},
                    inspector=inspector, kill=lambda *args: signals.append(args), sleep=lambda _: None)
                self.assertEqual(signals, [(321, signal.SIGTERM), (321, signal.SIGCONT)])

    def test_wrong_or_reused_pid_is_not_signalled(self):
        with tempfile.TemporaryDirectory() as td:
            boundary = boundary_for(Path(td)); signals = []
            wrong = process_for(boundary); wrong["argv"] = ["python", "unrelated.py"]
            inspector = lambda pid: process_for(boundary, child=True, state="Z") if pid == 322 else wrong
            with self.assertRaisesRegex(RuntimeError, "another command"):
                transition.terminate_held_parent(boundary, {}, inspector=inspector, kill=lambda *a: signals.append(a))
            self.assertEqual(signals, [])
            inspector = lambda pid: process_for(boundary, child=pid == 322, state="Z" if pid == 322 else "T", start_ticks=999)
            with self.assertRaisesRegex(RuntimeError, "reused"):
                transition.terminate_held_parent(boundary, {"parent": 1001}, inspector=inspector, kill=lambda *a: signals.append(a))
            self.assertEqual(signals, [])

    def test_incomplete_old_first_fold_never_prepares_or_starts_new_work(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); boundary = boundary_for(root)
            write_json(root / "boundary.json", boundary)
            write_json(root / "transition.json", {"boundary_request": str(root / "boundary.json"),
                "project_root": str(root), "state_dir": str(root / "state"), "poll_seconds": .001,
                "prepare_command": ["python", "prepare.py"], "queue_command": ["python", "queue.py"]})
            inspector = lambda pid: process_for(boundary, child=pid == 322, state="Z" if pid == 322 else "T")
            terminated = []
            with self.assertRaisesRegex(ValueError, "incomplete"):
                transition.run_transition(root / "transition.json", inspector=inspector,
                    validator=lambda _: (_ for _ in ()).throw(ValueError("incomplete old report")),
                    terminator=lambda *a, **k: terminated.append(a),
                    process_factory=lambda *a, **k: self.fail("New child launched"))
            self.assertEqual(terminated, [])
            self.assertEqual(queue.read_json(root / "state/state.json")["stage"], "error")

    def test_transition_waits_real_child_exit_before_validation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); boundary = boundary_for(root)
            write_json(root / "boundary.json", boundary)
            config = {"boundary_request": str(root / "boundary.json"), "project_root": str(root),
                "state_dir": str(root / "state"), "poll_seconds": .001,
                "prepare_command": ["python", "prepare.py"], "queue_command": ["python", "queue.py"],
                "queue_state": str(root / "queue_state.json")}
            write_json(root / "transition.json", config); write_json(root / "queue_state.json", {"status": "complete"})
            alive = {"value": True}; calls = []
            def inspector(pid):
                return process_for(boundary, child=pid == 322, state=("S" if alive["value"] else "Z") if pid == 322 else "T")
            def sleep(_):
                calls.append("wait"); alive["value"] = False
            def validate(_):
                self.assertFalse(alive["value"]); calls.append("validate"); return {"ok": True}
            class Done:
                pid = 12345
                def poll(self): return 0
                def wait(self): return 0
            def create(argv, **kwargs):
                self.assertFalse(alive["value"]); calls.append(argv[1]); return Done()
            result = transition.run_transition(root / "transition.json", inspector=inspector,
                validator=validate, terminator=lambda *a, **k: calls.append("terminate"),
                process_factory=create, sleep=sleep)
            self.assertEqual(calls, ["wait", "validate", "terminate", "prepare.py", "queue.py"])
            self.assertEqual(result["stage"], "completed")

    def test_restarted_transition_does_not_duplicate_live_prior_child(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); boundary = boundary_for(root)
            write_json(root / "boundary.json", boundary)
            write_json(root / "transition.json", {"boundary_request": str(root / "boundary.json"),
                "project_root": str(root), "state_dir": str(root / "state"),
                "prepare_command": ["python", "prepare.py"], "queue_command": ["python", "queue.py"]})
            write_json(root / "state/state.json", {"stage": "queue_running", "child_pid": 999})
            with self.assertRaisesRegex(RuntimeError, "still runs"):
                transition.run_transition(root / "transition.json", inspector=lambda _: {"state": "S"})

    def test_structured_commands_reject_shell_strings(self):
        with self.assertRaises(ValueError): transition.validate_command("python prep.py && python train.py", "command")


if __name__ == "__main__":
    unittest.main()
