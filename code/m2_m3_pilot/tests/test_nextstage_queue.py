"""Queue scheduling and aggregation tests; never launch real training."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
import torch
from oatf.protocol import canonical_sha256
from oatf.training.metrics import ConfusionMatrix

spec = importlib.util.spec_from_file_location("nextstage_queue", PROJECT / "server/run_queue.py")
queue = importlib.util.module_from_spec(spec); spec.loader.exec_module(queue)
torch.set_num_threads(1)


def metrics(cm):
    counter = ConfusionMatrix(); counter.matrix = torch.as_tensor(cm, dtype=torch.int64)
    return counter.compute()


def report_for(config, fold, ids=None, cm=None):
    ids = list(range(fold - 1, 2433, 5)) if ids is None else list(ids)
    matrix = torch.zeros((19, 19), dtype=torch.int64)
    matrix[0, 0] = len(ids)
    if cm is not None: matrix = torch.as_tensor(cm, dtype=torch.int64)
    r = {"patch_ids": ids, "expected_test_ids": ids, "complete_coverage": True,
         "sample_count": len(ids), "expected_sample_count": len(ids),
         "confusion_matrix": matrix.tolist(), "metrics": metrics(matrix)}
    return {"status": "complete", "formal_result": True, "experiment": config["experiment"],
        "experiment_fold": fold, "best_epoch": 47, "last_epoch_completed": 100,
        "trained_run_identity": {"config_sha256": canonical_sha256(config), "implementation_fingerprint": "fixture", "experiment_fold": fold, "normalization_sha256": f"norm{fold}"},
        "scenarios": {name: copy.deepcopy(r) for name in config["evaluation"]["test_scenarios"]}}


def write_formal_fixture(folder, config, fold):
    folder.mkdir(parents=True)
    report = report_for(config, fold)
    torch.save({"checkpoint_version": 1, "epoch": 47, "model_state": {"x": torch.tensor([1.])}, "run_identity": copy.deepcopy(report["trained_run_identity"])}, folder / "best.pt")
    torch.save({"checkpoint_version": 1, "epoch": 100, "best_epoch": 47,
                "run_identity": copy.deepcopy(report["trained_run_identity"])}, folder / "last.pt")
    report["checkpoint_sha256"] = queue.sha256(folder / "best.pt")
    (folder / "test_results.json").write_text(json.dumps(report), encoding="utf-8")
    return report


class QueueTests(unittest.TestCase):
    def test_dry_run_orders_pairs_within_fold_and_selects_batch_config(self):
        args = queue.build_parser().parse_args(["--suite", "m2_pair", "--folds", "1", "2",
            "--data-root", "unused", "--result-root", "unused", "--batch-size", "6", "--resume", "--dry-run"])
        result = queue.run_queue(args)
        self.assertEqual([(j["fold"], j["experiment"]) for j in result["jobs"]],
            [(1, "m2_features_b6"), (1, "m2_gap_b6"), (2, "m2_features_b6"), (2, "m2_gap_b6")])
        for job in result["jobs"]:
            self.assertIn("--test-after-training", job["argv"])
            self.assertEqual(job["argv"][job["argv"].index("--resume") + 1], "auto")

    def test_aggregation_uses_pooled_confusion_not_average_iou(self):
        config = json.loads((PROJECT / "configs/m2_gap.json").read_text(encoding="utf-8"))
        a = torch.zeros((19, 19), dtype=torch.int64); a[0, 0] = 9; a[0, 1] = 1
        b = torch.zeros((19, 19), dtype=torch.int64); b[0, 0] = 1; b[1, 1] = 99
        result = queue.aggregate_reports([report_for(config, 1, [1], a), report_for(config, 2, [2], b)], expected_patch_count=2)
        pooled = result["scenarios"]["none"]
        self.assertAlmostEqual(pooled["metrics"]["mIoU"], ((10 / 11) + (99 / 100)) * 50)
        self.assertNotAlmostEqual(pooled["metrics"]["mIoU"], pooled["fold_mean_mIoU"])
        self.assertFalse(result["formal_result"])
        with self.assertRaisesRegex(ValueError, "Duplicate cross-fold"):
            queue.aggregate_reports([report_for(config, 1, [1]), report_for(config, 2, [1])])

    def test_formal_report_rejects_smoke_missing_ids_or_bad_matrix(self):
        config = json.loads((PROJECT / "configs/m3_shared.json").read_text(encoding="utf-8"))
        with patch.object(queue, "implementation_fingerprint", return_value="fixture"):
            base = report_for(config, 1)
            queue.validate_fold_report(base, config, 1)
            bad = copy.deepcopy(base); bad["formal_result"] = False
            with self.assertRaises(ValueError): queue.validate_fold_report(bad, config, 1)
            bad = copy.deepcopy(base); bad["scenarios"]["none"]["patch_ids"] = [1, 1]
            with self.assertRaises(ValueError): queue.validate_fold_report(bad, config, 1)
            bad = copy.deepcopy(base); bad["scenarios"]["none"]["metrics"]["OA"] = 0
            with self.assertRaises(ValueError): queue.validate_fold_report(bad, config, 1)

    def test_preflight_rejects_tiny_failed_or_stale_stamps(self):
        config = json.loads((PROJECT / "configs/m2_gap.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td, patch.object(queue, "PROJECT", Path(td)), patch.object(queue, "implementation_fingerprint", return_value="fixture"), patch.object(queue, "runtime_signature", return_value={"gpu": "fixture"}):
            root = Path(td) / "outputs/preflight"; root.mkdir(parents=True)
            path = root / "m2_gap.json"
            stamp = {"passed": True, "tiny": False, "batch_size": 4,
                "config_sha256": canonical_sha256(config), "source_fingerprint": "fixture", "native_size": 128, "reserve_required_mib": 4096, "minimum_estimated_free_mib": 5000, "observed_min_free_mib": 5000, "runtime_signature": {"gpu": "fixture"}}
            path.write_text(json.dumps(stamp), encoding="utf-8"); queue.validate_preflight(config)
            for key, value in [("tiny", True), ("passed", False), ("batch_size", 8), ("source_fingerprint", "stale")]:
                bad = {**stamp, key: value}; path.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ValueError): queue.validate_preflight(config)

    def test_duplicate_queue_lock_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "gpu.lock"
            with queue._FileLock(path):
                with self.assertRaises(RuntimeError):
                    with queue._FileLock(path): pass

    def test_completed_folds_skip_children_and_make_full_summary(self):
        config = json.loads((PROJECT / "configs/m3_orbit.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td, patch.object(queue, "implementation_fingerprint", return_value="fixture"):
            root = Path(td)
            for fold in range(1, 6): write_formal_fixture(root / "m3_orbit" / f"fold_{fold}", config, fold)
            args = queue.build_parser().parse_args(["--suite", "m3_main", "--data-root", td,
                "--result-root", td, "--device", "cpu", "--resume"])
            def unexpected(*a, **k): raise AssertionError("Completed jobs must not launch training")
            result = queue.run_queue(args, process_factory=unexpected)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(len(result["done_jobs"]), 5)
            overall = json.loads((root / "m3_orbit/overall_results.json").read_text())
            self.assertTrue(overall["formal_result"])
            self.assertEqual(overall["scenarios"]["none"]["unique_test_patch_count"], 2433)

    def test_failed_child_stops_queue_without_publishing_overall(self):
        class FailedProcess:
            pid = 123456
            def poll(self): return 7
            def wait(self): return 7
        with tempfile.TemporaryDirectory() as td:
            args = queue.build_parser().parse_args(["--suite", "m3_main", "--folds", "1", "--data-root", td,
                "--result-root", td, "--device", "cpu", "--resume"])
            with self.assertRaisesRegex(RuntimeError, "exited 7"):
                queue.run_queue(args, process_factory=lambda *a, **k: FailedProcess(), poll_seconds=.001)
            state = json.loads((Path(td) / "queue/m3_main/state.json").read_text())
            self.assertEqual(state["status"], "error")
            self.assertFalse((Path(td) / "m3_orbit/overall_results.json").exists())


if __name__ == "__main__": unittest.main()
