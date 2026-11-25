"""Offline B2/M1 queue tests; all child processes and notifications are fake."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "server"))
import run_folds as queue


class FakeNotifier:
    def __init__(self):
        self.events = []
        self.accepted = set()

    def notify(self, event, title, body):
        self.events.append({"event": event, "title": title, "body": body})
        status = "already_sent" if event in self.accepted else "sent"
        self.accepted.add(event)
        return {"status": status, "event_id": event}

    def flush_pending(self):
        return {"results": [], "pending_count": 0}


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="oatf_b2_m1_queue_test_")
        self.root = Path(self.temp.name)
        self.project = self.root / "project"
        (self.project / "configs").mkdir(parents=True)
        self.results = self.root / "results"
        self.results.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def runner(self, variant="b2", **kwargs):
        return queue.QueueRunner(
            self.project, self.root / "data", self.results, variant,
            notifier=kwargs.pop("notifier", FakeNotifier()), poll_seconds=0.001, **kwargs,
        )

    def fixture(self, fold=1, variant="b2", epoch=100, progress_epoch=67, matrix=None, ids=None):
        label = queue.VARIANTS[variant]["label"]
        run = self.results / label / f"fold_{fold}"
        run.mkdir(parents=True, exist_ok=True)
        ids = ids or [f"fold-{fold}-sample-a", f"fold-{fold}-sample-b"]
        identity = {
            "variant": label, "fold": fold, "smoke_run": False, "effective_epochs": 100,
            "max_train_batches": None, "max_val_batches": None,
            "split_ids_sha256": {"test": queue.canonical_sha256(ids)},
        }
        queue.atomic_json(run / "run_config.json", {
            "run_identity": identity, "smoke_run": False, "effective_epochs": 100,
        })
        queue.atomic_json(run / "progress.json", {
            "status": "complete", "phase": "test_complete", "epoch": progress_epoch,
        })
        (run / "last.pt").write_bytes(f"last-{label}-{fold}".encode())
        (run / "best.pt").write_bytes(f"best-{label}-{fold}".encode())
        last = {"run_identity": identity, "epoch": epoch, "best_epoch": 67}
        best = {"run_identity": identity, "epoch": 67}
        if matrix is None:
            matrix = [[0] * queue.NUM_CLASSES for _ in range(queue.NUM_CLASSES)]
            matrix[0][0] = 2
        metrics = queue.metrics_from_confusion_matrix(matrix)
        report = {
            "phase": "test", "checkpoint": str((run / "best.pt").resolve()),
            "checkpoint_sha256": queue.file_sha256(run / "best.pt"), "checkpoint_epoch": 67,
            "trained_run_identity": identity, "test_ids": ids, "expected_test_ids": ids,
            "sample_count": len(ids), "expected_sample_count": len(ids),
            "metrics": metrics,
        }
        queue.atomic_json(run / "test_confusion_matrix.json", matrix)
        queue.atomic_json(run / "test_results.json", report)
        return run, last, best, report

    def checkpoint_patch(self, fixtures):
        checkpoints = {}
        for run, last, best, _ in fixtures:
            checkpoints[str(run / "last.pt")] = last
            checkpoints[str(run / "best.pt")] = best
        return patch.object(queue, "_load_checkpoint", side_effect=lambda path: checkpoints[str(path)])

    def overall(self):
        return {
            "primary": {key: 80.0 for key in queue.METRIC_KEYS},
            "secondary": {
                **{f"fold_mean_{key}": 79.0 for key in queue.METRIC_KEYS},
                **{f"fold_sample_std_{key}": 1.0 for key in queue.METRIC_KEYS},
            },
        }

    def test_complete_progress_does_not_certify_missing_checkpoints(self):
        run = self.results / "B2" / "fold_1"
        run.mkdir(parents=True)
        queue.atomic_json(run / "progress.json", {"status": "complete", "phase": "complete", "epoch": 100})
        self.assertEqual(queue.training_evidence(run, 1, "b2")["status"], "incomplete")

    def test_identity_adapter_is_strict_and_supports_one_explicit_variant_alias(self):
        base = {
            "variant": "B2", "fold": 1, "effective_epochs": 100, "smoke_run": False,
            "max_train_batches": None, "max_val_batches": None,
        }
        self.assertIsNone(queue._identity_error(base, 1, "b2"))
        alias = dict(base)
        alias.pop("variant")
        alias["experiment"] = "B2"
        self.assertIsNone(queue._identity_error(alias, 1, "b2"))
        bad_values = [
            {"variant": "M1"}, {"fold": 2}, {"effective_epochs": 1}, {"smoke_run": True},
            {"max_train_batches": 2}, {"max_val_batches": 2},
        ]
        for change in bad_values:
            with self.subTest(change=change):
                self.assertIsNotNone(queue._identity_error({**base, **change}, 1, "b2"))
        missing = dict(base)
        missing.pop("max_train_batches")
        self.assertIsNotNone(queue._identity_error(missing, 1, "b2"))
        self.assertIsNotNone(queue._identity_error({**base, "experiment": "M1"}, 1, "b2"))

    def test_last_epoch_must_be_100_and_test_progress_can_use_best_epoch(self):
        run, last, best, _ = self.fixture(epoch=71)
        with patch.object(queue, "_load_checkpoint", side_effect=lambda path: last if path.name == "last.pt" else best):
            self.assertEqual(queue.training_evidence(run, 1, "b2")["status"], "incomplete")
            last["epoch"] = 100
            evidence = queue.training_evidence(run, 1, "b2")
            self.assertEqual(evidence["status"], "complete")
            self.assertEqual(evidence["progress"]["epoch"], 67)
            self.assertEqual(queue.validate_test_results(run, 1, "b2", evidence)["sample_count"], 2)

    def test_test_requires_best_sha_full_ids_and_matrix_consistent_metrics(self):
        run, last, best, report = self.fixture()
        with patch.object(queue, "_load_checkpoint", side_effect=lambda path: last if path.name == "last.pt" else best):
            evidence = queue.training_evidence(run, 1, "b2")
            changes = [
                {"sample_count": 1}, {"checkpoint_sha256": "wrong"}, {"checkpoint_epoch": 66},
                {"test_ids": report["test_ids"][:1]},
                {"expected_test_ids": ["replacement-a", "replacement-b"]},
                {"metrics": {**report["metrics"], "macro_F1": 1.0}},
            ]
            for change in changes:
                with self.subTest(change=change):
                    queue.atomic_json(run / "test_results.json", {**report, **change})
                    self.assertIsNone(queue.validate_test_results(run, 1, "b2", evidence))

    def test_training_command_matches_integration_contract(self):
        child = Mock()
        child.pid = 321
        child.poll.return_value = 0
        popen = Mock(return_value=child)
        instance = self.runner(popen_factory=popen, preflight_fn=lambda *args: None)
        with patch.object(queue, "probe_training_lock", return_value=False):
            instance._launch(3, "training")
        command = popen.call_args.args[0]
        expected = [
            str(instance.python), "-B", "train_experiment.py", "--config",
            str((self.project / "configs" / "b2_full_candidate.json").resolve()),
            "--data-root", str((self.root / "data").resolve()), "--run-dir",
            str((self.results / "B2" / "fold_3").resolve()), "--fold", "3", "--device", "cuda",
            "--resume", "auto", "--test-after-training",
        ]
        self.assertEqual(command, expected)
        self.assertNotIn("--evaluate-only", command)

    def test_live_training_is_adopted_without_duplicate_launch(self):
        run = self.results / "B2" / "fold_1"
        run.mkdir(parents=True)
        (run / "launcher.pid").write_text("123")
        instance = self.runner(sleep_fn=lambda _: None)
        instance._launch = Mock(side_effect=AssertionError("duplicate"))
        with (patch.object(queue, "matching_training_pid", side_effect=[True, False]),
              patch.object(queue, "probe_training_lock", side_effect=[True, False]),
              patch.object(queue, "process_started_at", return_value=0)):
            self.assertTrue(instance._wait_existing(1))
        instance._launch.assert_not_called()
        self.assertEqual(instance.state["status"], "waiting_existing")

    def test_incomplete_existing_process_cannot_advance_or_restart(self):
        instance = self.runner()
        instance._wait_existing = Mock(return_value=True)
        instance._launch = Mock()
        with patch.object(queue, "training_evidence", return_value={"status": "incomplete", "reason": "epoch71"}):
            with self.assertRaises(queue.QueueFailure):
                instance._run_fold(1)
        instance._launch.assert_not_called()

    def test_nonzero_child_exit_is_an_error(self):
        instance = self.runner(preflight_fn=lambda *args: None)
        child = Mock()
        child.poll.return_value = 1
        with self.assertRaises(queue.QueueFailure):
            instance._wait_for_child(child, 1, started=0)

    def test_serial_train_evidence_test_order_and_notifications_2_4_5(self):
        notifier = FakeNotifier()
        instance = self.runner(notifier=notifier)
        trained, tested, order = set(), set(), []
        instance._wait_existing = Mock(return_value=False)

        def launch(fold, stage):
            self.assertEqual(tested, set(range(1, fold)))
            if stage == "best_test":
                self.assertIn(fold, trained)
                tested.add(fold)
            else:
                self.assertEqual(stage, "training")
                trained.add(fold)
            order.append((stage, fold))

        instance._launch = launch

        def evidence(path, fold, variant):
            return {"status": "complete" if fold in trained else "incomplete", "run_identity": {"variant": "B2"}}

        def report(path, fold, variant, *unused):
            if fold not in tested:
                return None
            return {"metrics": {key: 60.0 + fold for key in queue.METRIC_KEYS},
                    "checkpoint_epoch": 67, "sample_count": 2}

        with (patch.object(queue, "training_evidence", side_effect=evidence),
              patch.object(queue, "validate_test_results", side_effect=report),
              patch.object(queue, "aggregate_results", return_value=self.overall())):
            self.assertEqual(instance.run(), 0)
        self.assertEqual(order, [(stage, fold) for fold in range(1, 6) for stage in ("training", "best_test")])
        self.assertEqual([item["event"] for item in notifier.events], [
            "oatf_b2_m1_b2_fold_2_complete", "oatf_b2_m1_b2_fold_4_complete",
            "oatf_b2_m1_b2_fold_5_complete",
        ])
        final = notifier.events[-1]["body"]
        for text in ("B2", "mIoU", "OA", "macro_F1", str(self.results / "B2" / "overall_results.json")):
            self.assertIn(text, final)
        self.assertEqual(instance.state["done_folds"], [1, 2, 3, 4, 5])
        self.assertEqual(instance.state["status"], "complete")

    def test_failure_notification_has_variant_fold_stage_and_summary(self):
        notifier = FakeNotifier()
        instance = self.runner(notifier=notifier)
        attempted = []

        def fail(fold):
            attempted.append(fold)
            instance.current_fold = fold
            instance.current_stage = "training_evidence"
            raise queue.QueueFailure("OOM while validating epoch")

        instance._run_fold = fail
        self.assertEqual(instance.run(), 1)
        self.assertEqual(attempted, [1])
        self.assertEqual(instance.state["status"], "failed")
        self.assertEqual(instance.state["failed_stage"], "training_evidence")
        body = notifier.events[-1]["body"]
        for text in ("B2", "折：1", "阶段：training_evidence", "OOM while validating epoch"):
            self.assertIn(text, body)
        self.assertTrue(notifier.events[-1]["event"].startswith("oatf_b2_m1_b2_queue_error_fold_1_"))

    def test_notification_transport_failure_never_interrupts_training_queue(self):
        notifier = Mock()
        notifier.notify.side_effect = OSError("offline")
        notifier.flush_pending.side_effect = OSError("offline")
        instance = self.runner(notifier=notifier)
        instance._run_fold = Mock(side_effect=lambda fold: instance.state["done_folds"].append(fold))
        with patch.object(queue, "aggregate_results", return_value=self.overall()):
            self.assertEqual(instance.run(), 0)
        self.assertEqual(instance.state["status"], "complete")
        self.assertEqual(instance.state["done_folds"], [1, 2, 3, 4, 5])

    def test_normal_queue_stop_never_terminates_training_child(self):
        instance = self.runner(stop_requested=lambda: True)
        child = Mock()
        instance.current_process = child
        instance.current_pid = 123
        self.assertEqual(instance.run(), 0)
        self.assertEqual(instance.state["status"], "queue_stopped")
        child.terminate.assert_not_called()
        child.kill.assert_not_called()

    def test_variant_roots_locks_and_event_names_are_isolated(self):
        b2, m1 = self.runner("b2"), self.runner("m1")
        self.assertEqual(b2.variant_root, self.results / "B2")
        self.assertEqual(m1.variant_root, self.results / "M1")
        self.assertEqual(b2.state_dir, self.results / "queue" / "b2")
        self.assertEqual(m1.state_dir, self.results / "queue" / "m1")
        self.assertNotEqual(b2._event("fold_5_complete"), m1._event("fold_5_complete"))
        self.assertNotEqual(b2.state_dir / ".queue.lock", m1.state_dir / ".queue.lock")

    def test_aggregate_sums_matrices_then_computes_and_reports_fold_statistics(self):
        fixtures = []
        for fold in range(1, 6):
            matrix = [[0] * queue.NUM_CLASSES for _ in range(queue.NUM_CLASSES)]
            matrix[0][0] = 2
            if fold == 2:
                matrix[0][0] = 1
                matrix[0][1] = 1
            fixtures.append(self.fixture(fold=fold, matrix=matrix))
        with self.checkpoint_patch(fixtures):
            summary = queue.aggregate_results(self.results / "B2", "b2")
        self.assertEqual(summary["total_test_samples"], 10)
        self.assertEqual(summary["unique_test_samples"], 10)
        self.assertAlmostEqual(summary["primary"]["OA"], 90.0)
        # Overall class 0 has IoU=9/10; class 1 has one false positive and IoU=0.
        self.assertAlmostEqual(summary["primary"]["mIoU"], 45.0)
        self.assertAlmostEqual(summary["primary"]["macro_F1"], 100 * 9 / 19)
        # Fold 2 alone has mIoU=25 and macro-F1=100/3; the other folds are 100.
        self.assertAlmostEqual(summary["secondary"]["fold_mean_mIoU"], 85.0)
        self.assertAlmostEqual(summary["secondary"]["fold_mean_macro_F1"], 260 / 3)
        self.assertGreater(summary["secondary"]["fold_sample_std_mIoU"], 0)
        self.assertIn("fold_sample_std_macro_F1", summary["secondary"])
        matrix = json.loads((self.results / "B2" / "overall_confusion_matrix.json").read_text())
        self.assertEqual(matrix[0][0], 9)
        self.assertEqual(matrix[0][1], 1)

    def test_aggregate_rejects_cross_fold_test_id_overlap(self):
        shared = ["shared-a", "shared-b"]
        fixtures = [self.fixture(fold=1, ids=shared)]
        fixtures.extend(self.fixture(fold=fold, ids=shared if fold == 2 else None) for fold in range(2, 6))
        with self.checkpoint_patch(fixtures):
            with self.assertRaisesRegex(RuntimeError, "overlap"):
                queue.aggregate_results(self.results / "B2", "b2")

    def test_completed_queue_restart_verifies_but_never_relaunches(self):
        fixtures = [self.fixture(fold=fold) for fold in range(1, 6)]
        instance = self.runner()
        instance._launch = Mock(side_effect=AssertionError("must not retrain"))
        with self.checkpoint_patch(fixtures):
            self.assertEqual(instance.run(), 0)
        instance._launch.assert_not_called()
        self.assertEqual(instance.state["status"], "complete")


if __name__ == "__main__":
    unittest.main(verbosity=2)
