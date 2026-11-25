"""CPU-only formal-runner tests with synthetic micro datasets and no result-directory access."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from oatf.protocol import Protocol, canonical_sha256
from oatf.training.checkpoint import load_checkpoint
from oatf.training.formal_runner import (
    _validate_formal_config,
    build_parser,
    is_strict_improvement,
    resolve_checkpoint,
    run_training,
    validate_run_identity,
)


class TinyConstantSegmenter(nn.Module):
    """Keep predictions constant while retaining a differentiable Adam parameter."""

    def __init__(self, config):
        super().__init__()
        self.config = copy.deepcopy(config)
        self.anchor = nn.Parameter(torch.tensor(0.0))

    def forward(self, batch):
        target = batch["label"]
        logits = torch.zeros((target.shape[0], 19, *target.shape[1:]), dtype=self.anchor.dtype)
        logits[:, 0] = 1.0 + self.anchor * 0.0
        return {"logits": logits}


class TinyMetadata:
    def __init__(self, sha256, ids):
        self.sha256 = sha256
        self._ids = ids

    def ids_for_folds(self, folds):
        return list(self._ids[tuple(folds)])


class TinyDataset(Dataset):
    def __init__(self, split, patch_ids, metadata):
        self.split = split
        self.patch_ids = tuple(patch_ids)
        self.metadata = metadata

    def __len__(self):
        return len(self.patch_ids)

    def __getitem__(self, index):
        return {
            "label": torch.zeros((2, 2), dtype=torch.int64),
            "patch_id": self.patch_ids[index],
            "fold": {"train": 1, "val": 4, "test": 5}[self.split],
        }


class FormalTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.protocol_path = PROJECT / "configs" / "protocol_v1_1.json"
        self.protocol = Protocol.from_file(self.protocol_path)
        self.normalization_dir = self.root / "normalization"
        self.normalization_dir.mkdir()
        (self.normalization_dir / "fold_1.json").write_text(
            json.dumps({"experiment_fold": 1, "synthetic_test_evidence": True}), encoding="utf-8"
        )
        self.ids = {"train": [101, 102, 103, 104, 105], "val": [201, 202, 203, 204, 205],
                    "test": [301, 302, 303, 304, 305]}
        self.metadata = TinyMetadata(self.protocol.metadata_sha256, {
            (1, 2, 3): self.ids["train"], (4,): self.ids["val"], (5,): self.ids["test"],
        })

    def tearDown(self):
        self.temporary.cleanup()

    def config(self, variant="b2"):
        return {
            "purpose": "cpu_synthetic_unit_test_not_a_formal_result",
            "model": {"variant": variant, "num_classes": 19},
            "training": {
                "epochs": 100, "batch_size": 4, "optimizer": "Adam", "lr": 0.001,
                "betas": [0.9, 0.999], "epsilon": 1e-8, "weight_decay": 0.0,
                "scheduler": "none", "gradient_accumulation_steps": 1,
                "amp": True, "seed": 1, "num_workers": 2,
            },
            "data": {
                "protocol_path": str(self.protocol_path),
                "normalization_dir": str(self.normalization_dir),
                "spatial_size": 128, "crop_size": 128, "crop_mode": "none_full_native_patch",
                "temporal_sampling": "all_original_observations", "split": "train",
            },
        }

    def config_path(self, variant="b2", name=None):
        path = self.root / (name or f"{variant}.json")
        path.write_text(json.dumps(self.config(variant)), encoding="utf-8")
        return path

    def loader_factory(self, root, fold, split, normalization_dir, *, protocol, num_workers):
        del root, normalization_dir, num_workers
        self.assertEqual(fold, 1)
        self.assertEqual(protocol.fingerprint, self.protocol.fingerprint)
        generator = torch.Generator().manual_seed(1)
        return DataLoader(TinyDataset(split, self.ids[split], self.metadata), batch_size=4,
                          shuffle=split == "train", drop_last=False, generator=generator, num_workers=0)

    def args(self, run_dir, *, variant="b2", epochs=2, resume=None, evaluate_only=False,
             test_after=False, max_test=None, config_name=None):
        values = [
            "--config", str(self.config_path(variant, config_name)),
            "--data-root", str(self.root / "unused_data_root"),
            "--run-dir", str(run_dir), "--fold", "1", "--device", "cpu",
            "--epochs", str(epochs), "--progress-seconds", "1000",
        ]
        if resume is not None:
            values.extend(("--resume", resume))
        if evaluate_only:
            values.extend(("--evaluate-only", "--checkpoint", "best"))
        if test_after:
            values.append("--test-after-training")
        if max_test is not None:
            values.extend(("--max-test-batches", str(max_test)))
        return build_parser().parse_args(values)

    def test_full_epochs_tail_best_tie_and_test_evidence(self):
        run_dir = self.root / "full_micro_run"
        result = run_training(self.args(run_dir, epochs=2, test_after=True),
                              model_factory=TinyConstantSegmenter, loader_factory=self.loader_factory)
        history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
        self.assertEqual(len(history), 2)
        for epoch in history:
            self.assertEqual(epoch["train"]["batch_count"], 2)
            self.assertEqual(epoch["train"]["sample_count"], 5)
            self.assertEqual(epoch["val"]["batch_count"], 2)
            self.assertEqual(epoch["val"]["sample_count"], 5)
            self.assertEqual(epoch["best_epoch"], 1)  # Equal 100% mIoU: strict tie keeps epoch 1.
        last = load_checkpoint(run_dir / "last.pt")
        best = load_checkpoint(run_dir / "best.pt")
        self.assertEqual(last["epoch"], 2)
        self.assertEqual(last["global_step"], 4)
        self.assertEqual(best["epoch"], 1)
        self.assertEqual(set(last["rng_state"]["loader_generators"]), {"train", "val"})
        for key in ("model_state", "optimizer_state", "scaler_state", "history", "run_identity"):
            self.assertIn(key, last)
        self.assertTrue((run_dir / "run_config.json").is_file())
        self.assertTrue((run_dir / "split_patch_ids.json").is_file())
        self.assertTrue((run_dir / "normalization.json").is_file())
        self.assertTrue((run_dir / "metrics.jsonl").is_file())
        self.assertEqual(result["best_epoch"], 1)
        self.assertEqual(result["checkpoint_epoch"], 1)
        self.assertTrue(result["sample_coverage"]["complete"])
        self.assertTrue(result["training_completion_verified"])
        self.assertFalse(result["formal_result"])  # epochs=2 is explicitly a smoke run.
        self.assertEqual(result["test_patch_ids_sha256"], canonical_sha256(self.ids["test"]))
        self.assertEqual(result["evaluated_patch_ids_sha256"], canonical_sha256(self.ids["test"]))
        self.assertEqual(result["checkpoint_sha256"], hashlib.sha256((run_dir / "best.pt").read_bytes()).hexdigest())
        self.assertEqual(len(result["confusion_matrix"]), 19)
        self.assertTrue(all(len(row) == 19 for row in result["confusion_matrix"]))
        self.assertEqual(result["metrics"]["mIoU"], 100.0)
        self.assertEqual(result["metrics"]["OA"], 100.0)
        self.assertEqual(result["metrics"]["macro_F1"], 100.0)
        saved = json.loads((run_dir / "test_results.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["trained_run_identity"]["candidate_id"], "B2-cross-modal")
        self.assertEqual(saved["trained_run_identity"]["data"]["spatial_size"], [128, 128])
        self.assertEqual(json.loads((run_dir / "test_confusion_matrix.json").read_text(encoding="utf-8")),
                         saved["confusion_matrix"])

    def test_incomplete_epoch_replays_from_last_boundary(self):
        run_dir = self.root / "resume_run"
        calls = {"count": 0}

        def stop_after_epoch_two_first_train_batch():
            calls["count"] += 1
            return calls["count"] >= 7

        stopped = run_training(self.args(run_dir, epochs=2), model_factory=TinyConstantSegmenter,
                               loader_factory=self.loader_factory,
                               stop_requested=stop_after_epoch_two_first_train_batch)
        self.assertEqual(stopped["status"], "stopped")
        self.assertEqual(load_checkpoint(run_dir / "last.pt")["epoch"], 1)
        self.assertEqual(len(json.loads((run_dir / "history.json").read_text(encoding="utf-8"))), 1)
        resumed = run_training(self.args(run_dir, epochs=2, resume="auto"),
                               model_factory=TinyConstantSegmenter, loader_factory=self.loader_factory)
        self.assertEqual(resumed["status"], "complete")
        last = load_checkpoint(run_dir / "last.pt")
        self.assertEqual(last["epoch"], 2)
        self.assertEqual(len(last["history"]), 2)
        self.assertEqual(last["history"][1]["train"]["sample_count"], 5)
        self.assertEqual(last["history"][1]["val"]["sample_count"], 5)

    def test_resume_rejects_cross_variant_without_replacing_evidence(self):
        run_dir = self.root / "identity_run"
        run_training(self.args(run_dir, epochs=1), model_factory=TinyConstantSegmenter,
                     loader_factory=self.loader_factory)
        protected = [run_dir / "run_config.json", run_dir / "last.pt", run_dir / "best.pt"]
        before = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected}
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            run_training(self.args(run_dir, variant="m1", epochs=1, resume="auto"),
                         model_factory=TinyConstantSegmenter, loader_factory=self.loader_factory)
        after = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected}
        self.assertEqual(before, after)

    def test_evaluate_only_uses_identity_subset_and_marks_limited_test(self):
        run_dir = self.root / "evaluation_run"
        run_training(self.args(run_dir, epochs=1), model_factory=TinyConstantSegmenter,
                     loader_factory=self.loader_factory)
        # A CLI budget difference is irrelevant to evaluation, while model/data/source IDs remain mandatory.
        result = run_training(self.args(run_dir, epochs=99, evaluate_only=True, max_test=1),
                              model_factory=TinyConstantSegmenter, loader_factory=self.loader_factory)
        self.assertTrue(result["evaluate_only"])
        self.assertEqual(result["evaluation_scope"], "limited_test_smoke")
        self.assertFalse(result["sample_coverage"]["complete"])
        self.assertFalse(result["formal_result"])
        self.assertEqual(result["sample_count"], 4)
        self.assertEqual(result["expected_sample_count"], 5)
        self.assertEqual(result["evaluated_patch_ids_sha256"], canonical_sha256(self.ids["test"][:4]))

    def test_queue_helpers_and_shipped_full_configs(self):
        run_dir = self.root / "queue"
        self.assertEqual(resolve_checkpoint("auto", run_dir), run_dir / "last.pt")
        self.assertEqual(resolve_checkpoint("last", run_dir), run_dir / "last.pt")
        self.assertEqual(resolve_checkpoint("best", run_dir), run_dir / "best.pt")
        self.assertTrue(is_strict_improvement(11.0, 10.0))
        self.assertFalse(is_strict_improvement(10.0, 10.0))
        self.assertFalse(is_strict_improvement(None, 10.0))
        self.assertFalse(is_strict_improvement(float("nan"), 10.0))
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            validate_run_identity({"candidate_id": "B1-late"}, {"candidate_id": "B2-cross-modal"}, evaluation=True)
        for variant in ("b2", "m1"):
            config = json.loads((PROJECT / "configs" / f"{variant}_full_candidate.json").read_text(encoding="utf-8"))
            formal = _validate_formal_config(config, self.protocol)
            self.assertEqual(formal["epochs"], 100)
            self.assertEqual(formal["batch_size"], 4)
            self.assertEqual(config["training"]["num_workers"], 2)
            self.assertEqual(config["data"]["crop_size"], 128)
            self.assertNotIn("default_crop_size", config["data"])


if __name__ == "__main__":
    unittest.main()
