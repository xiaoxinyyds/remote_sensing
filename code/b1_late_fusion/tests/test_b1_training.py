"""Small training experiments for loss, complete evaluation, and exact resume state."""

from __future__ import annotations

import copy
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "tools"))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from oatf.training.checkpoint import atomic_torch_save, capture_rng_state, load_checkpoint, restore_rng_state
from oatf.training.engine import run_epoch
from oatf.training.metrics import ConfusionMatrix
from verify_b1 import sample_batch
from test_data_contract import TinyPastis


class TinySamples(Dataset):
    def __init__(self, count=5, *, all_ignore=False):
        self.batch = sample_batch(batch_size=count)
        if all_ignore:
            self.batch["label"].fill_(-100)

    def __len__(self):
        return len(self.batch["label"])

    def __getitem__(self, index):
        return {key: value[index].clone() for key, value in self.batch.items()}


class TinySegmentation(nn.Module):
    """A real differentiable three-input head; isolates the training machinery."""
    def __init__(self, config=None):
        super().__init__()
        self.dropout = nn.Dropout2d(0.2)
        self.head = nn.Conv2d(16, 19, kernel_size=1)
        self.calls = 0

    def forward(self, batch):
        self.calls += 1
        features = []
        for key in ("s2", "s1a", "s1d"):
            mask = batch[f"mask_{key}"].to(batch[key].dtype)[:, :, None, None, None]
            features.append((batch[key] * mask).sum(1) / mask.sum(1).clamp_min(1))
        return {"logits": self.head(self.dropout(torch.cat(features, dim=1)))}


def tiny_loader(*, shuffle=False, all_ignore=False, seed=19):
    return DataLoader(TinySamples(all_ignore=all_ignore), batch_size=4,
                      shuffle=shuffle, drop_last=False,
                      generator=torch.Generator().manual_seed(seed), num_workers=0)


class MetricAndEpochTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_confusion_matrix_hand_calculation_and_gt_only_ignore(self):
        truth = torch.tensor([[[0, 0, 1, 1, -100]]])
        predicted = torch.tensor([[[0, 1, 1, 1, 18]]])
        cm = ConfusionMatrix()
        cm.update(predicted, truth)
        self.assertEqual(cm.matrix[:2, :2].tolist(), [[1, 1], [0, 2]])
        self.assertEqual(int(cm.matrix.sum()), 4)
        result = cm.compute()
        self.assertAlmostEqual(result["OA"], 75)
        self.assertAlmostEqual(result["mIoU"], (0.5 + 2/3) / 2 * 100)
        self.assertAlmostEqual(result["macro_F1"], (2/3 + 0.8) / 2 * 100)
        self.assertEqual(result["included_classes"], 2)
        self.assertIsNone(result["per_class_IoU"][18])

    def test_all_ignore_batch_skips_model_and_optimizer_without_nan(self):
        model = TinySegmentation()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        before = copy.deepcopy(model.state_dict())
        result = run_epoch(model, tiny_loader(all_ignore=True), device="cpu", optimizer=optimizer)
        self.assertEqual(result["sample_count"], 5)
        self.assertEqual(result["valid_pixels"], 0)
        self.assertEqual(result["optimizer_steps"], 0)
        self.assertEqual(result["skipped_all_ignore_batches"], 2)
        self.assertIsNone(result["loss"])
        self.assertIsNone(result["metrics"]["mIoU"])
        self.assertEqual(model.calls, 0)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    def test_evaluation_covers_tail_and_aggregates_loss_by_valid_pixels(self):
        model = TinySegmentation()
        loader = tiny_loader()
        loader.dataset.batch["label"][0, :8] = -100
        model.eval()
        with torch.no_grad():
            batch = loader.dataset.batch
            expected_sum = F.cross_entropy(model(batch)["logits"], batch["label"], ignore_index=-100, reduction="sum")
            expected_count = int((batch["label"] != -100).sum())
        result = run_epoch(model, loader, device="cpu")
        self.assertEqual(result["sample_count"], 5)
        self.assertEqual(result["batch_count"], 2)
        self.assertEqual(result["valid_pixels"], expected_count)
        self.assertEqual(int(result["confusion_matrix"].sum()), expected_count)
        self.assertAlmostEqual(result["loss"], float(expected_sum) / expected_count, places=6)

    def test_epoch_boundary_checkpoint_restores_optimizer_scaler_and_all_rngs(self):
        random.seed(7)
        np.random.seed(8)
        torch.manual_seed(9)
        loader = tiny_loader(shuffle=True)
        model = TinySegmentation()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        run_epoch(model, loader, device="cpu", optimizer=optimizer, scaler=scaler)
        with tempfile.TemporaryDirectory(prefix="oatf_b1_resume_test_") as folder:
            path = Path(folder) / "last.pth"
            atomic_torch_save(path, {"checkpoint_version": 1, "epoch": 1, "global_step": 2,
                                    "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                                    "scaler_state": scaler.state_dict(), "rng_state": capture_rng_state(loader, "cpu")})
            run_epoch(model, loader, device="cpu", optimizer=optimizer, scaler=scaler)
            expected_weights = copy.deepcopy(model.state_dict())
            expected_random = (random.random(), np.random.random(), torch.rand(3))
            restarted_loader = tiny_loader(shuffle=True, seed=999)
            restarted = TinySegmentation()
            restarted_optimizer = torch.optim.Adam(restarted.parameters(), lr=0.001)
            restarted_scaler = torch.amp.GradScaler("cpu", enabled=False)
            checkpoint = load_checkpoint(path)
            restarted.load_state_dict(checkpoint["model_state"])
            restarted_optimizer.load_state_dict(checkpoint["optimizer_state"])
            restarted_scaler.load_state_dict(checkpoint["scaler_state"])
            restore_rng_state(checkpoint["rng_state"], restarted_loader, "cpu")
            run_epoch(restarted, restarted_loader, device="cpu", optimizer=restarted_optimizer, scaler=restarted_scaler)
            for name, value in restarted.state_dict().items():
                torch.testing.assert_close(value, expected_weights[name], rtol=0, atol=0, msg=name)
            self.assertEqual(random.random(), expected_random[0])
            self.assertEqual(np.random.random(), expected_random[1])
            torch.testing.assert_close(torch.rand(3), expected_random[2], rtol=0, atol=0)


class TrainingCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        from oatf.protocol import Protocol
        self.directory = tempfile.TemporaryDirectory(prefix="oatf_b1_cli_test_")
        self.root = Path(self.directory.name)
        self.data_root = self.root / "data"
        self.data_root.mkdir()
        tiny = TinyPastis(self.data_root)
        # Enlarge the existing known-answer fixture to a real spatial size;
        # labels retain their four quadrants and semantic void quadrant.
        for folder in ("DATA_S2", "DATA_S1A", "DATA_S1D", "ANNOTATIONS"):
            for path in (self.data_root / folder).glob("*.npy"):
                array = np.load(path, allow_pickle=False)
                np.save(path, np.repeat(np.repeat(array, 8, axis=-2), 8, axis=-1))
        config = tiny.protocol.config
        config["data"]["spatial_size"] = 16
        config["training"]["batch_size"] = 4
        tiny.protocol = Protocol(config)
        protocol_path = self.root / "protocol.json"
        protocol_path.write_text(json.dumps(config), encoding="utf-8")
        normalizations = self.root / "normalization"
        normalizations.mkdir()
        (normalizations / "fold_1.json").write_bytes(tiny.stats_file().read_bytes())
        self.config = json.loads((PROJECT / "configs" / "b1_late_fusion.json").read_text(encoding="utf-8"))
        self.config["protocol_path"] = str(protocol_path)
        self.config["normalization_dir"] = str(normalizations)
        self.config["model"] = {"test_factory": "TinySegmentation", "num_classes": 19}
        self.config_path = self.root / "config.json"
        self.config_path.write_text(json.dumps(self.config), encoding="utf-8")
        self.run_dir = self.root / "run"

    def tearDown(self):
        self.directory.cleanup()

    def args(self, extra=()):
        from oatf.training.runner import build_parser
        return build_parser().parse_args([
            "--config", str(self.config_path), "--data-root", str(self.data_root),
            "--run-dir", str(self.run_dir), "--device", "cpu", "--num-workers", "0",
            "--epochs", "1", "--max-train-batches", "1", "--max-val-batches", "1", *extra])

    def execute(self, extra=()):
        from oatf.training.runner import run_training
        with redirect_stdout(io.StringIO()):
            return run_training(self.args(extra), model_factory=TinySegmentation)

    def test_tiny_cli_saves_best_last_and_explicit_evaluation_covers_full_test(self):
        from oatf.training.checkpoint import load_checkpoint
        result = self.execute()
        self.assertEqual(result["status"], "complete")
        for filename in ("best.pt", "last.pt", "run_config.json", "split_patch_ids.json", "metrics.jsonl"):
            self.assertTrue((self.run_dir / filename).is_file(), filename)
        self.assertFalse((self.run_dir / "test_results.json").exists())
        checkpoint = load_checkpoint(self.run_dir / "last.pt")
        self.assertEqual(checkpoint["epoch"], 1)
        self.assertEqual(checkpoint["global_step"], 1)
        self.assertEqual(checkpoint["run_identity"]["baseline"], "B1-late")
        self.assertEqual(checkpoint["run_identity"]["training"]["batch_size"], 4)
        self.assertTrue(checkpoint["run_identity"]["smoke_run"])
        for key in ("optimizer_state", "scaler_state", "rng_state", "history"):
            self.assertIn(key, checkpoint)
        report = self.execute(("--evaluate-only", "--checkpoint", "best"))
        self.assertEqual(report["sample_count"], 2)
        self.assertEqual(report["expected_sample_count"], 2)
        self.assertEqual(int(np.asarray(report["confusion_matrix"]).sum()), 2 * 3 * 8 * 8)
        self.assertTrue((self.run_dir / "test_results.json").is_file())

    def test_resume_of_complete_run_is_noop_and_changed_model_is_rejected(self):
        self.execute()
        checkpoint = self.run_dir / "last.pt"
        original = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        resumed = self.execute(("--resume", "auto"))
        self.assertEqual(resumed["status"], "complete")
        self.assertEqual(hashlib.sha256(checkpoint.read_bytes()).hexdigest(), original)
        changed = copy.deepcopy(self.config)
        changed["model"]["num_classes"] = 18
        self.config_path.write_text(json.dumps(changed), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            self.execute(("--resume", "auto"))
        self.assertEqual(hashlib.sha256(checkpoint.read_bytes()).hexdigest(), original)


if __name__ == "__main__":
    unittest.main(verbosity=2)
