"""Small CPU integration checks of training, coverage, KD and exact resume."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from oatf.nextstage import runner
from oatf.nextstage.engine import run_epoch

torch.set_num_threads(1)


class FakeProtocol:
    fingerprint = "f" * 64
    def folds_for(self, fold, split):
        groups = {"train": [(fold - 1 + i) % 5 + 1 for i in range(3)],
                  "val": [(fold + 2) % 5 + 1], "test": [(fold + 3) % 5 + 1]}
        return groups[split]


class FakeMetadata:
    sha256 = "a" * 64
    def ids_for_folds(self, folds):
        return [i for i in range(10) if i // 2 + 1 in folds]


class TinyDataset(Dataset):
    def __init__(self, fold, split):
        self.protocol, self.metadata = FakeProtocol(), FakeMetadata()
        self.patch_ids = tuple(self.metadata.ids_for_folds(self.protocol.folds_for(fold, split)))
        self.epoch = 0
        self.manifest_fingerprint = "test-fixture-manifest"
    def __len__(self):
        return len(self.patch_ids)
    def set_epoch(self, epoch):
        self.epoch = epoch
    def __getitem__(self, index):
        i = self.patch_ids[index]
        x = torch.randn(1, 1, 4, 4, generator=torch.Generator().manual_seed(i + 300))
        label = torch.full((4, 4), i % 3, dtype=torch.int64)
        label[0, 0] = -100
        return {"s2": x, "label": label, "patch_id": torch.tensor(i)}


def tiny_loader(config, data_root, fold, split, scenario="none", teacher=False, num_workers=None):
    del data_root, scenario, num_workers
    if teacher:
        raise AssertionError("This fixture does not expect KD views")
    dataset = TinyDataset(fold, split)
    generator = torch.Generator().manual_seed(config["training"]["seed"])
    return DataLoader(dataset, batch_size=config["training"]["batch_size"],
                      shuffle=split == "train", generator=generator, num_workers=0)


class TinyModel(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.drop = nn.Dropout2d(.15)
        self.head = nn.Conv2d(1, 19, 1)
    def forward(self, batch):
        return {"logits": self.head(self.drop(batch["s2"].mean(1)))}


class ConstantModel(nn.Module):
    def __init__(self, config=None):
        super().__init__(); self.offset = nn.Parameter(torch.tensor(0.))
    def forward(self, batch):
        b, _, _, h, w = batch["s2"].shape
        return {"logits": self.offset.expand(b, 19, h, w)}


def make_config(folder, epochs=2):
    norm = folder / "norm"; norm.mkdir(exist_ok=True)
    for i in range(1, 6):
        (norm / f"fold_{i}.json").write_text("{}", encoding="utf-8")
    config = {"schema_version": 1, "experiment": "tiny_integration",
        "model": {"variant": "b2"}, "modules": {"gate_mode": "none", "sar_mode": "independent"},
        "training": {"epochs": epochs, "batch_size": 2, "optimizer": "Adam", "scheduler": "none",
            "lr": .001, "seed": 1, "amp": False, "num_workers": 0,
            "betas": [.9, .999], "epsilon": 1e-8, "weight_decay": 0., "gradient_accumulation_steps": 1},
        "data": {"normalization_dir": str(norm)}, "augmentation": {"enabled": False},
        "distillation": {"enabled": False},
        "evaluation": {"selection_scenarios": ["none"], "test_scenarios": ["none"]}}
    path = folder / "config.json"; path.write_text(json.dumps(config), encoding="utf-8")
    return config, path


def args_for(config, folder, *extra):
    return runner.build_parser().parse_args(["--config", str(config), "--data-root", str(folder),
        "--run-dir", str(folder), "--device", "cpu", "--fold", "1", "--progress-seconds", "9999", *extra])


class TrainingTests(unittest.TestCase):
    def test_full_coverage_best_tie_and_smoke_certification(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td); _, config = make_config(folder)
            run = folder / "run"
            args = args_for(config, run, "--test-after-training")
            result = runner.run_training(args, model_factory=ConstantModel, loader_factory=tiny_loader)
            self.assertEqual(result["status"], "complete")
            self.assertFalse(result["formal_result"])
            self.assertEqual(result["best_epoch"], 1)
            self.assertEqual(result["last_epoch_completed"], 2)
            self.assertEqual(result["scenarios"]["none"]["patch_ids"], [8, 9])
            self.assertEqual(result["scenarios"]["none"]["metrics"]["valid_pixels"], 30)
            last = torch.load(run / "last.pt", weights_only=False)
            self.assertEqual([r["epoch"] for r in last["history"]], [1, 2])
            self.assertIn("validation", last["history"][0])

    def test_epoch_boundary_resume_matches_uninterrupted_dropout_updates(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td); _, config = make_config(folder)
            uninterrupted, resumed = folder / "full", folder / "resume"
            runner.run_training(args_for(config, uninterrupted), model_factory=TinyModel, loader_factory=tiny_loader)
            stopped = runner.run_training(args_for(config, resumed), model_factory=TinyModel,
                loader_factory=tiny_loader, stop_requested=lambda: (resumed / "last.pt").exists())
            self.assertEqual(stopped["status"], "stopped")
            self.assertEqual(stopped["last_complete_epoch"], 1)
            runner.run_training(args_for(config, resumed, "--resume", "auto"), model_factory=TinyModel, loader_factory=tiny_loader)
            a = torch.load(uninterrupted / "last.pt", weights_only=False)
            b = torch.load(resumed / "last.pt", weights_only=False)
            for key in a["model_state"]:
                self.assertTrue(torch.equal(a["model_state"][key], b["model_state"][key]), key)
            for i in a["optimizer_state"]["state"]:
                for key in a["optimizer_state"]["state"][i]:
                    self.assertTrue(torch.equal(a["optimizer_state"]["state"][i][key], b["optimizer_state"]["state"][i][key]))
            self.assertEqual(a["global_step"], b["global_step"])

    def test_changed_batch_config_cannot_resume(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td); cfg, path = make_config(folder)
            run = folder / "run"
            runner.run_training(args_for(path, run), model_factory=TinyModel, loader_factory=tiny_loader)
            saved_config = (run / "run_config.json").read_bytes()
            cfg["training"]["batch_size"] = 3; path.write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                runner.run_training(args_for(path, run, "--resume", "auto"), model_factory=TinyModel, loader_factory=tiny_loader)
            self.assertEqual(saved_config, (run / "run_config.json").read_bytes())

    def test_partial_epoch_does_not_publish_a_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td); _, path = make_config(folder)
            run = folder / "run"; calls = {"n": 0}
            def stop():
                calls["n"] += 1
                return calls["n"] >= 2
            result = runner.run_training(args_for(path, run), model_factory=TinyModel, loader_factory=tiny_loader, stop_requested=stop)
            self.assertEqual(result["status"], "stopped")
            self.assertFalse((run / "last.pt").exists())
            self.assertFalse((run / "test_results.json").exists())

    def test_all_ignore_batch_makes_no_optimizer_update(self):
        model = TinyModel(); before = copy.deepcopy(model.state_dict())
        source = {"s2": torch.randn(2, 1, 1, 4, 4), "label": torch.full((2, 4, 4), -100), "patch_id": torch.tensor([1, 2])}
        result = run_epoch(model, [source], device="cpu", optimizer=torch.optim.Adam(model.parameters()))
        self.assertEqual(result["optimizer_steps"], 0)
        self.assertEqual(result["skipped_all_ignore_batches"], 1)
        self.assertEqual(result["sample_count"], 2)
        self.assertEqual(result["metrics"]["valid_pixels"], 0)
        for k, v in before.items(): self.assertTrue(torch.equal(v, model.state_dict()[k]))

    def test_kd_teacher_frozen_and_validation_rejects_teacher(self):
        student, teacher = TinyModel(), TinyModel(); teacher.requires_grad_(False); teacher.eval()
        before = copy.deepcopy(teacher.state_dict())
        source = {"s2": torch.randn(2, 1, 1, 4, 4), "label": torch.zeros(2, 4, 4, dtype=torch.int64), "patch_id": torch.tensor([1, 2])}
        result = run_epoch(student, [{"student": source, "teacher": source}], device="cpu",
            optimizer=torch.optim.Adam(student.parameters()), teacher=teacher,
            distillation={"temperature": 2, "weight": .2, "min_confidence": 0})
        self.assertEqual(result["optimizer_steps"], 1)
        self.assertGreaterEqual(result["kd_loss"], 0)
        for k, v in before.items(): self.assertTrue(torch.equal(v, teacher.state_dict()[k]))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        with self.assertRaisesRegex(ValueError, "never run"):
            run_epoch(student, [source], device="cpu", teacher=teacher)

    def test_nonfinite_gradient_is_rejected_before_non_amp_update(self):
        class BadGradient(nn.Module):
            def __init__(self):
                super().__init__(); self.value = nn.Parameter(torch.tensor(0.))
            def forward(self, batch):
                logits = torch.zeros(batch["label"].shape[0], 19, 4, 4)
                logits[:, 0] = self.value.sqrt()
                return {"logits": logits}
        model = BadGradient()
        batch = {"s2": torch.randn(1, 1, 1, 4, 4),
                 "label": torch.ones(1, 4, 4, dtype=torch.int64), "patch_id": torch.tensor([1])}
        with self.assertRaisesRegex(FloatingPointError, "Nonfinite gradient"):
            run_epoch(model, [batch], device="cpu", optimizer=torch.optim.Adam(model.parameters()))
        self.assertEqual(float(model.value.detach()), 0.0)

    def test_teacher_must_match_fold_normalization_and_train_ids(self):
        identity = {"metadata_sha256": "a", "normalization_sha256": "b", "base_protocol_fingerprint": "c", "split_ids_sha256": {"train": "d"}}
        payload = {"fold": 1, "model_config": {"variant": "b2"}, "run_identity": {"experiment_fold": 1,
            "metadata_sha256": "a", "normalization_sha256": "b", "protocol_fingerprint": "c", "split_ids_sha256": {"train": "d"}}}
        runner.validate_teacher_metadata(payload, 1, identity)
        for field, value in [("experiment_fold", 2), ("normalization_sha256", "bad"), ("split_ids_sha256", {"train": "bad"})]:
            bad = copy.deepcopy(payload); bad["run_identity"][field] = value
            with self.assertRaises(ValueError): runner.validate_teacher_metadata(bad, 1, identity)


if __name__ == "__main__": unittest.main()
