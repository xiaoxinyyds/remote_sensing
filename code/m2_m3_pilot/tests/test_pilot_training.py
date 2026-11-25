"""Tiny CPU integration checks for the pilot's audit and resume boundaries."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from oatf.protocol import canonical_sha256
from oatf.pilot.training import (EarlyStopping, run, run_epoch, validate_config,
    validate_identity, validate_teacher_metadata, M2_SELECTION)


def config():
    return {"schema_version": 1, "experiment": "m2_00_teacher_clean",
        "model": {"variant": "b2"}, "modules": {"gate_mode": "none", "sar_mode": "independent"},
        "pilot": {"active_modalities": ["s2", "s1a", "s1d"], "sar_features": "plain"},
        "training": {"epochs": 100, "batch_size": 2, "optimizer": "Adam", "lr": .01,
            "amp": False, "seed": 11, "num_workers": 0,
            "early_stopping": {"min_epochs": 40, "patience": 15, "min_delta": 0.}},
        "augmentation": {"enabled": False}, "distillation": {"enabled": False},
        "prototype": {"enabled": False},
        "evaluation": {"selection_scenarios": list(M2_SELECTION),
            "validation_scenarios": [*M2_SELECTION, "optical_missing"]}}


class FakeProtocol:
    def folds_for(self, fold, split):
        assert fold == 1
        if split == "train": return [1, 2, 3, 5]
        if split == "val": return [4]
        raise AssertionError("A pilot must never request test data")


class TinyDataset(Dataset):
    def __init__(self, split, active):
        self.split, self.protocol = split, FakeProtocol()
        self.patch_ids = [1, 2, 3, 5] if split == "train" else [40, 41]
        self.identity = {"protocol_id": "pilot", "pilot_protocol_fingerprint": "split1235_4",
            "metadata_sha256": "meta", "normalization_sha256": "norm1235",
            "training_ids_sha256": canonical_sha256([1, 2, 3, 5]),
            "validation_ids_sha256": canonical_sha256([40, 41]), "active_modalities": active,
            "split": split, "patch_ids_sha256": canonical_sha256(self.patch_ids), "patch_count": len(self.patch_ids)}
        self.manifest_fingerprint = "frozen" if split == "val" else None
        self.epoch = 0

    def set_epoch(self, epoch): self.epoch = epoch
    def __len__(self): return len(self.patch_ids)
    def __getitem__(self, index):
        return {"x": torch.full((2, 2, 2), self.patch_ids[index] / 50.),
            "label": torch.tensor([[0, 1], [0, -100]]), "patch_id": self.patch_ids[index]}


class TinyModel(nn.Module):
    def __init__(self, unused):
        super().__init__()
        self.dropout, self.output = nn.Dropout2d(.2), nn.Conv2d(2, 19, 1)
    def forward(self, batch): return {"logits": self.output(self.dropout(batch["x"]))}


def loader(config, root, split, scenario="none", num_workers=None):
    del root, scenario, num_workers
    if split not in ("train", "val"):
        raise AssertionError("A pilot must never request test data")
    generator = torch.Generator().manual_seed(config["training"]["seed"])
    return DataLoader(TinyDataset(split, config["pilot"]["active_modalities"]), batch_size=2,
                      shuffle=split == "train", generator=generator)


def arguments(path, **kwargs):
    return SimpleNamespace(run_dir=Path(path), data_root=Path(path), device="cpu", epochs=4,
        max_train_batches=None, max_val_batches=None, num_workers=0, progress_seconds=1000.,
        resume=kwargs.get("resume"))


class PilotTrainingTests(unittest.TestCase):
    def test_full_predeclared_early_stop_is_a_pilot_not_smoke(self):
        with tempfile.TemporaryDirectory(dir=ROOT.parent) as directory:
            cfg = config(); cfg["training"]["lr"] = 1e-15
            args = arguments(directory); args.epochs = None
            result = run(cfg, args, model_factory=TinyModel, loader_factory=loader)
            self.assertEqual(result["last_epoch_completed"], 40)
            self.assertEqual(result["early_stop_reason"], "early_stopping_patience_exhausted")
            self.assertTrue(result["pilot_result"])
            self.assertFalse(result["smoke_run"])
            self.assertFalse(result["formal_result"])
            last = torch.load(Path(directory) / "last.pt", weights_only=False)
            self.assertEqual(last["early_stopping"]["bad_epochs"], 39)
            self.assertTrue(last["complete_epoch"])

    def test_fixed_early_stopping_waits_for_minimum_and_uses_strict_improvement(self):
        early, best = EarlyStopping(), None
        for epoch in range(1, 41):
            improved, stopped = early.update(20., best, epoch)
            if improved: best = 20.
            self.assertEqual(improved, epoch == 1)
            self.assertEqual(stopped, epoch == 40)
        self.assertEqual(early.bad_epochs, 39)
        improved, stopped = early.update(20.1, best, 41)
        self.assertTrue(improved); self.assertFalse(stopped)
        self.assertEqual(early.bad_epochs, 0)

    def test_resume_reproduces_rng_model_optimizer_history_and_loader_order(self):
        with tempfile.TemporaryDirectory(dir=ROOT.parent) as directory:
            uninterrupted, resumed = Path(directory) / "all", Path(directory) / "resumed"
            full = run(config(), arguments(uninterrupted), model_factory=TinyModel, loader_factory=loader)
            def stop_after_two():
                path = resumed / "last.pt"
                return path.exists() and torch.load(path, weights_only=False)["epoch"] >= 2
            stopped = run(config(), arguments(resumed), model_factory=TinyModel, loader_factory=loader,
                          stop_requested=stop_after_two)
            self.assertEqual(stopped["status"], "stopped")
            self.assertEqual(stopped["last_epoch_completed"], 2)
            continued = run(config(), arguments(resumed, resume="auto"), model_factory=TinyModel, loader_factory=loader)
            a, b = [torch.load(p / "last.pt", weights_only=False) for p in (uninterrupted, resumed)]
            for key in a["model_state"]:
                torch.testing.assert_close(a["model_state"][key], b["model_state"][key], rtol=0., atol=0.)
            self.assertEqual(a["global_step"], b["global_step"])
            self.assertEqual(a["early_stopping"], b["early_stopping"])
            self.assertEqual([r["train"]["patch_ids"] for r in a["history"]],
                             [r["train"]["patch_ids"] for r in b["history"]])
            self.assertEqual([r["validation_score"] for r in a["history"]],
                             [r["validation_score"] for r in b["history"]])
            self.assertEqual(full["best_epoch"], continued["best_epoch"])
            self.assertFalse(continued["pilot_result"]); self.assertFalse(continued["formal_result"])
            self.assertTrue(continued["smoke_run"])
            self.assertEqual(set(continued["scenarios"]), set(config()["evaluation"]["validation_scenarios"]))
            self.assertTrue(all(r["complete_coverage"] for r in continued["scenarios"].values()))
            self.assertTrue((resumed / "history.json").exists())
            self.assertTrue((resumed / "run_config.json").exists())
            self.assertEqual(json.loads((resumed / "progress.json").read_text())["phase"], "complete")

    def test_rejected_resume_preserves_saved_provenance(self):
        with tempfile.TemporaryDirectory(dir=ROOT.parent) as directory:
            args = arguments(directory); args.epochs = 1
            run(config(), args, model_factory=TinyModel, loader_factory=loader)
            before = (Path(directory) / "run_config.json").read_bytes()
            changed = config(); changed["training"]["lr"] = .02
            args.resume = "auto"
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                run(changed, args, model_factory=TinyModel, loader_factory=loader)
            self.assertEqual((Path(directory) / "run_config.json").read_bytes(), before)

    def test_validation_cannot_run_teacher_or_prototypes(self):
        values = loader(config(), None, "val")
        with self.assertRaisesRegex(ValueError, "training-only"):
            run_epoch(TinyModel({}), values, device="cpu", teacher=TinyModel({}))
        with self.assertRaisesRegex(ValueError, "training-only"):
            run_epoch(TinyModel({}), values, device="cpu", prototype={"enabled": True})

    def test_kd_runs_only_frozen_teacher_on_matched_complete_training_view(self):
        source = next(iter(loader(config(), None, "train")))
        paired = [{"student": source, "teacher": copy.deepcopy(source)}]
        student, teacher = TinyModel({}), TinyModel({})
        teacher.requires_grad_(False)
        before = {key: value.clone() for key, value in teacher.state_dict().items()}
        optimizer = torch.optim.Adam(student.parameters(), lr=.01)
        result = run_epoch(student, paired, device="cpu", optimizer=optimizer,
            teacher=teacher, distillation={"weight": .2, "temperature": 2., "min_confidence": 0.})
        self.assertEqual(result["optimizer_steps"], 1)
        self.assertGreater(result["kd_loss"], 0.)
        self.assertFalse(teacher.training)
        for key, value in teacher.state_dict().items():
            torch.testing.assert_close(before[key], value, rtol=0., atol=0.)
        paired[0]["teacher"]["patch_id"][0] = 900
        with self.assertRaisesRegex(ValueError, "IDs or GT labels differ"):
            run_epoch(student, paired, device="cpu", optimizer=optimizer, teacher=teacher)

    def test_identity_and_teacher_metadata_reject_other_split_norm_source_or_smoke(self):
        cfg = config()
        identity = {"protocol": "pilot_singleholdout_train1235_val4", "pilot_protocol_fingerprint": "split",
            "metadata_sha256": "meta", "normalization_sha256": "norm", "training_ids_sha256": "train",
            "validation_ids_sha256": "val", "implementation_fingerprint": "src", "model": cfg["model"],
            "pilot": cfg["pilot"], "experiment": cfg["experiment"], "config_sha256": canonical_sha256(cfg), "smoke_run": False}
        payload = {"complete_epoch": True, "epoch": 3, "run_identity": identity}
        validate_teacher_metadata(payload, identity, cfg)
        for key in ("normalization_sha256", "training_ids_sha256", "validation_ids_sha256", "implementation_fingerprint"):
            bad = copy.deepcopy(payload); bad["run_identity"][key] = "other"
            with self.assertRaises(ValueError): validate_teacher_metadata(bad, identity, cfg)
            with self.assertRaises(ValueError): validate_identity(bad["run_identity"], identity)
        bad = copy.deepcopy(payload); bad["run_identity"]["smoke_run"] = True
        with self.assertRaises(ValueError): validate_teacher_metadata(bad, identity, cfg)

    def test_config_enforces_selection_and_predeclared_stopping(self):
        validate_config(config())
        for field in ("selection", "early", "prototype"):
            bad = config()
            if field == "selection": bad["evaluation"]["selection_scenarios"] = ["none"]
            if field == "early": bad["training"]["early_stopping"]["patience"] = 2
            if field == "prototype": bad["prototype"] = {"enabled": True, "weight": .1, "temperature": .1}
            with self.assertRaises(ValueError): validate_config(bad)


if __name__ == "__main__":
    unittest.main()
