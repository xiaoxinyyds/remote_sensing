"""Scientific invariants for missing views, manifests and paired supervision."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from oatf.data.metadata import CHANNELS, MODALITIES, MetadataIndex, PatchRecord
from oatf.data.missing_schedule import GENERATOR_VERSION, MissingConfig, block_keep_indices, generate_plan
from oatf.data.loaders import seed_worker
from oatf.nextstage.data import (FrozenMissingDataset, MixedMissingDataset, apply_plan, build_loader,
                                  collate_views, resolve_manifest_path)
from oatf.protocol import Protocol, canonical_sha256


class FakeDataset(Dataset):
    def __init__(self, split="train", count=16):
        self.protocol = Protocol.from_file(PROJECT / "configs/protocol_v1_1.json")
        self.experiment_fold, self.split = 1, split
        self.modalities, self.reference_date = MODALITIES, "2018-09-01"
        dates = {"S2": (0, 30, 59, 60, 100), "S1A": (5, 50, 110), "S1D": (1, 40, 115)}
        fold = self.protocol.folds_for(1, split)[0]
        self.records = tuple(PatchRecord(i + 100, fold, dates, {k: tuple(range(len(v))) for k, v in dates.items()}) for i in range(count))
        self.patch_ids = tuple(r.patch_id for r in self.records)
        self.metadata = MetadataIndex(self.records, self.protocol.metadata_sha256, {r.patch_id: r for r in self.records})

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        result = {"label": torch.zeros(8, 8, dtype=torch.int64), "patch_id": r.patch_id, "fold": r.fold,
                  "modality_present": torch.ones(3, dtype=torch.bool),
                  "oracle_original_count": 987654, "source_dates": "must not be forwarded"}
        for m in MODALITIES:
            k = m.lower(); n = len(r.dates[m])
            result[k] = torch.arange(n, dtype=torch.float32)[:, None, None, None].expand(n, CHANNELS[m], 8, 8).clone()
            result[f"dates_{k}"] = torch.tensor(r.dates[m], dtype=torch.int64)
            result[f"mask_{k}"] = torch.ones(n, dtype=torch.bool)
        return result


def missing_config():
    return MissingConfig.from_file(PROJECT / "configs/missing_v1.json")


def make_plan(base, scenario="none", epoch=None):
    cfg = missing_config(); r = base.records[0]
    return generate_plan(r.dates, patch_id=r.patch_id, experiment_fold=base.experiment_fold,
                         scenario=cfg.scenarios[scenario], seed=cfg.seed, window=cfg.window,
                         anchors=cfg.anchors, epoch=epoch)


class MissingViewTests(unittest.TestCase):
    def test_real_day_interval_pairing_and_source_immutability(self):
        base = FakeDataset(); source = base[0]; plan = make_plan(base)
        plan["keep_indices"]["S2"] = block_keep_indices(source["dates_s2"].tolist(), 30, 60)
        view = apply_plan(source, plan)
        self.assertEqual(view["dates_s2"].tolist(), [0, 60, 100])
        self.assertEqual(view["s2"][:, 0, 0, 0].tolist(), [0, 3, 4])
        view["s2"].fill_(1000); view["label"].fill_(-100)
        self.assertEqual(source["s2"][:, 0, 0, 0].tolist(), [0, 1, 2, 3, 4])
        self.assertTrue(bool((source["label"] == 0).all()))
        self.assertNotIn("oracle_original_count", view)
        self.assertNotIn("source_dates", view)
        self.assertNotIn("missing_plan_id", view)
        self.assertNotIn("missing_scenario", view)

    def test_full_optical_missing_remains_masked_after_collate(self):
        base = FakeDataset(); view = apply_plan(base[0], make_plan(base, "optical_missing"))
        self.assertEqual(view["s2"].shape[0], 0)
        self.assertEqual(view["modality_present"].tolist(), [False, True, True])
        batch = collate_views([view, view])
        self.assertEqual(batch["s2"].shape[:2], (2, 1))
        self.assertFalse(bool(batch["mask_s2"].any()))
        self.assertTrue(bool(batch["mask_s1a"].all()))

    def test_plan_rejects_wrong_dates_invalid_indices_and_duplicates(self):
        base = FakeDataset(); sample = base[0]
        for indices in [[-1], [5], [2, 1], [1, 1], [True], [1.0]]:
            plan = make_plan(base); plan["keep_indices"]["S2"] = indices
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                apply_plan(sample, plan)
        plan = make_plan(base); plan["source_dates"]["S2"][0] = 2
        with self.assertRaises(ValueError):
            apply_plan(sample, plan)

    def test_same_patch_epoch_seed_reproduces_control_views(self):
        aug = {"enabled": True, "scenarios": ["none", "random_keep_50", "optical_missing"], "weights": [0.3, 0.4, 0.3], "seed": 37}
        a = MixedMissingDataset(FakeDataset(), missing_config=missing_config(), augmentation=aug)
        b = MixedMissingDataset(FakeDataset(), missing_config=missing_config(), augmentation=copy.deepcopy(aug))
        observed = set()
        for epoch in range(6):
            a.set_epoch(epoch); b.set_epoch(epoch)
            for i in range(8):
                random.seed(i + epoch); np.random.seed(i + 10)
                self.assertEqual(a.get_plan(i), b.get_plan(i))
                observed.add(a.scenario_for(a.patch_ids[i]))
                self.assertTrue(torch.equal(a[i]["s2"], b[i]["s2"]))
        self.assertEqual(observed, set(aug["scenarios"]))

    def test_epoch_changes_augmentation_not_just_global_rng(self):
        aug = {"enabled": True, "scenarios": ["none", "optical_missing"], "weights": [1, 1]}
        ds = MixedMissingDataset(FakeDataset(), missing_config=missing_config(), augmentation=aug)
        ds.set_epoch(0); first = [ds.scenario_for(p) for p in ds.patch_ids]
        ds.set_epoch(1); second = [ds.scenario_for(p) for p in ds.patch_ids]
        self.assertNotEqual(first, second)
        with self.assertRaises(ValueError): ds.set_epoch(True)
        with self.assertRaises(ValueError): ds.set_epoch(-1)

    def test_teacher_student_are_same_patch_and_independent_views(self):
        aug = {"enabled": True, "scenarios": ["optical_missing"], "weights": [1]}
        ds = MixedMissingDataset(FakeDataset(), missing_config=missing_config(), augmentation=aug, teacher=True)
        batch = collate_views([ds[0], ds[1]])
        self.assertEqual(set(batch), {"student", "teacher"})
        self.assertTrue(torch.equal(batch["student"]["patch_id"], batch["teacher"]["patch_id"]))
        self.assertFalse(bool(batch["student"]["mask_s2"].any()))
        self.assertTrue(bool(batch["teacher"]["mask_s2"].all()))
        self.assertNotIn("source_dates", batch["student"])
        bad = ds[0]; bad["teacher"]["patch_id"] += 1
        with self.assertRaises(ValueError): collate_views([bad])

    def test_forbids_teacher_evaluation_before_reading_data(self):
        for split in ["val", "test"]:
            with self.subTest(split=split), self.assertRaises(ValueError):
                build_loader({"training": {}}, "not-a-dataset", 1, split, teacher=True)
        with self.assertRaises(ValueError):
            MixedMissingDataset(FakeDataset("test"), missing_config=missing_config())

    def test_invalid_mixture_weights_are_rejected(self):
        for weights in [[0, 0], [-1, 2], [float("nan"), 1], [True, 1], [1]]:
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                MixedMissingDataset(FakeDataset(), missing_config=missing_config(), augmentation={
                    "enabled": True, "scenarios": ["none", "optical_missing"], "weights": weights})

    def test_worker_count_preserves_order_and_epoch_missing_views(self):
        aug = {"enabled": True, "scenarios": ["none", "random_keep_50", "optical_missing"],
               "weights": [0.3, 0.4, 0.3], "seed": 13}
        traces = []
        for workers in [0, 2]:
            ds = MixedMissingDataset(FakeDataset(count=8), missing_config=missing_config(), augmentation=aug)
            generator = torch.Generator().manual_seed(1)
            loader = DataLoader(ds, batch_size=4, shuffle=True, drop_last=False, num_workers=workers,
                                generator=generator, worker_init_fn=seed_worker, collate_fn=collate_views,
                                persistent_workers=False)
            epochs = []
            for epoch in [0, 1]:
                ds.set_epoch(epoch)
                epochs.append([(batch["patch_id"].tolist(), batch["lengths_s2"].tolist()) for batch in loader])
            traces.append(epochs)
        self.assertEqual(traces[0], traces[1])

    def test_shipped_manifest_layout_resolves_none_and_missing(self):
        config = {"data": {"protocol_path": "configs/protocol_v1_1.json", "missing_config": "configs/missing_v1.json", "manifest_root": "assets/missing_v1/manifests"}}
        for split in ["val", "test"]:
            for scenario in ["none", "block_drop_60d", "optical_missing"]:
                path = resolve_manifest_path(config, 1, split, scenario)
                self.assertTrue(path.is_file())
                self.assertEqual(path.parent.name, split)
        with self.assertRaises(ValueError): resolve_manifest_path(config, 1, "train")

    def test_manifest_is_authenticated_and_recomputed(self):
        base = FakeDataset("val", count=2); cfg = missing_config(); scenario = "block_drop_30d"
        manifest = {"schema_version": 1, "generator_version": GENERATOR_VERSION, "experiment_fold": 1,
                    "split": "val", "scenario": cfg.scenarios[scenario].as_dict(), "seed": cfg.seed,
                    "protocol_fingerprint": base.protocol.fingerprint, "missing_config_fingerprint": cfg.fingerprint,
                    "metadata_sha256": base.metadata.sha256, "patch_ids": list(base.patch_ids),
                    "patch_ids_sha256": canonical_sha256(list(base.patch_ids)),
                    "plans": {str(r.patch_id): generate_plan(r.dates, patch_id=r.patch_id, experiment_fold=1,
                              scenario=cfg.scenarios[scenario], seed=cfg.seed, window=cfg.window, anchors=cfg.anchors)
                              for r in base.records}}
        manifest["manifest_fingerprint"] = canonical_sha256(manifest)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"; path.write_text(json.dumps(manifest), encoding="utf-8")
            ds = FrozenMissingDataset(base, config=cfg, scenario=scenario, manifest_path=path)
            self.assertEqual(ds.manifest_fingerprint, manifest["manifest_fingerprint"])
            self.assertNotIn("missing_plan_id", ds[0])
            bad = copy.deepcopy(manifest); bad["plans"][str(base.patch_ids[0])]["keep_indices"]["S2"] = []
            content = {k: v for k, v in bad.items() if k != "manifest_fingerprint"}
            bad["manifest_fingerprint"] = canonical_sha256(content)
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "plan mismatch"):
                FrozenMissingDataset(base, config=cfg, scenario=scenario, manifest_path=path)


if __name__ == "__main__":
    unittest.main()
