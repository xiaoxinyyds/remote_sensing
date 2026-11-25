"""Pilot split, paired interventions, and real restricted-input loader checks."""
from __future__ import annotations

import copy
from datetime import date, timedelta
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from oatf.data.metadata import CHANNELS, MODALITIES, load_metadata
from oatf.data.missing_schedule import MissingConfig, generate_plan
from oatf.pilot.data import PilotProtocol, build_loader
from oatf.protocol import canonical_sha256


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def experiment(name):
    return load_json(PROJECT / "configs" / "pilot" / f"{name}.json")


def write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2), encoding="utf-8")


class PilotFixture:
    """Five real tiny patches; the holdout has conspicuously different values."""

    def __init__(self, root):
        self.root = Path(root)
        self.data = self.root / "data"
        self.data.mkdir()
        features = []
        reference = date(2018, 9, 1)
        self.arrays = {}
        for fold in range(1, 6):
            patch_id = 100 + fold
            properties = {"ID_PATCH": patch_id, "Fold": fold}
            for offset, modality in enumerate(MODALITIES):
                dates = list(range(offset, 461, 7 + offset))
                properties[f"dates-{modality}"] = [
                    (reference + timedelta(days=day)).strftime("%Y%m%d") for day in dates
                ]
                temporal = np.arange(len(dates), dtype=np.float32)[:, None, None, None] / 10
                spatial = np.arange(64, dtype=np.float32).reshape(1, 1, 8, 8) / 1000
                channels = np.arange(CHANNELS[modality], dtype=np.float32)[None, :, None, None] / 100
                value = 10000 if fold == 4 else fold
                array = value + temporal + spatial + channels
                folder = self.data / f"DATA_{modality}"
                folder.mkdir(exist_ok=True)
                np.save(folder / f"{modality}_{patch_id}.npy", array)
                self.arrays[patch_id, modality] = array
            labels = np.zeros((1, 8, 8), dtype=np.int16)
            labels[0, 0, 0] = 19
            target_dir = self.data / "ANNOTATIONS"
            target_dir.mkdir(exist_ok=True)
            np.save(target_dir / f"TARGET_{patch_id}.npy", labels)
            features.append({"type": "Feature", "properties": properties, "geometry": None})
        write_json(self.data / "metadata.geojson", {"type": "FeatureCollection", "features": features})
        protocol = load_json(PROJECT / "configs" / "pilot_protocol.json")
        protocol["data"]["metadata_sha256"] = hashlib.sha256((self.data / "metadata.geojson").read_bytes()).hexdigest()
        protocol["data"]["expected_patch_count"] = 5
        protocol["data"]["spatial_size"] = 8
        write_json(self.root / "configs" / "pilot_protocol.json", protocol)
        self.protocol = PilotProtocol(protocol)
        missing = load_json(PROJECT / "configs" / "pilot_missing.json")
        missing["base_protocol_fingerprint"] = self.protocol.fingerprint
        write_json(self.root / "configs" / "pilot_missing.json", missing)
        spec = importlib.util.spec_from_file_location("prepare_pilot_fixture", PROJECT / "tools" / "prepare_pilot.py")
        self.prepare_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.prepare_module)
        self.prepare_module.ROOT = self.root
        self.receipt = self.prepare_module.prepare(self.data)

    def config(self, name="m3_07_s2_s1a_s1d", active=None):
        value = experiment(name)
        value["data"] = {
            "protocol_path": str(self.root / "configs" / "pilot_protocol.json"),
            "normalization_path": str(self.root / "assets" / "pilot" / "normalization.json"),
            "missing_config": str(self.root / "configs" / "pilot_missing.json"),
            "manifest_root": str(self.root / "assets" / "pilot" / "manifests"),
        }
        value["training"]["num_workers"] = 0
        value["training"]["batch_size"] = 2
        if active is not None:
            value["pilot"]["active_modalities"] = list(active)
        return value


class PilotDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temp_parent = PROJECT / "outputs" / "test_pilot_data"
        cls.temp_parent.mkdir(parents=True, exist_ok=True)
        cls.temporary = tempfile.TemporaryDirectory(prefix="fixture_", dir=cls.temp_parent)
        cls.fixture = PilotFixture(cls.temporary.name)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_protocol_has_only_fixed_four_training_groups_and_one_validation_group(self):
        protocol = PilotProtocol.from_file(PROJECT / "configs" / "pilot_protocol.json")
        self.assertEqual(protocol.folds_for(1, "train"), [1, 2, 3, 5])
        self.assertEqual(protocol.folds_for(1, "val"), [4])
        with self.assertRaisesRegex(ValueError, "no final test"):
            protocol.folds_for(1, "test")
        for fold in (0, 2, True, 1.0):
            with self.subTest(fold=fold), self.assertRaises(ValueError):
                protocol.folds_for(fold, "train")
        for split in ({"train": [1, 2, 3], "val": [4]},
                      {"train": [1, 2, 3, 4], "val": [5]},
                      {"train": [1, 2, 3, 5], "val": [4], "test": [4]}):
            invalid = protocol.config
            invalid["pilot_split"] = split
            with self.subTest(split=split), self.assertRaises(ValueError):
                PilotProtocol(invalid)
        for field, value in (("temporal_sampling", "subsample"),):
            invalid = protocol.config
            invalid["data"][field] = value
            with self.assertRaises(ValueError):
                PilotProtocol(invalid)
        with self.assertRaisesRegex(ValueError, "train/val"):
            build_loader({}, "not-a-dataset", "test")

    def test_preparation_fits_training_only_and_freezes_authenticated_holdout_plans(self):
        fixture = self.fixture
        stats = load_json(fixture.root / "assets" / "pilot" / "normalization.json")
        self.assertEqual(stats["training_patch_ids"], [101, 102, 103, 105])
        self.assertEqual(stats["training_folds"], [1, 2, 3, 5])
        self.assertEqual(fixture.receipt["test_count"], 0)
        split = load_json(fixture.root / "assets" / "pilot" / "split_ids.json")
        self.assertEqual(split["val"], [104])
        self.assertIsNone(split["test"])
        for modality in MODALITIES:
            images = np.concatenate([fixture.arrays[patch_id, modality] for patch_id in [101, 102, 103, 105]], 0)
            expected_mean = images.astype(np.float64).mean((0, 2, 3))
            expected_std = images.astype(np.float64).std((0, 2, 3), ddof=0)
            np.testing.assert_allclose(stats["modalities"][modality]["mean"], expected_mean, rtol=1e-12)
            np.testing.assert_allclose(stats["modalities"][modality]["std"], expected_std, rtol=1e-12)
            self.assertLess(max(stats["modalities"][modality]["mean"]), 10)
        folder = fixture.root / "assets" / "pilot" / "manifests"
        before = {path.name: path.read_bytes() for path in folder.glob("*.json")}
        fixture.prepare_module.prepare(fixture.data)
        self.assertEqual(before, {path.name: path.read_bytes() for path in folder.glob("*.json")})
        for path in folder.glob("*.json"):
            manifest = load_json(path)
            content = {key: value for key, value in manifest.items() if key != "manifest_fingerprint"}
            self.assertEqual(manifest["manifest_fingerprint"], canonical_sha256(content))
            self.assertEqual(manifest["split"], "val")
            self.assertEqual(manifest["patch_ids_sha256"], canonical_sha256([104]))

    def test_all_seven_input_groups_limit_actual_training_and_validation_file_reads(self):
        original_load = np.load
        for count in range(1, 4):
            for active in itertools.combinations(("s2", "s1a", "s1d"), count):
                config = self.fixture.config(active=active)
                for split in ("train", "val"):
                    with self.subTest(active=active, split=split):
                        reads = []

                        def audited_load(path, *args, **kwargs):
                            reads.append(Path(path))
                            return original_load(path, *args, **kwargs)

                        with mock.patch("numpy.load", side_effect=audited_load):
                            loader = build_loader(config, self.fixture.data, split)
                            actual = list(loader)
                        self.assertTrue(actual)
                        for value in actual:
                            self.assertEqual({key for key in ("s2", "s1a", "s1d") if key in value}, set(active))
                            self.assertNotIn("teacher", value)
                            self.assertEqual(set(value["fold"].tolist()) <= ({1, 2, 3, 5} if split == "train" else {4}), True)
                            self.assertEqual(value["modality_present"].any(0).tolist(), [key in active for key in ("s2", "s1a", "s1d")])
                        for path in reads:
                            if path.parent.name.startswith("DATA_"):
                                self.assertIn(path.parent.name[5:].lower(), active)
                        self.assertEqual(loader.dataset.identity["active_modalities"], list(active))
                        self.assertEqual(loader.dataset.identity["training_ids_sha256"], canonical_sha256([101, 102, 103, 105]))

    def test_teacher_is_clean_same_patch_and_training_only(self):
        config = self.fixture.config("m2_06_gap_gate_kd")
        config["augmentation"] = {"enabled": True, "scenarios": ["optical_missing"], "weights": [1], "seed": 1}
        train = build_loader(config, self.fixture.data, "train")
        paired = next(iter(train))
        self.assertEqual(set(paired), {"student", "teacher"})
        torch.testing.assert_close(paired["student"]["patch_id"], paired["teacher"]["patch_id"])
        torch.testing.assert_close(paired["student"]["label"], paired["teacher"]["label"])
        self.assertFalse(bool(paired["student"]["mask_s2"].any()))
        self.assertTrue(bool(paired["teacher"]["mask_s2"].all()))
        for scenario in ("none", "optical_missing", "sar_missing"):
            validation = next(iter(build_loader(config, self.fixture.data, "val", scenario)))
            self.assertNotIn("student", validation)
            self.assertNotIn("teacher", validation)
            self.assertEqual(validation["patch_id"].tolist(), [104])
            self.assertNotIn("source_dates", validation)
            self.assertNotIn("observation_stats", validation)

    def test_single_track_removal_is_safe_when_the_group_already_omits_that_track(self):
        for active in (("s2",), ("s1a",), ("s1d",), ("s2", "s1d")):
            config = self.fixture.config(active=active)
            for scenario, dropped in (("s1a_missing", "s1a"), ("s1d_missing", "s1d")):
                with self.subTest(active=active, scenario=scenario):
                    if dropped not in active:
                        with self.assertRaisesRegex(ValueError, 'not applicable'):
                            build_loader(config, self.fixture.data, "val", scenario)
                        continue
                    value = next(iter(build_loader(config, self.fixture.data, "val", scenario)))
                    self.assertEqual({key for key in ("s2", "s1a", "s1d") if key in value}, set(active))
                    self.assertFalse(bool(value["modality_present"][:, ("s2", "s1a", "s1d").index(dropped)].any()))
                    if dropped in active:
                        self.assertFalse(bool(value[f"mask_{dropped}"].any()))

    def test_random_matched_30_45_60_pairs_count_window_and_identity_for_same_patch_epoch(self):
        missing = MissingConfig.from_file(PROJECT / "configs" / "pilot_missing.json")
        dates = {"S2": tuple(range(0, 461, 7)), "S1A": tuple(range(2, 461, 9)), "S1D": tuple(range(4, 461, 11))}
        saw_different_indices = False
        for days, patch_id, epoch in itertools.product((30, 45, 60), (0, 103, 4567), (None, 0, 1, 7)):
            arguments = dict(dates_by_modality=dates, patch_id=patch_id, experiment_fold=1,
                             seed=missing.seed, window=missing.window, anchors=missing.anchors, epoch=epoch)
            block = generate_plan(scenario=missing.scenarios[f"block_drop_{days}d"], **arguments)
            random = generate_plan(scenario=missing.scenarios[f"random_matched_{days}d"], **arguments)
            self.assertEqual(len(block["keep_indices"]["S2"]), len(random["keep_indices"]["S2"]))
            self.assertEqual(random["block_window"], block["block_window"])
            self.assertEqual(random["matched_reference"]["identity_sha256"], block["identity_sha256"])
            self.assertEqual(random["matched_reference"]["kept_count"], len(block["keep_indices"]["S2"]))
            for modality in ("S1A", "S1D"):
                self.assertEqual(random["keep_indices"][modality], list(range(len(dates[modality]))))
                self.assertEqual(block["keep_indices"][modality], list(range(len(dates[modality]))))
            saw_different_indices |= random["keep_indices"]["S2"] != block["keep_indices"]["S2"]
        self.assertTrue(saw_different_indices)

    def test_random_and_block_training_mixers_match_severity_for_each_patch_epoch(self):
        random = build_loader(self.fixture.config("m2_01_random_training"), self.fixture.data, "train").dataset
        block = build_loader(self.fixture.config("m2_02_block_training"), self.fixture.data, "train").dataset
        seen = set()
        for epoch in range(16):
            random.set_epoch(epoch)
            block.set_epoch(epoch)
            for index, patch_id in enumerate(random.patch_ids):
                random_name, block_name = random.scenario_for(patch_id), block.scenario_for(patch_id)
                expected = random_name.replace("random_matched_", "block_drop_")
                self.assertEqual(block_name, expected)
                seen.add(block_name)
                self.assertEqual(len(random.get_plan(index)["keep_indices"]["S2"]),
                                 len(block.get_plan(index)["keep_indices"]["S2"]))
        self.assertEqual(seen, {"none", "block_drop_30d", "block_drop_45d", "block_drop_60d"})

    def test_gate_kd_pairs_differ_only_in_their_declared_single_switch(self):
        def clean(name, switch):
            value = experiment(name)
            for field in ("experiment", "description_zh"):
                value.pop(field, None)
            value[switch[0]].pop(switch[1])
            return value

        pairs = [
            ("m2_04_simple_gate", "m2_05_gap_gate", ("modules", "gate_mode")),
            ("m2_07_simple_gate_kd", "m2_06_gap_gate_kd", ("modules", "gate_mode")),
            ("m2_05_gap_gate", "m2_06_gap_gate_kd", ("distillation", "enabled")),
            ("m2_04_simple_gate", "m2_07_simple_gate_kd", ("distillation", "enabled")),
            ("m3_07_s2_s1a_s1d", "m3_08_orbit_embedding", ("pilot", "orbit_embedding")),
            ("m3_08_orbit_embedding", "m3_09_prototype", ("prototype", "enabled")),
        ]
        for left, right, switch in pairs:
            with self.subTest(left=left, right=right):
                self.assertNotEqual(experiment(left)[switch[0]][switch[1]], experiment(right)[switch[0]][switch[1]])
                self.assertEqual(clean(left, switch), clean(right, switch))
        for name in load_json(PROJECT / "configs" / "pilot_plan.json")["suites"]["m3"][:7]:
            value = load_json(PROJECT / name)
            self.assertEqual(value["model"]["variant"], "b2")
            self.assertEqual(value["modules"]["sar_mode"], "shared")
            self.assertEqual(value["pilot"]["sar_features"], "adapter")
            self.assertTrue(value["pilot"]["orbit_gate"])
            self.assertFalse(value["pilot"]["orbit_embedding"])
            self.assertTrue(value["pilot"]["disable_modality_embedding"])


if __name__ == "__main__":
    unittest.main()
