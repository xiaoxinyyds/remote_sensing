"""Small, independent examples for scientifically significant data invariants."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import numpy as np
import torch

from oatf.data.collate import pastis_collate
from oatf.data.metadata import load_metadata
from oatf.data.normalization import RunningMoments, TrainOnlyNormalizer
from oatf.data.pastis_adapter import PASTISAdapter
from oatf.protocol import Protocol, canonical_sha256


class TinyPastis:
    """Five official folds, two tiny patches per fold; no original files touched."""

    def __init__(self, root: Path):
        self.root = root
        self.features = []
        for key in ("S2", "S1A", "S1D"):
            (root / f"DATA_{key}").mkdir()
        (root / "ANNOTATIONS").mkdir()
        for fold in range(1, 6):
            for number in range(2):
                pid = fold * 100 + number
                dates = {str(i): 20180901 + i for i in range(3 + number)}
                properties = {"ID_PATCH": pid, "Fold": fold,
                              **{f"dates-{key}": dates.copy() for key in ("S2", "S1A", "S1D")}}
                self.features.append({"type": "Feature", "properties": properties, "geometry": None})
                for modality, channels in (("S2", 10), ("S1A", 3), ("S1D", 3)):
                    x = np.stack([np.full((channels, 2, 2), i, dtype=np.float32) for i in range(3 + number)])
                    np.save(root / f"DATA_{modality}" / f"{modality}_{pid}.npy", x)
                # Other target planes intentionally have different meanings/values.
                target = np.full((3, 2, 2), 999, dtype=np.int32)
                target[0] = [[0, 1], [18, 19]]
                np.save(root / "ANNOTATIONS" / f"TARGET_{pid}.npy", target)
        self.save_metadata()

    def save_metadata(self):
        self.metadata_bytes = json.dumps({"type": "FeatureCollection", "features": self.features}).encode()
        (self.root / "metadata.geojson").write_bytes(self.metadata_bytes)
        config = copy.deepcopy(Protocol.from_file().config)
        config["data"]["metadata_sha256"] = hashlib.sha256(self.metadata_bytes).hexdigest()
        config["data"]["spatial_size"] = 2
        # Keep the tiny odd-tail fixture at batch2, independent of production
        # protocol v1.1's batch4. This verifies [2,1] rather than mirroring defaults.
        config["training"]["batch_size"] = 2
        self.protocol = Protocol(config)

    def dataset(self, split="train", **kwargs):
        return PASTISAdapter(self.root, 1, split, protocol=self.protocol, **kwargs)

    def stats_file(self, *, training_ids=None, experiment_fold=1):
        ids = sorted(training_ids if training_ids is not None else [f * 100 + n for f in (1, 2, 3) for n in range(2)])
        artifact = {"schema_version": 1, "method": "train_only_population",
                    "experiment_fold": experiment_fold,
                    "protocol_fingerprint": self.protocol.fingerprint,
                    "metadata_sha256": self.protocol.metadata_sha256,
                    "training_patch_ids": ids, "training_patch_ids_sha256": canonical_sha256(ids),
                    "training_folds": [1, 2, 3], "modalities": {}}
        for key, channels in (("S2", 10), ("S1A", 3), ("S1D", 3)):
            artifact["modalities"][key] = {"count": 100, "mean": [5.0] * channels,
                                           "std": [2.0] * channels, "m2": [400.0] * channels}
        path = self.root / "stats.json"
        path.write_text(json.dumps(artifact), encoding="utf-8")
        return path


class DataContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="oatf_data_test_")
        self.data = TinyPastis(Path(self.directory.name))

    def tearDown(self):
        self.directory.cleanup()

    def test_official_folds_partition_every_patch_exactly_once(self):
        for experiment_fold in range(1, 6):
            datasets = [PASTISAdapter(self.data.root, experiment_fold, split,
                                      normalize=False, protocol=self.data.protocol)
                        for split in ("train", "val", "test")]
            groups = [set(ds.patch_ids) for ds in datasets]
            self.assertEqual([len(x) for x in groups], [6, 2, 2])
            self.assertFalse(groups[0] & groups[1])
            self.assertFalse(groups[0] & groups[2])
            self.assertFalse(groups[1] & groups[2])
            self.assertEqual(set.union(*groups), {f * 100 + n for f in range(1, 6) for n in range(2)})

    def test_label_plane_zero_and_ignore_mapping(self):
        sample = self.data.dataset(normalize=False)[0]
        self.assertTrue(torch.equal(sample["label"], torch.tensor([[0, 1], [18, -100]])))
        self.assertEqual(sample["label"].dtype, torch.int64)

    def test_padding_does_not_erase_a_real_zero_image_or_reference_day(self):
        dataset = self.data.dataset(normalize=False)
        sample0, sample1 = dataset[0], dataset[1]
        self.assertTrue(bool((sample0["s2"][0] == 0).all()))
        self.assertEqual(int(sample0["dates_s2"][0]), 0)
        batch = pastis_collate([sample0, sample1])
        for key, channels in (("s2", 10), ("s1a", 3), ("s1d", 3)):
            self.assertEqual(tuple(batch[key].shape), (2, 4, channels, 2, 2))
            self.assertEqual(batch[f"lengths_{key}"].tolist(), [3, 4])
            self.assertEqual(batch[f"mask_{key}"].tolist(), [[True, True, True, False], [True] * 4])
            self.assertTrue(torch.equal(batch[f"key_padding_mask_{key}"], ~batch[f"mask_{key}"]))
            self.assertTrue(bool((batch[key][0, 3] == 0).all()))

    def test_duplicate_dates_preserved_and_frames_stably_reordered(self):
        prop = self.data.features[0]["properties"]
        prop["dates-S2"] = {"2": 20180901, "0": 20180903, "3": 20180902, "1": 20180901}
        frames = np.stack([np.full((10, 2, 2), x, dtype=np.float32) for x in (30, 10, 20, 40)])
        np.save(self.data.root / "DATA_S2" / "S2_100.npy", frames)
        self.data.save_metadata()
        sample = self.data.dataset(normalize=False)[0]
        self.assertEqual(sample["dates_s2"].tolist(), [0, 0, 1, 2])
        self.assertEqual(sample["s2"][:, 0, 0, 0].tolist(), [10, 20, 40, 30])

    def test_numeric_frame_indices_are_not_lexicographically_sorted(self):
        prop = self.data.features[0]["properties"]
        prop["dates-S2"] = {str(i): 20180901 + i for i in reversed(range(12))}
        np.save(self.data.root / "DATA_S2" / "S2_100.npy",
                np.stack([np.full((10, 2, 2), i, dtype=np.float32) for i in range(12)]))
        self.data.save_metadata()
        sample = self.data.dataset(normalize=False)[0]
        self.assertEqual(sample["dates_s2"].tolist(), list(range(12)))
        self.assertEqual(sample["s2"][:, 0, 0, 0].tolist(), list(range(12)))

    def test_missing_frame_index_is_rejected(self):
        self.data.features[0]["properties"]["dates-S2"] = {"0": 20180901, "2": 20180902}
        self.data.save_metadata()
        with self.assertRaises(ValueError):
            self.data.dataset(normalize=False)

    def test_date_image_length_mismatch_is_rejected(self):
        self.data.features[0]["properties"]["dates-S2"] = {"0": 20180901}
        self.data.save_metadata()
        with self.assertRaises(ValueError):
            self.data.dataset(normalize=False)[0]

    def test_nonfinite_values_are_rejected(self):
        path = self.data.root / "DATA_S1A" / "S1A_100.npy"
        x = np.load(path)
        x[1, 0, 0, 0] = float("nan")
        np.save(path, x)
        with self.assertRaises(ValueError):
            self.data.dataset(normalize=False)[0]

    def test_unrecognized_semantic_class_is_rejected(self):
        path = self.data.root / "ANNOTATIONS" / "TARGET_100.npy"
        target = np.load(path)
        target[0, 0, 0] = 20
        np.save(path, target)
        with self.assertRaises(ValueError):
            self.data.dataset(normalize=False)[0]

    def test_changed_metadata_cannot_silently_use_old_protocol(self):
        original_protocol = self.data.protocol
        self.data.features[0]["properties"]["Fold"] = 2
        self.data.save_metadata()
        with self.assertRaises(ValueError):
            PASTISAdapter(self.data.root, 1, "train", normalize=False, protocol=original_protocol)

    def test_normalization_never_autofits_on_validation_data(self):
        with self.assertRaises((ValueError, FileNotFoundError)):
            self.data.dataset("val", normalize=True)

    def test_validation_and_test_apply_the_same_training_statistics(self):
        path = self.data.stats_file()
        for split in ("train", "val", "test"):
            sample = self.data.dataset(split, normalization_path=path)[0]
            for key in ("s2", "s1a", "s1d"):
                self.assertTrue(torch.equal(sample[key][0], torch.full_like(sample[key][0], -2.5)))
                self.assertTrue(torch.equal(sample[key][1], torch.full_like(sample[key][1], -2.0)))

    def test_statistics_fitted_on_validation_ids_are_rejected(self):
        path = self.data.stats_file(training_ids=[400, 401])
        with self.assertRaisesRegex(ValueError, "training patch IDs"):
            self.data.dataset("val", normalization_path=path)

    def test_statistics_from_another_experiment_fold_are_rejected(self):
        path = self.data.stats_file(experiment_fold=2)
        with self.assertRaisesRegex(ValueError, "another experiment fold"):
            self.data.dataset("test", normalization_path=path)

    def test_validation_loader_keeps_odd_tail_and_order(self):
        from oatf.data.loaders import build_dataloader

        extra = copy.deepcopy(self.data.features[6])  # Fold4 patch 400.
        extra["properties"]["ID_PATCH"] = 402
        self.data.features.append(extra)
        for modality in ("S2", "S1A", "S1D"):
            folder = self.data.root / f"DATA_{modality}"
            (folder / f"{modality}_402.npy").write_bytes((folder / f"{modality}_400.npy").read_bytes())
        target_dir = self.data.root / "ANNOTATIONS"
        (target_dir / "TARGET_402.npy").write_bytes((target_dir / "TARGET_400.npy").read_bytes())
        self.data.save_metadata()
        stats = self.data.stats_file()
        (self.data.root / "fold_1.json").write_bytes(stats.read_bytes())
        loader = build_dataloader(self.data.root, 1, "val", self.data.root,
                                  protocol=self.data.protocol, num_workers=0)
        batches = list(loader)
        self.assertEqual([b["patch_id"].tolist() for b in batches], [[400, 401], [402]])
        self.assertEqual(sum(len(b["patch_id"]) for b in batches), 3)

    def test_s2_only_uses_the_same_protocol_without_loading_sar_arrays(self):
        from oatf.data.loaders import build_dataloader

        stats = self.data.stats_file()
        (self.data.root / "fold_1.json").write_bytes(stats.read_bytes())
        # Removing SAR images proves they are not secretly loaded for S2-only.
        for modality in ("S1A", "S1D"):
            for path in (self.data.root / f"DATA_{modality}").glob("*.npy"):
                path.unlink()
        loader = build_dataloader(self.data.root, 1, "val", self.data.root,
                                  modalities=("S2",), protocol=self.data.protocol, num_workers=0)
        batch = next(iter(loader))
        self.assertIn("s2", batch)
        self.assertNotIn("s1a", batch)
        self.assertNotIn("s1d", batch)
        self.assertEqual(batch["modality_present"].tolist(), [[True, False, False]] * 2)


class RunningMomentTests(unittest.TestCase):
    def test_unequal_counts_require_weighted_mean_and_between_group_variance(self):
        # Averaging fold stds gives 0; the correct population std is sqrt(18.75).
        a = np.zeros((1, 1, 1, 1), dtype=np.float32)
        b = np.full((3, 1, 1, 1), 10.0, dtype=np.float32)
        left, right = RunningMoments(1), RunningMoments(1)
        left.update(a)
        right.update(b)
        left.merge(right)
        result = left.to_dict()
        self.assertEqual(result["count"], 4)
        np.testing.assert_allclose(result["mean"], [7.5], rtol=0, atol=1e-12)
        np.testing.assert_allclose(result["std"], [np.sqrt(18.75)], rtol=0, atol=1e-12)

    def test_per_band_streamed_statistics_match_direct_population_statistics(self):
        rng = np.random.default_rng(1)
        data = rng.normal(size=(7, 3, 2, 4)).astype(np.float32)
        state = RunningMoments(3)
        for chunk in (data[:2], data[2:3], data[3:]):
            state.update(chunk)
        result = state.to_dict()
        np.testing.assert_allclose(result["mean"], data.astype(np.float64).mean((0, 2, 3)), atol=1e-12)
        np.testing.assert_allclose(result["std"], data.astype(np.float64).std((0, 2, 3)), atol=1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
