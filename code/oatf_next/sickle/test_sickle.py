"""Offline tests. The raw conversion test writes tiny generated 10 m GeoTIFFs."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from .dataset import BANDS, SickleDataset, sickle_collate
from .prepare import TABLE, acquisition, inspect_cache, prepare, resize, table
from .synthetic import create


class SickleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.out = self.base / "cache"

    def test_padding_and_hidden_test(self):
        create(self.out)
        ds = SickleDataset(self.out, "train")
        self.assertEqual(ds.splits, ("train", "val"))
        self.assertTrue(ds.stats["synthetic"])
        with self.assertRaises(ValueError):
            SickleDataset(self.out, "test")
        samples = [ds[0], ds[1]]
        samples[0]["s1"].zero_()
        b = sickle_collate(samples)
        self.assertEqual(tuple(b["s1"].shape), (2, 4, 2, 32, 32))
        self.assertEqual(tuple(b["s2"].shape), (2, 5, 10, 32, 32))
        self.assertEqual(b["mask_s1"][0].tolist(), [True, True, True, False])
        self.assertEqual(b["mask_s2"][0].tolist(), [True] * 4 + [False])
        self.assertEqual(b["dates_s1"][0, -1].item(), 0)
        self.assertTrue(b["modality_present"].all())
        self.assertEqual(b["label"].dtype, torch.int64)

    def test_hash_failure(self):
        create(self.out, with_test=True)
        self.assertEqual(len(SickleDataset(self.out, "test")), 2)
        (self.out / "tiles" / "1.npz").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "checksum"):
            inspect_cache(self.out)

    def test_stats_and_partition_failure(self):
        create(self.out)
        path = self.out / "manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["stats"]["s2"]["mean"][1] += 1
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "statistics"):
            inspect_cache(self.out)
        manifest["stats"]["split_sha256"] = "00"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "split checksum"):
            SickleDataset(self.out, "train")

    def write_table(self, split_rows):
        with (self.base / TABLE).open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows([["UNIQUE_ID", "PLOT_ID", "SPLIT", "YEAR", "STANDARD_SEASON"]]
                                    + [[i, p, s, 2019, "dec-may"] for i, p, s in split_rows])

    def test_repeated_id_and_cross_split_plot(self):
        self.write_table([(0, 11, "train"), (0, 12, "val")])
        with self.assertRaisesRegex(ValueError, "UNIQUE_ID"):
            table(self.base, False)
        self.write_table([(0, 11, "train"), (1, 11, "val")])
        with self.assertRaisesRegex(ValueError, "crosses splits"):
            table(self.base, False)

    def test_filenames_and_nearest_resize(self):
        names = ["T44PMT_20200101T050201_p.npz", "20200101T050201_x.npz",
                 "S1B_IW_GRDH_1SDV_20200101T002006_x.npz"]
        for p, s in zip(names, ("s2", "s2", "s1")):
            self.assertEqual(acquisition(Path(p), s).isoformat(), "2020-01-01")
        small = np.arange(4).reshape(2, 2)
        np.testing.assert_array_equal(resize(small), small.repeat(16, 0).repeat(16, 1))

    def test_incomplete_raw(self):
        self.write_table([(0, 11, "train"), (1, 12, "val")])
        with self.assertRaisesRegex(FileNotFoundError, "missing masks"):
            prepare(self.base, self.out, toy=True)
        self.assertFalse((self.out / "manifest.json").exists())

    def test_raw_conversion(self):
        try:
            import rasterio
        except ImportError:
            self.skipTest("Install rasterio to exercise GeoTIFF conversion")
        self.write_table([(0, 11, "train"), (1, 12, "val"), (2, 13, "test")])
        masks = self.base / "masks" / "10m"
        masks.mkdir(parents=True)
        for uid, plot in [(0, 11), (1, 12)]:
            # Reserve the left half for the current split. Adjacent plots must be hidden.
            pp = np.full((32, 32), 23 - plot, dtype=np.int16)
            pp[:, :16] = plot
            crop = np.ones_like(pp)
            crop[16:] = 3
            crop[0] = 0
            with rasterio.open(masks / f"{uid}.tif", "w", driver="GTiff", dtype="int16",
                               height=32, width=32, count=2,
                               transform=rasterio.transform.from_origin(300, 500, 10, 10)) as dst:
                dst.write(np.stack((pp, crop)))
            for k, bands in BANDS.items():
                folder = self.base / "images" / k.upper() / "npy" / str(uid)
                folder.mkdir(parents=True)
                for j, day in enumerate(("20191201", "20200101", "20200101", "20200102", "20200701")):
                    prefix = "S1B_IW_GRDH_1SDV_" if k == "s1" else "T44PMT_"
                    x = np.full((32, 32), 2 + j + 100 * uid, dtype=np.float32)
                    if j == 3:
                        x[:8] = 0
                    values = {b: x for b in bands}
                    if k == "s2":
                        values["B1"] = x
                    np.savez(folder / f"{prefix}{day}T000000_{j}.npz", **values)
        with self.assertRaisesRegex(FileNotFoundError, "missing masks"):
            prepare(self.base, self.out, toy=True)
        stats = prepare(self.base, self.out, toy=True, public_only=True)
        self.assertEqual(stats, inspect_cache(self.out))
        self.assertEqual(stats["source_kind"], "toy")
        self.assertEqual(stats["split_counts"], {"train": 1, "val": 1})
        self.assertEqual(stats["class_counts"], [256, 240])
        self.assertEqual(stats["s1"]["mean"], [2.5, 2.5])
        self.assertEqual(stats["s2"]["std"], [0.5] * 10)
        sample = SickleDataset(self.out, "val")[0]
        self.assertEqual(sample["dates_s2"].tolist(), [1, 32])
        self.assertTrue((sample["label"][:, 16:] == 255).all())
        self.assertTrue((sample["label"][0] == 255).all())
        self.assertTrue((sample["s1"][0] == 199).all())
        self.assertEqual(stats["quality"]["s1_duplicate_day"], 2)
        self.assertEqual(stats["quality"]["s2_zero_fraction"], 2)
        self.assertEqual(stats["quality"]["s2_outside_window"], 2)


if __name__ == "__main__":
    unittest.main()
