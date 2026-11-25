"""Controlled examples for calendar-time missingness and fair model comparisons."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import numpy as np
import torch

from oatf.data.collate import pastis_collate
from oatf.data.missing_dataset import MissingDataset
from oatf.data.missing_schedule import (
    MissingConfig, MissingScenario, block_keep_indices, generate_plan,
    observed_statistics,
)
from oatf.protocol import canonical_sha256
from test_data_contract import TinyPastis


class CalendarMissingnessTests(unittest.TestCase):
    def plan(self, scenario, *, seed=1, epoch=None, patch_id=10000, dates=None):
        return generate_plan(
            dates or {"S2": list(range(0, 100, 7)), "S1A": [0, 6, 12, 99], "S1D": [1, 7, 98]},
            patch_id=patch_id, experiment_fold=1, scenario=scenario, seed=seed,
            window=(0, 100), anchors=(0, 30, 60, 99), epoch=epoch,
        )

    def test_calendar_interval_is_half_open_and_actual_gap_can_exceed_window(self):
        dates = [0, 7, 18, 35, 60]
        indices = block_keep_indices(dates, 10, 40)
        self.assertEqual(list(indices), [0, 1, 4])
        retained = [dates[i] for i in indices]
        stats = observed_statistics(retained, window=(0, 61), anchors=(30,))
        self.assertEqual(stats["max_internal_gap_days"], 53)
        self.assertEqual(stats["nearest_anchor_days"], [23])
        # All observations on the starting day are removed; end is retained.
        self.assertEqual(list(block_keep_indices([9, 10, 10, 39, 40], 10, 40)), [0, 4])

    def test_plan_is_independent_of_call_order_and_does_not_change_global_rng(self):
        scenario = MissingScenario("random_keep_50", "random_drop", keep_fraction=0.5)
        random.seed(123)
        np.random.seed(456)
        py_state, np_state = random.getstate(), np.random.get_state()
        first = self.plan(scenario)
        self.plan(scenario, patch_id=40562, epoch=3)
        again = self.plan(scenario)
        self.assertEqual(first, again)
        self.assertEqual(random.getstate(), py_state)
        after = np.random.get_state()
        self.assertEqual(np_state[0], after[0])
        np.testing.assert_array_equal(np_state[1], after[1])
        self.assertEqual(np_state[2:], after[2:])

    def test_random_retention_uses_explicit_count_and_preserves_sar(self):
        dates = {"S2": list(range(7)), "S1A": [0, 3, 6], "S1D": [1, 4]}
        for fraction in (0.75, 0.5, 0.25):
            with self.subTest(fraction=fraction):
                scenario = MissingScenario(f"random_keep_{int(fraction * 100)}", "random_drop", keep_fraction=fraction)
                plan = self.plan(scenario, dates=dates)
                self.assertEqual(len(plan["keep_indices"]["S2"]), math.ceil(7 * fraction))
                self.assertEqual(plan["keep_indices"]["S2"], sorted(set(plan["keep_indices"]["S2"])))
                self.assertEqual(plan["keep_indices"]["S1A"], [0, 1, 2])
                self.assertEqual(plan["keep_indices"]["S1D"], [0, 1])

    def test_generated_block_removes_exactly_dates_in_recorded_interval(self):
        scenario = MissingScenario("block_drop_30d", "block_drop", block_days=30)
        dates = {"S2": [0, 9, 10, 10, 29, 39, 40, 80, 99], "S1A": [0], "S1D": [99]}
        plan = self.plan(scenario, dates=dates)
        start, end = plan["block_window"]
        self.assertEqual(end - start, 30)
        expected = [i for i, d in enumerate(dates["S2"]) if not start <= d < end]
        self.assertEqual(plan["keep_indices"]["S2"], expected)
        audit = plan["audit"]["S2"]
        self.assertEqual(audit["deleted_count"], len(dates["S2"]) - len(expected))
        self.assertAlmostEqual(audit["deleted_fraction"], audit["deleted_count"] / len(dates["S2"]))

    def test_empty_calendar_window_is_recorded_without_forcing_an_observation_drop(self):
        scenario = MissingScenario("block_drop_15d", "block_drop", block_days=15)
        # This sparse sample has only one date; many valid windows contain no date.
        dates = {"S2": [0], "S1A": [0], "S1D": [0]}
        plans = [self.plan(scenario, dates=dates, seed=s) for s in range(20)]
        no_effect = [p for p in plans if p["audit"]["S2"]["deleted_count"] == 0]
        self.assertTrue(no_effect, "A zero-effect window must remain possible; do not resample until dropping")
        for plan in no_effect:
            self.assertEqual(plan["keep_indices"]["S2"], [0])
            self.assertTrue(plan["audit"]["S2"]["zero_effect"])

    def test_matched_random_controls_for_the_number_of_remaining_observations(self):
        for days in (30, 45):
            for epoch in (None, 0, 7):
                with self.subTest(days=days, epoch=epoch):
                    block = self.plan(MissingScenario(f"block_drop_{days}d", "block_drop", block_days=days), epoch=epoch)
                    matched = self.plan(MissingScenario(f"random_matched_{days}d", "random_matched", block_days=days), epoch=epoch)
                    self.assertEqual(len(block["keep_indices"]["S2"]), len(matched["keep_indices"]["S2"]))
                    self.assertEqual(matched["keep_indices"]["S2"], sorted(set(matched["keep_indices"]["S2"])))

    def test_whole_modality_missingness_has_unambiguous_empty_indices(self):
        normal = self.plan(MissingScenario("none", "none"))
        optical = self.plan(MissingScenario("optical_missing", "optical_missing"))
        sar = self.plan(MissingScenario("sar_missing", "sar_missing"))
        self.assertEqual(optical["keep_indices"]["S2"], [])
        self.assertEqual(optical["keep_indices"]["S1A"], normal["keep_indices"]["S1A"])
        self.assertEqual(sar["keep_indices"]["S1A"], [])
        self.assertEqual(sar["keep_indices"]["S1D"], [])
        self.assertEqual(sar["keep_indices"]["S2"], normal["keep_indices"]["S2"])

    def test_no_observations_produces_finite_visible_only_statistics(self):
        stats = observed_statistics([], window=(0, 100), anchors=(0, 50, 99))
        self.assertEqual(stats["count"], 0)
        self.assertFalse(stats["modality_present"])
        self.assertEqual(stats["density_per_30_days"], 0)
        self.assertEqual(stats["max_gap_days"], 100)
        self.assertEqual(stats["nearest_anchor_days"], [100, 100, 100])
        forbidden = ("original_count", "deleted_count", "source_dates", "deleted_fraction", "keep_indices")
        for key in forbidden:
            self.assertNotIn(key, stats)

    def test_invalid_dates_and_identity_inputs_fail_instead_of_rounding(self):
        scenario = MissingScenario("none", "none")
        for bad_seed in (True, 1.5, -1):
            with self.subTest(seed=bad_seed), self.assertRaises((ValueError, TypeError)):
                self.plan(scenario, seed=bad_seed)
        for bad_dates in ([0, 1.5], [0, True], [4, 2], [-1], [100]):
            with self.subTest(dates=bad_dates), self.assertRaises((ValueError, TypeError)):
                self.plan(scenario, dates={"S2": bad_dates, "S1A": [0], "S1D": [0]})


class MissingDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="oatf_missing_test_")
        self.data = TinyPastis(Path(self.directory.name))
        config = json.loads((PROJECT / "configs" / "missing_v1.json").read_text(encoding="utf-8"))
        config["base_protocol_fingerprint"] = self.data.protocol.fingerprint
        self.config = MissingConfig(config)

    def tearDown(self):
        self.directory.cleanup()

    def wrapper(self, scenario, *, split="train", manifest_path=None, seed=None):
        base = self.data.dataset(split, normalize=False)
        return MissingDataset(base, config=self.config, scenario=scenario, manifest_path=manifest_path, seed=seed)

    def manifest(self, split="val", scenario="random_keep_50", seed=None):
        base = self.data.dataset(split, normalize=False)
        seed = self.config.seed if seed is None else seed
        descriptor = self.config.scenarios[scenario]
        plans = {
            str(r.patch_id): generate_plan(r.dates, patch_id=r.patch_id, experiment_fold=1,
                                          scenario=descriptor, seed=seed, window=self.config.window,
                                          anchors=self.config.anchors, epoch=None)
            for r in base.records
        }
        ids = list(base.patch_ids)
        document = {"schema_version": 1, "generator_version": "oatf_missing_v1", "experiment_fold": 1,
                    "split": split, "scenario": descriptor.as_dict(), "seed": seed,
                    "protocol_fingerprint": self.data.protocol.fingerprint,
                    "missing_config_fingerprint": self.config.fingerprint,
                    "metadata_sha256": self.data.protocol.metadata_sha256,
                    "patch_ids": ids, "patch_ids_sha256": canonical_sha256(ids), "plans": plans}
        return self.write_manifest(document)

    def write_manifest(self, document):
        document = copy.deepcopy(document)
        document.pop("manifest_fingerprint", None)
        document["manifest_fingerprint"] = canonical_sha256(document)
        path = self.data.root / "manifest.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def test_selected_frame_dates_and_pixels_remain_paired_without_mutating_source(self):
        dataset = self.wrapper("random_keep_50")
        original = dataset.base_dataset[0]
        before = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in original.items()}
        plan = dataset.get_plan(0)
        sample = dataset[0]
        kept = plan["keep_indices"]["S2"]
        self.assertTrue(torch.equal(sample["s2"], before["s2"][kept]))
        self.assertTrue(torch.equal(sample["dates_s2"], before["dates_s2"][kept]))
        self.assertTrue(torch.equal(sample["label"], before["label"]))
        self.assertTrue(torch.equal(sample["s1a"], before["s1a"]))
        self.assertTrue(torch.equal(dataset.base_dataset[0]["s2"], before["s2"]))
        self.assertEqual(sample["observation_stats"]["s2"]["count"], len(kept))
        for key in ("source_dates", "keep_indices", "original_count", "deleted_count", "audit"):
            self.assertNotIn(key, sample)
            self.assertNotIn(key, sample["observation_stats"]["s2"])

    def test_missing_optical_or_sar_batches_have_zero_real_lengths_and_masked_placeholders(self):
        for scenario, absent_keys in (("optical_missing", ("s2",)), ("sar_missing", ("s1a", "s1d"))):
            with self.subTest(scenario=scenario):
                dataset = self.wrapper(scenario)
                batch = pastis_collate([dataset[0], dataset[1]])
                for key in absent_keys:
                    self.assertEqual(batch[key].shape[1], 1)
                    self.assertEqual(batch[f"lengths_{key}"].tolist(), [0, 0])
                    self.assertFalse(bool(batch[f"mask_{key}"].any()))
                    self.assertTrue(bool(batch[f"key_padding_mask_{key}"].all()))
                    self.assertTrue(bool(torch.isfinite(batch[key]).all()))
                    self.assertTrue(bool((batch[key] == 0).all()))
                expected = [False, True, True] if scenario == "optical_missing" else [True, False, False]
                self.assertEqual(batch["modality_present"].tolist(), [expected, expected])

    def test_mixed_present_and_missing_rows_keep_per_sample_presence(self):
        missing, available = self.wrapper("optical_missing"), self.wrapper("none")
        batch = pastis_collate([missing[0], available[1]])
        self.assertEqual(batch["lengths_s2"].tolist(), [0, 4])
        self.assertFalse(bool(batch["mask_s2"][0].any()))
        self.assertTrue(bool(batch["mask_s2"][1].all()))
        self.assertEqual(batch["modality_present"][:, 0].tolist(), [False, True])

    def test_epoch_plans_are_reproducible_and_independent_of_read_order(self):
        dataset = self.wrapper("random_keep_50")
        dataset.set_epoch(0)
        epoch_zero = dataset.get_plan(0)
        dataset.get_plan(1)
        self.assertEqual(dataset.get_plan(0), epoch_zero)
        choices = set()
        for epoch in range(20):
            dataset.set_epoch(epoch)
            choices.add(tuple(dataset.get_plan(0)["keep_indices"]["S2"]))
        self.assertGreater(len(choices), 1)
        dataset.set_epoch(0)
        self.assertEqual(dataset.get_plan(0), epoch_zero)

    def test_validation_and_test_require_a_frozen_manifest(self):
        for split in ("val", "test"):
            with self.subTest(split=split), self.assertRaises(ValueError):
                self.wrapper("random_keep_50", split=split)
        path = self.manifest()
        dataset = self.wrapper("random_keep_50", split="val", manifest_path=path)
        self.assertEqual(dataset.get_plan(0), dataset.get_plan(0))
        with self.assertRaises(ValueError):
            dataset.set_epoch(1)
        with self.assertRaises(ValueError):
            self.wrapper("random_keep_50", split="train", manifest_path=path)

    def test_manifest_identity_and_plan_tampering_are_rejected_even_with_a_new_checksum(self):
        path = self.manifest()
        pristine = json.loads(path.read_text(encoding="utf-8"))
        mutations = []
        for key, value in (("metadata_sha256", "0" * 64), ("experiment_fold", 2), ("seed", self.config.seed + 1)):
            bad = copy.deepcopy(pristine)
            bad[key] = value
            mutations.append(bad)
        bad = copy.deepcopy(pristine)
        first = str(bad["patch_ids"][0])
        bad["plans"][first]["keep_indices"]["S2"] = []
        mutations.append(bad)
        for bad in mutations:
            with self.subTest(changes=[k for k in pristine if pristine[k] != bad[k]]):
                path = self.write_manifest(bad)
                with self.assertRaises(ValueError):
                    self.wrapper("random_keep_50", split="val", manifest_path=path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
