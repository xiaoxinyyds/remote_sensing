"""CPU-only scientific invariants for paired anchor attention B2 and M1."""

from __future__ import annotations

import copy
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oatf.models.ct_align import AnchorCrossAttention, CTAlign, NaiveCrossAttention


class AnchorAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.device = torch.device(os.environ.get("OATF_TEST_DEVICE", "cpu"))

    def setUp(self):
        torch.manual_seed(19)
        self.features, self.dates, self.masks = {}, {}, {}
        for key, count in (("s2", 3), ("s1a", 4), ("s1d", 2)):
            self.features[key] = torch.randn(2, count, 8, 2, 3, device=self.device, requires_grad=True)
            self.dates[key] = torch.arange(count, device=self.device).repeat(2, 1).long() * 9
            self.masks[key] = torch.ones(2, count, dtype=torch.bool, device=self.device)
            self.masks[key][0, -1] = False

    def model(self, **kwargs):
        return AnchorCrossAttention(8, n_head=2, n_anchors=3, window=(0.0, 90.0),
                                    pixel_chunk_size=4, **kwargs).to(self.device)

    def test_shapes_masks_and_attention_normalization(self):
        model = self.model().eval()
        result = model(self.features, self.dates, self.masks)
        self.assertEqual(result["aligned"].shape, (2, 3, 8, 2, 3))
        self.assertEqual(result["attention"].shape, (2, 2, 3, 9, 2, 3))
        self.assertEqual(result["modality_slices"], {"s2": (0, 3), "s1a": (3, 7), "s1d": (7, 9)})
        self.assertEqual(result["anchor_dates"].tolist(), [15.0, 45.0, 75.0])
        valid = torch.cat([self.masks[key] for key in ("s2", "s1a", "s1d")], dim=1)
        self.assertTrue(torch.equal(result["key_mask"], valid))
        excluded = ~valid[None, :, None, :, None, None].expand_as(result["attention"])
        self.assertTrue(bool((result["attention"][excluded] == 0).all()))
        torch.testing.assert_close(result["attention"].sum(dim=3), torch.ones(2, 2, 3, 2, 3, device=self.device))

    def test_real_day_zero_and_zero_features_are_valid(self):
        for key in self.features:
            self.features[key] = torch.zeros_like(self.features[key])
            self.dates[key].zero_()
        result = self.model()(self.features, self.dates, self.masks)
        self.assertTrue(bool(result["has_observations"].all()))
        self.assertTrue(bool((result["attention"][:, :, :, 0] > 0).all()))

    def test_padding_nan_and_huge_values_cannot_change_real_output(self):
        model = self.model(relative_time_bias=True).eval()
        before = model(self.features, self.dates, self.masks)
        features, dates, masks = {}, {}, {}
        for key in self.features:
            b, _, c, h, w = self.features[key].shape
            changed = self.features[key].detach().clone()
            changed[~self.masks[key]] = float("nan")
            features[key] = torch.cat([changed, torch.full((b, 2, c, h, w), float("nan"), device=self.device)], dim=1)
            day = self.dates[key].float()
            day[~self.masks[key]] = float("nan")
            dates[key] = torch.cat([day, torch.full((b, 2), float("inf"), device=self.device)], dim=1)
            masks[key] = torch.cat([self.masks[key], torch.zeros(b, 2, dtype=torch.bool, device=self.device)], dim=1)
        after = model(features, dates, masks)
        torch.testing.assert_close(before["aligned"], after["aligned"], rtol=1e-6, atol=1e-6)
        self.assertTrue(bool(torch.isfinite(after["key_dates"]).all()))
        self.assertTrue(bool(torch.isfinite(after["attention"]).all()))

    def test_joint_date_frame_permutation_is_invariant(self):
        model = self.model(relative_time_bias=True).eval()
        with torch.no_grad():
            model.time_bias_mlp[-1].weight.normal_(0, 0.2)
        baseline = model(self.features, self.dates, self.masks)
        features, dates, masks = {}, {}, {}
        for key, feature in self.features.items():
            order = torch.randperm(feature.shape[1], device=self.device)
            features[key] = feature[:, order]
            dates[key] = self.dates[key][:, order]
            masks[key] = self.masks[key][:, order]
        changed = model(features, dates, masks)
        torch.testing.assert_close(baseline["aligned"], changed["aligned"], rtol=1e-6, atol=1e-6)

    def test_all_missing_rows_use_token_with_zero_attention_and_finite_gradient(self):
        model = self.model(relative_time_bias=True)
        for key in self.features:
            self.masks[key][0].zero_()
        result = model(self.features, self.dates, self.masks)
        self.assertEqual(result["has_observations"].tolist(), [False, True])
        self.assertTrue(bool((result["attention"][:, 0] == 0).all()))
        expected = model.missing_token[0, 0, :, None, None].expand(8, 2, 3)
        torch.testing.assert_close(result["aligned"][0, 0], expected)
        result["aligned"].square().sum().backward()
        self.assertTrue(bool(torch.isfinite(model.missing_token.grad).all()))
        self.assertGreater(float(model.missing_token.grad.abs().sum()), 0)
        for key in self.features:
            self.assertTrue(bool(torch.isfinite(self.features[key].grad).all()))
            self.assertTrue(bool((self.features[key].grad[0] == 0).all()))

    def test_zero_time_for_one_or_all_modalities(self):
        model = self.model()
        for keys in (("s2",), ("s2", "s1a", "s1d")):
            features = dict(self.features)
            dates = dict(self.dates)
            masks = dict(self.masks)
            for key in keys:
                features[key] = features[key][:, :0]
                dates[key] = dates[key][:, :0]
                masks[key] = masks[key][:, :0]
            result = model(features, dates, masks)
            self.assertTrue(bool(torch.isfinite(result["aligned"]).all()))
            if len(keys) == 3:
                self.assertEqual(result["attention"].shape, (2, 2, 3, 0, 2, 3))
                self.assertFalse(bool(result["has_observations"].any()))

    def test_paired_b2_m1_share_initial_output_and_state_dict(self):
        b2 = NaiveCrossAttention(8, n_head=2, n_anchors=3, window=(0.0, 90.0), pixel_chunk_size=4).to(self.device).eval()
        m1 = CTAlign(8, n_head=2, n_anchors=3, window=(0.0, 90.0), pixel_chunk_size=4).to(self.device).eval()
        m1.load_state_dict(b2.state_dict(), strict=True)
        before = b2(self.features, self.dates, self.masks)
        after = m1(self.features, self.dates, self.masks)
        torch.testing.assert_close(before["aligned"], after["aligned"], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(before["attention"], after["attention"], rtol=1e-6, atol=1e-6)
        self.assertTrue(all(not p.requires_grad for p in b2.time_bias_mlp.parameters()))
        with mock.patch.object(b2.time_bias_mlp, "forward", side_effect=RuntimeError("B2 must not call time bias")):
            b2(self.features, self.dates, self.masks)

    def test_nonzero_relative_bias_changes_attention_and_receives_gradient(self):
        model = self.model(relative_time_bias=True)
        zero = model(self.features, self.dates, self.masks)["attention"].detach()
        with torch.no_grad():
            model.time_bias_mlp[-1].weight.normal_(0, 0.3)
        result = model(self.features, self.dates, self.masks)
        self.assertGreater(float((result["attention"] - zero).abs().max().detach()), 1e-6)
        result["aligned"].square().sum().backward()
        self.assertGreater(float(model.time_bias_mlp[-1].weight.grad.abs().sum()), 0)
        for key, feature in self.features.items():
            self.assertGreater(float(feature.grad[self.masks[key]].abs().sum()), 0)
            self.assertTrue(bool((feature.grad[~self.masks[key]] == 0).all()))

    def test_pixel_chunking_preserves_all_context_output_and_gradient(self):
        small = self.model(relative_time_bias=True).eval()
        full = copy.deepcopy(small)
        full.pixel_chunk_size = None
        first = small(self.features, self.dates, self.masks)
        first["aligned"].square().sum().backward()
        gradients = {key: feature.grad.clone() for key, feature in self.features.items()}
        for feature in self.features.values():
            feature.grad = None
        second = full(self.features, self.dates, self.masks)
        second["aligned"].square().sum().backward()
        torch.testing.assert_close(first["aligned"], second["aligned"], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(first["attention"], second["attention"], rtol=1e-5, atol=1e-6)
        for key, feature in self.features.items():
            torch.testing.assert_close(gradients[key], feature.grad, rtol=1e-5, atol=1e-6)

    def test_attention_can_be_omitted_without_changing_aligned(self):
        model = self.model().eval()
        full = model(self.features, self.dates, self.masks)
        compact = model(self.features, self.dates, self.masks, return_attention=False)
        self.assertIsNone(compact["attention"])
        torch.testing.assert_close(full["aligned"], compact["aligned"], rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
