"""CPU-first integration checks; root may opt into CUDA with OATF_TEST_DEVICE."""

from __future__ import annotations

import copy
import os
from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from oatf.models import CrossModalSegmenter, chain_frame_attention, pool_valid_frames


DEVICE = torch.device(os.environ.get("OATF_TEST_DEVICE", "cpu"))


def configuration(variant="b2", **overrides):
    config = {
        "variant": variant, "encoder_widths": [16, 16, 32, 32],
        "decoder_widths": [16, 16, 16, 32], "n_head": 4, "d_model": 64,
        "d_k": 4, "anchor_count": 12, "num_classes": 19,
        "frame_chunk_size": 3, "checkpoint_spatial": True,
        "temporal_dropout": 0.0, "attention_dropout": 0.0,
        "alignment_dropout": 0.0, "pixel_chunk_size": 3,
        "time_window": [0.0, 460.0], "time_bias_hidden": 16,
        "padding_mode": "reflect",
    }
    config.update(overrides)
    return config


def example_batch(batch=2, height=16, width=16):
    result = {}
    for index, (key, channels) in enumerate((("s2", 10), ("s1a", 3), ("s1d", 3))):
        time = 3 + index
        result[key] = torch.randn(batch, time, channels, height, width, device=DEVICE)
        result[f"dates_{key}"] = (torch.arange(time, device=DEVICE) * (7 + index) + 10 + index)[None].repeat(batch, 1)
        result[f"mask_{key}"] = torch.ones(batch, time, dtype=torch.bool, device=DEVICE)
    result["modality_present"] = torch.ones(batch, 3, dtype=torch.bool, device=DEVICE)
    return result


def refresh_present(batch):
    batch["modality_present"] = torch.stack([batch[f"mask_{key}"].any(1) for key in ("s2", "s1a", "s1d")], 1)


class FusionSegmenterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if DEVICE.type == "cuda" and not torch.cuda.is_available():
            raise unittest.SkipTest("OATF_TEST_DEVICE requested CUDA but CUDA is unavailable")
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(17)

    def test_logits_and_aux_keep_original_temporal_axes(self):
        model = CrossModalSegmenter(configuration()).to(DEVICE).eval()
        batch = example_batch()
        with torch.no_grad():
            result = model(batch, return_aux=True)
        self.assertEqual(tuple(result["logits"].shape), (2, 19, 16, 16))
        self.assertTrue(bool(torch.isfinite(result["logits"]).all()))
        aux = result["aux"]
        self.assertEqual(tuple(aux["anchor_features"].shape), (2, 12, 32, 2, 2))
        self.assertEqual(tuple(aux["anchor_attention"].shape), (4, 2, 12, 12, 2, 2))
        self.assertEqual(tuple(aux["frame_attention"].shape), (4, 2, 12, 2, 2))
        self.assertEqual(aux["modality_slices"], {"s2": (0, 3), "s1a": (3, 7), "s1d": (7, 12)})
        torch.testing.assert_close(aux["frame_attention"].sum(2), torch.ones((4, 2, 2, 2), device=DEVICE), atol=2e-5, rtol=2e-5)

    def test_three_independent_encoders_receive_finite_gradients(self):
        model = CrossModalSegmenter(configuration("m1")).to(DEVICE).train()
        batch = example_batch()
        target = torch.randint(0, 19, (2, 16, 16), device=DEVICE)
        F.cross_entropy(model(batch)["logits"], target).backward()
        weights = []
        for encoder in model.encoders.values():
            parameter = encoder.in_conv[0].weight
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
            self.assertGreater(float(parameter.grad.abs().sum()), 0.0)
            weights.append(parameter)
        self.assertEqual(len({id(parameter) for parameter in weights}), 3)
        self.assertIsNotNone(model.alignment.time_bias_mlp[-1].weight.grad)
        self.assertTrue(bool(torch.isfinite(model.alignment.time_bias_mlp[-1].weight.grad).all()))

    def test_all_missing_rows_use_core_token_and_zero_frame_attention(self):
        model = CrossModalSegmenter(configuration("m1")).to(DEVICE).eval()
        batch = example_batch()
        for key in ("s2", "s1a", "s1d"):
            batch[f"mask_{key}"][:] = False
            batch[key][:] = float("nan")
        refresh_present(batch)
        result = model(batch, return_aux=True)
        self.assertTrue(bool(torch.isfinite(result["logits"]).all()))
        self.assertFalse(bool(result["aux"]["has_observations"].any()))
        self.assertEqual(float(result["aux"]["frame_attention"].abs().sum()), 0.0)
        result["logits"].square().mean().backward()
        token_grad = model.alignment.missing_token.grad
        self.assertIsNotNone(token_grad)
        self.assertTrue(bool(torch.isfinite(token_grad).all()))
        self.assertGreater(float(token_grad.abs().sum()), 0.0)

    def test_mixed_absence_and_nan_padding_do_not_change_predictions(self):
        model = CrossModalSegmenter(configuration()).to(DEVICE).eval()
        batch = example_batch(batch=3)
        for key in ("s2", "s1a", "s1d"):
            batch[f"mask_{key}"][0] = False
            batch[f"mask_{key}"][1, -1] = False
        batch["mask_s1a"][:] = False  # Entire ascending branch absent.
        refresh_present(batch)
        mutated = copy.deepcopy(batch)
        for key in ("s2", "s1a", "s1d"):
            mutated[key][~batch[f"mask_{key}"]] = float("nan")
            mutated[f"dates_{key}"] = batch[f"dates_{key}"].float()
            mutated[f"dates_{key}"][~batch[f"mask_{key}"]] = float("nan")
        with torch.no_grad():
            expected = model(batch)["logits"]
            actual = model(mutated)["logits"]
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    def test_paired_b2_m1_initialization_and_disabled_bias_agree(self):
        b2 = CrossModalSegmenter(configuration("b2")).to(DEVICE).eval()
        m1 = CrossModalSegmenter(configuration("m1")).to(DEVICE).eval()
        m1.load_state_dict(b2.state_dict(), strict=True)
        batch = example_batch()
        with torch.no_grad():
            expected = b2(batch)["logits"]
            zero_bias = m1(batch)["logits"]
            torch.testing.assert_close(zero_bias, expected, atol=2e-5, rtol=2e-5)
            m1.alignment.time_bias_mlp[-1].weight.normal_()
            m1.alignment.relative_time_bias = False
            disabled = m1(batch)["logits"]
        torch.testing.assert_close(disabled, expected, atol=2e-5, rtol=2e-5)
        self.assertTrue(all(not p.requires_grad for p in b2.alignment.time_bias_mlp.parameters()))
        self.assertTrue(all(p.requires_grad for p in m1.alignment.time_bias_mlp.parameters()))

    def test_different_valid_spatial_sizes_share_one_decoder(self):
        model = CrossModalSegmenter(configuration()).to(DEVICE).eval()
        with torch.no_grad():
            for height, width in ((16, 24), (32, 16), (32, 32)):
                output = model(example_batch(batch=1, height=height, width=width))["logits"]
                self.assertEqual(tuple(output.shape), (1, 19, height, width))
                self.assertTrue(bool(torch.isfinite(output).all()))

    def test_autocast_observed_absent_branch_and_all_absent_have_finite_backward(self):
        # CPU BF16 is useful coverage but does not reproduce every CUDA
        # autocast policy. Root also runs this exact test on CUDA FP16.
        dtype = torch.float16 if DEVICE.type == "cuda" else torch.bfloat16
        for scenario in ("observed", "s1a_absent", "all_absent"):
            with self.subTest(scenario=scenario):
                model = CrossModalSegmenter(configuration("m1")).to(DEVICE).train()
                batch = example_batch()
                if scenario == "s1a_absent":
                    batch["mask_s1a"][:] = False
                elif scenario == "all_absent":
                    for key in ("s2", "s1a", "s1d"):
                        batch[f"mask_{key}"][:] = False
                refresh_present(batch)
                optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
                scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda", init_scale=128.0)
                target = torch.randint(0, 19, (2, 16, 16), device=DEVICE)
                with torch.autocast(device_type=DEVICE.type, dtype=dtype):
                    result = model(batch, return_aux=True)
                    loss = F.cross_entropy(result["logits"], target)
                self.assertTrue(bool(torch.isfinite(result["logits"]).all()))
                self.assertTrue(bool(torch.isfinite(loss)))
                for name in ("anchor_attention", "temporal_attention", "frame_attention"):
                    self.assertEqual(result["aux"][name].dtype, torch.float32)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
                self.assertTrue(gradients)
                self.assertTrue(all(bool(torch.isfinite(gradient).all()) for gradient in gradients))
                if scenario == "all_absent":
                    self.assertIsNotNone(model.alignment.missing_token.grad)
                scaler.step(optimizer)
                scaler.update()

    def test_invalid_config_and_present_mask_mismatch_are_rejected(self):
        for change in ({"n_head": 3}, {"variant": "full"}, {"num_classes": 20},
                       {"time_window": [460.0, 0.0]}, {"frame_chunk_size": 0}, {"align_dropout": 0.0}):
            with self.assertRaises(ValueError):
                CrossModalSegmenter(configuration(**change))
        model = CrossModalSegmenter(configuration()).to(DEVICE).eval()
        batch = example_batch()
        batch["modality_present"][0, 1] = False
        with self.assertRaisesRegex(ValueError, "modality_present"):
            model(batch)
        with self.assertRaisesRegex(ValueError, "divisible"):
            model(example_batch(height=17))

    def test_chain_attention_matches_direct_two_stage_grouped_pooling(self):
        batch, heads, anchors, time, channels, height, width = 2, 2, 3, 5, 8, 2, 3
        scores = torch.randn(heads, batch, anchors, time, height, width, device=DEVICE, dtype=torch.float64)
        valid = torch.tensor([[1, 0, 1, 1, 0], [0, 1, 1, 0, 1]], dtype=torch.bool, device=DEVICE)
        a = scores.masked_fill(~valid[None, :, None, :, None, None], float("-inf")).softmax(3)
        g = torch.randn(heads, batch, anchors, height, width, device=DEVICE, dtype=torch.float64).softmax(2)
        original = torch.randn(batch, time, channels, height, width, device=DEVICE, dtype=torch.float64, requires_grad=True)
        grouped = original.reshape(batch, time, heads, channels // heads, height, width)
        after_a = torch.einsum("nbktyx,btndyx->bnkdyx", a, grouped)
        direct = torch.einsum("nbkyx,bnkdyx->bndyx", g, after_a).reshape(batch, channels, height, width)
        w = chain_frame_attention(a, g)
        indices = valid.reshape(-1).nonzero(as_tuple=False).flatten()
        frames = original.reshape(batch * time, channels, height, width).index_select(0, indices)
        pooled = pool_valid_frames(frames, w, indices, batch=batch, time=time, chunk_size=2)
        torch.testing.assert_close(pooled, direct, atol=1e-10, rtol=1e-10)
        pooled.sum().backward()
        self.assertEqual(float(original.grad[~valid].abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
