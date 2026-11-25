"""Scientific mechanism checks for M2 and M3; CPU by default."""
import copy
import pathlib
import sys
import unittest

import torch
from torch.nn import functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from oatf.models.fusion_segmenter import CrossModalSegmenter
from oatf.models.nextstage import build_model, visible_gap_features
from oatf.models.ct_align import AnchorCrossAttention


def configuration(gate="none", sar="independent"):
    return {"model": {
        "variant": "b2", "encoder_widths": [8, 8, 16, 16],
        "decoder_widths": [8, 8, 8, 16], "n_head": 4, "d_model": 32,
        "d_k": 2, "anchor_count": 3, "num_classes": 19,
        "frame_chunk_size": 2, "checkpoint_spatial": True,
        "temporal_dropout": 0.0, "attention_dropout": 0.0,
        "alignment_dropout": 0.0, "pixel_chunk_size": 3,
        "time_window": [0, 460], "time_bias_hidden": 4, "padding_mode": "reflect",
    }, "modules": {"gate_mode": gate, "sar_mode": sar, "gate_hidden": 8,
                    "adapter_ratio": 4, "gate_logit_bound": 2.0}}


def batch(batch_size=2):
    x = {"modality_present": torch.ones(batch_size, 3, dtype=torch.bool)}
    for i, (key, channels) in enumerate([("s2", 10), ("s1a", 3), ("s1d", 3)]):
        time = 3 + i
        x[key] = torch.randn(batch_size, time, channels, 16, 16)
        x[f"dates_{key}"] = (torch.arange(time) * (40 + i * 5) + 10)[None].repeat(batch_size, 1)
        x[f"mask_{key}"] = torch.ones(batch_size, time, dtype=torch.bool)
    return x


def refresh(x):
    x["modality_present"] = torch.stack([x[f"mask_{key}"].any(1) for key in ("s2", "s1a", "s1d")], 1)


class NextStageModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(9)

    def test_disabled_builder_is_original_model_and_state_dict(self):
        cfg = configuration()
        torch.manual_seed(5);old = CrossModalSegmenter(cfg["model"]).eval()
        torch.manual_seed(5);new = build_model(cfg).eval()
        self.assertIs(type(new), CrossModalSegmenter)
        self.assertEqual(set(old.state_dict()), set(new.state_dict()))
        x = batch()
        with torch.no_grad():
            self.assertTrue(torch.equal(old(x)["logits"], new(x)["logits"]))

    def test_zero_initialized_m2_preserves_b2_and_paired_capacity(self):
        x = batch()
        torch.manual_seed(10);base = build_model(configuration()).eval()
        variants = []
        for mode in ("features", "gap"):
            torch.manual_seed(10);model = build_model(configuration(mode)).eval()
            with torch.no_grad():
                expected = base(x)["logits"];result = model(x, return_aux=True)
            self.assertTrue(torch.equal(expected, result["logits"]))
            torch.testing.assert_close(result["aux"]["modality_weights"], torch.full((2, 3, 3), 1 / 3))
            torch.testing.assert_close(result["aux"]["attention_modality_mass"].sum(-1), torch.ones((2, 3)), rtol=1e-5, atol=1e-5)
            variants.append(model)
        self.assertEqual(sum(p.numel() for p in variants[0].parameters()), sum(p.numel() for p in variants[1].parameters()))
        self.assertEqual(set(variants[0].state_dict()), set(variants[1].state_dict()))

    def test_current_stats_use_real_days_mask_and_boundary_gaps(self):
        dates = torch.tensor([[10., 20., 80., float("nan")], [0., 0., 0., 0.]])
        valid = torch.tensor([[True, True, True, False], [False, False, False, False]])
        anchors = torch.tensor([0., 30., 100.])
        stats = visible_gap_features(dates, valid, anchors, (0, 100))
        self.assertAlmostEqual(float(stats[0, 0, 0]), math_log4_over_log129(), places=6)
        torch.testing.assert_close(stats[0, :, 1], torch.tensor([.6, .6, .6]))
        torch.testing.assert_close(stats[0, :, 2], torch.tensor([.1, .1, .2]))
        torch.testing.assert_close(stats[1], torch.tensor([[0., 1., 1., 0.]]).expand(3, -1))
        moved = dates.clone();moved[0, 2] = 50
        changed = visible_gap_features(moved, valid, anchors, (0, 100))
        self.assertFalse(torch.equal(stats[0], changed[0]))

    def test_m2_gap_changes_weights_but_feature_control_ignores_gap_statistics(self):
        cfg = configuration("gap")
        gap = build_model(cfg).eval();feature = build_model(configuration("features")).eval()
        feature.load_state_dict(gap.state_dict())
        # Make a known gate depend only on normalized max_gap. This is an
        # intervention on the mechanism, not a test mirroring production values.
        with torch.no_grad():
            for model in (gap, feature):
                model.reliability_gate[0].weight.zero_();model.reliability_gate[0].bias.zero_()
                model.reliability_gate[0].weight[0, 16 + 1] = 1
                model.reliability_gate[-1].weight.zero_();model.reliability_gate[-1].bias.zero_()
                model.reliability_gate[-1].weight[0, 0] = 1
        x = batch();changed = copy.deepcopy(x);changed["dates_s2"][:, 1] += 10
        with torch.no_grad():
            wg = gap(x, return_aux=True)["aux"]["modality_weights"]
            wg2 = gap(changed, return_aux=True)["aux"]["modality_weights"]
            wf = feature(x, return_aux=True)["aux"]["modality_weights"]
            wf2 = feature(changed, return_aux=True)["aux"]["modality_weights"]
        # Move the last S2 observation too: the boundary-inclusive maximum gap
        # must actually change, not just an irrelevant interior date.
        changed["dates_s2"][:, -1] += 150
        with torch.no_grad():wg2 = gap(changed, return_aux=True)["aux"]["modality_weights"]
        self.assertFalse(torch.equal(wg, wg2))
        self.assertTrue(torch.equal(wf, wf2))

    def test_reliability_gate_is_reached_by_segmentation_gradient(self):
        for mode in ("features", "gap"):
            model = build_model(configuration(mode)).train()
            y = model(batch())["logits"]
            F.cross_entropy(y, torch.randint(0, 19, (2, 16, 16))).backward()
            gradient = model.reliability_gate[-1].weight.grad
            self.assertIsNotNone(gradient)
            self.assertTrue(bool(torch.isfinite(gradient).all()))
            self.assertGreater(float(gradient.abs().sum()), 0)

    def test_shared_encoder_is_single_registered_parameter_set_and_roundtrips(self):
        model = build_model(configuration(sar="shared"))
        self.assertIs(model.encoder_for("s1a"), model.encoder_for("s1d"))
        self.assertFalse(any(k.startswith("encoders.s1d.") for k in model.state_dict()))
        parameters = list(model.parameters())
        self.assertEqual(len(parameters), len({id(p) for p in parameters}))
        restored = build_model(configuration(sar="shared"));restored.load_state_dict(model.state_dict(), strict=True)
        self.assertIs(restored.encoder_for("s1a"), restored.encoder_for("s1d"))
        self.assertLess(sum(p.numel() for p in model.parameters()), sum(p.numel() for p in build_model(configuration()).parameters()))

    def test_orbit_initialization_agrees_with_shared_and_adapters_are_distinct(self):
        torch.manual_seed(2);plain = build_model(configuration(sar="shared")).eval()
        torch.manual_seed(2);orbit = build_model(configuration(sar="orbit")).eval()
        self.assertIs(orbit.encoder_for("s1a"), orbit.encoder_for("s1d"))
        self.assertIsNot(orbit.orbit_adapters["s1a"], orbit.orbit_adapters["s1d"])
        x = batch()
        with torch.no_grad():
            expected = plain(x)["logits"];result = orbit(x, return_aux=True)
        self.assertTrue(torch.equal(expected, result["logits"]))
        torch.testing.assert_close(result["aux"]["orbit_weights"], torch.full((2, 2), .5))
        orbit.train();F.cross_entropy(orbit(x)["logits"], torch.randint(0, 19, (2, 16, 16))).backward()
        for adapter in orbit.orbit_adapters.values():
            self.assertIsNotNone(adapter.layers[-1].weight.grad)
            self.assertGreater(float(adapter.layers[-1].weight.grad.abs().sum()), 0)
        self.assertGreater(float(orbit.encoders["s1a"].in_conv[0].weight.grad.abs().sum()), 0)

    def test_missing_modalities_and_all_missing_are_finite_and_weight_zero(self):
        for gate, sar in [("gap", "independent"), ("none", "orbit"), ("gap", "orbit")]:
            model = build_model(configuration(gate, sar)).train()
            for missing in [("s2",), ("s1a",), ("s1a", "s1d"), ("s2", "s1a", "s1d")]:
                with self.subTest(gate=gate, sar=sar, missing=missing):
                    x = batch()
                    for key in missing:
                        x[f"mask_{key}"][:] = False;x[key][:] = float("nan");x[f"dates_{key}"] = x[f"dates_{key}"].float();x[f"dates_{key}"][:] = float("nan")
                    refresh(x);result = model(x, return_aux=True)
                    self.assertTrue(bool(torch.isfinite(result["logits"]).all()))
                    for key in missing:self.assertEqual(float(result["aux"]["modality_weights"][:, :, ("s2", "s1a", "s1d").index(key)].abs().sum()), 0)
                    F.cross_entropy(result["logits"], torch.randint(0, 19, (2, 16, 16))).backward()
                    self.assertTrue(all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None))
                    model.zero_grad(set_to_none=True)

    def test_padding_and_untrusted_oracle_metadata_cannot_change_output(self):
        model = build_model(configuration("gap", "orbit")).eval();x = batch()
        for key in ("s2", "s1a", "s1d"):x[f"mask_{key}"][:, -1] = False
        refresh(x);mutated = copy.deepcopy(x)
        for key in ("s2", "s1a", "s1d"):
            mutated[key][~x[f"mask_{key}"]] = float("nan")
            mutated[f"dates_{key}"] = mutated[f"dates_{key}"].float();mutated[f"dates_{key}"][~x[f"mask_{key}"]] = float("nan")
        mutated["observation_stats"] = {"deleted_dates": "must not be used"}
        mutated["teacher_batch"] = {"label": torch.randint(0, 19, (2, 16, 16))}
        with torch.no_grad():self.assertTrue(torch.equal(model(x)["logits"], model(mutated)["logits"]))

    def test_bad_date_order_and_unknown_module_configuration_rejected(self):
        model = build_model(configuration("gap"));x = batch();x["dates_s2"][:, [0, 1]] = x["dates_s2"][:, [1, 0]]
        with self.assertRaisesRegex(ValueError, "nondecreasing"):model(x)
        cfg = configuration();cfg["modules"]["misspelled_mode"] = True
        with self.assertRaises(ValueError):build_model(cfg)

    def test_attention_bias_has_validated_shape_and_changes_weights(self):
        core = AnchorCrossAttention(8, n_head=2, n_anchors=2, pixel_chunk_size=2).eval()
        f = {k: torch.zeros(1, 1, 8, 1, 1) for k in ("s2", "s1a", "s1d")}
        d = {k: torch.tensor([[10]]) for k in f};m = {k: torch.ones(1, 1, dtype=torch.bool) for k in f}
        with torch.no_grad():
            a = core(f, d, m)["attention"]
            b = core(f, d, m, additive_bias=torch.tensor([[[3., 0., 0.], [3., 0., 0.]]]))["attention"]
        self.assertTrue(bool((b[:, :, :, 0] > a[:, :, :, 0]).all()))
        with self.assertRaisesRegex(ValueError, "additive_bias"):core(f, d, m, additive_bias=torch.zeros(1, 3, 3))


def math_log4_over_log129():
    import math
    return math.log(4) / math.log(129)


if __name__ == "__main__":
    unittest.main()
