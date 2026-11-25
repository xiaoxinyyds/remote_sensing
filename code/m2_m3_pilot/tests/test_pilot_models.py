"""CPU checks for restricted inputs and separately controlled pilot modules."""
import copy
import itertools
import pathlib
import sys
import unittest

import torch
from torch.nn import functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from oatf.models.fusion_segmenter import CrossModalSegmenter
from oatf.models.pilot import PilotResidualAdapter, build_model


MODALITIES = ("s2", "s1a", "s1d")


def configuration(active=MODALITIES, gate="none", sar="shared", features="adapter",
                  embedding=False, orbit_gate=True, disable_modality_embedding=True):
    return {"model": {
        "variant": "b2", "encoder_widths": [4, 8], "decoder_widths": [4, 8],
        "n_head": 2, "d_model": 8, "d_k": 2, "anchor_count": 2,
        "frame_chunk_size": 2, "checkpoint_spatial": False,
        "temporal_dropout": 0.0, "attention_dropout": 0.0,
        "alignment_dropout": 0.0, "pixel_chunk_size": 64,
        "time_window": [0, 460], "time_bias_hidden": 4,
    }, "modules": {
        "gate_mode": gate, "sar_mode": sar, "gate_hidden": 4,
        "adapter_ratio": 4, "gate_logit_bound": 2.0,
    }, "pilot": {
        "active_modalities": list(active), "sar_features": features,
        "orbit_embedding": embedding, "orbit_gate": orbit_gate,
        "disable_modality_embedding": disable_modality_embedding,
    }}


def batch(active=MODALITIES, size=8):
    result = {"modality_present": torch.zeros(2, 3, dtype=torch.bool)}
    for index, (key, channels) in enumerate((("s2", 10), ("s1a", 3), ("s1d", 3))):
        if key not in active:
            continue
        time = index + 1
        result[key] = torch.randn(2, time, channels, size, size)
        result[f"dates_{key}"] = (torch.arange(time) * 50 + 10)[None].repeat(2, 1)
        result[f"mask_{key}"] = torch.ones(2, time, dtype=torch.bool)
        result["modality_present"][:, index] = True
    return result


def refresh(value, active=MODALITIES):
    for key in active:
        value["modality_present"][:, MODALITIES.index(key)] = value[f"mask_{key}"].any(1)


class PilotModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(21)

    def test_seven_groups_have_true_restricted_inputs_and_no_unused_encoders(self):
        for count in range(1, 4):
            for active in itertools.combinations(MODALITIES, count):
                with self.subTest(active=active):
                    model = build_model(configuration(active)).eval()
                    expected = ({"s2"} if "s2" in active else set())
                    if any(key != "s2" for key in active):
                        expected.add("s1a")
                    self.assertEqual(set(model.encoders), expected)
                    value = batch(active)
                    with torch.no_grad():
                        result = model(value, return_aux=True)
                    self.assertEqual(result["logits"].shape, (2, 19, 8, 8))
                    self.assertEqual(set(result["aux"]["modality_slices"]), set(active))
                    self.assertEqual(set(result["prototype_features"]), set(active))
                    self.assertEqual(result["aux"]["frame_attention"].shape[2], sum(value[key].shape[1] for key in active))
                    # Inactive values and their presence metadata cannot leak
                    # into training/validation through the model interface.
                    poisoned = copy.deepcopy(value)
                    for key in set(MODALITIES) - set(active):
                        poisoned[key] = "must never be read"
                        poisoned[f"dates_{key}"] = float("nan")
                        poisoned[f"mask_{key}"] = "invalid"
                        poisoned["modality_present"][:, MODALITIES.index(key)] = True
                    with torch.no_grad():
                        torch.testing.assert_close(model(poisoned)["logits"], result["logits"], rtol=0, atol=0)

    def test_orbit_parameter_flag_is_separate_from_inherited_modality_embedding(self):
        for enabled in (False, True):
            model = build_model(configuration(embedding=enabled))
            names = set(dict(model.named_parameters()))
            self.assertFalse(hasattr(model.alignment, "modality_embedding"))
            self.assertFalse(any("modality_embedding" in name or "orbit_offset" in name for name in names))
            self.assertEqual({name for name in names if name.startswith("orbit_embeddings.")},
                             {"orbit_embeddings.s1a", "orbit_embeddings.s1d"} if enabled else set())
            self.assertFalse(model.alignment.relative_time_bias)
        m2 = build_model(configuration(
            sar="independent", features="plain", orbit_gate=False,
            disable_modality_embedding=False,
        ))
        self.assertTrue(hasattr(m2.alignment, "modality_embedding"))
        self.assertTrue(m2.alignment.modality_embedding.requires_grad)

    def test_m2_disabled_path_preserves_original_b2(self):
        config = configuration(sar="independent", features="plain", orbit_gate=False,
                               disable_modality_embedding=False)
        torch.manual_seed(8)
        original = CrossModalSegmenter(config["model"]).eval()
        torch.manual_seed(8)
        pilot = build_model(config).eval()
        self.assertEqual(set(original.state_dict()), set(pilot.state_dict()))
        value = batch()
        with torch.no_grad():
            torch.testing.assert_close(original(value)["logits"], pilot(value)["logits"], rtol=0, atol=0)

    def test_zero_initialized_explicit_embedding_preserves_paired_outputs(self):
        baseline = build_model(configuration()).eval()
        embedded = build_model(configuration(embedding=True)).eval()
        report = embedded.load_state_dict(baseline.state_dict(), strict=False)
        self.assertEqual(set(report.missing_keys), {"orbit_embeddings.s1a", "orbit_embeddings.s1d"})
        self.assertFalse(report.unexpected_keys)
        self.assertTrue(all(bool((value == 0).all()) for value in embedded.orbit_embeddings.values()))
        value = batch()
        with torch.no_grad():
            torch.testing.assert_close(baseline(value)["logits"], embedded(value)["logits"], rtol=0, atol=0)

    def test_arbitrary_adapter_parameters_preserve_each_frame_channel_spatial_mean(self):
        adapter = PilotResidualAdapter(8, 4)
        self.assertIsNone(adapter.layers[-1].bias)
        for scale in (.1, 1., 3.):
            with self.subTest(scale=scale), torch.no_grad():
                for parameter in adapter.parameters():
                    parameter.normal_(0, scale)
                frames = torch.randn(5, 8, 7, 9)
                adapted = adapter(frames)
                residual = adapted - frames
                torch.testing.assert_close(
                    residual.mean((-2, -1)), torch.zeros(5, 8), rtol=0, atol=5e-6,
                )
                torch.testing.assert_close(
                    adapted.mean((-2, -1)), frames.mean((-2, -1)), rtol=0, atol=5e-6,
                )
                self.assertGreater(float(residual.abs().sum()), 0)

    def test_spatially_uniform_input_has_no_adapter_residual_even_with_hidden_bias(self):
        adapter = PilotResidualAdapter(8, 4)
        with torch.no_grad():
            for parameter in adapter.parameters():
                parameter.normal_(0, .5)
            adapter.layers[0].bias.fill_(3.)
            frames = torch.randn(4, 8, 1, 1).expand(-1, -1, 6, 7)
            torch.testing.assert_close(adapter(frames), frames, rtol=0, atol=1e-6)

    def test_nonzero_embedding_changes_channel_means_that_any_adapter_must_preserve(self):
        baseline = build_model(configuration()).eval()
        embedded = build_model(configuration(embedding=True)).eval()
        embedded.load_state_dict(baseline.state_dict(), strict=False)
        value = batch()
        with torch.no_grad():
            for index, key in enumerate(embedded.active_sar):
                vector = torch.linspace(.2, .9, 8).reshape(1, 8, 1, 1) * (index + 1)
                embedded.orbit_embeddings[key].copy_(vector)
                # Even nonzero hidden biases and output weights cannot create
                # an adapter residual with a constant per-channel component.
                for parameter in baseline.sar_adapters[key].parameters():
                    parameter.normal_(0, .5)
            baseline_encoded = baseline._encode(value)
            embedded_encoded = embedded._encode(value)
            for key in embedded.active_sar:
                raw = baseline_encoded[key]["features"][-1].float()
                baseline_bottom = baseline_encoded[key]["bottom"].flatten(0, 1)
                embedded_bottom = embedded_encoded[key]["bottom"].flatten(0, 1)
                torch.testing.assert_close(
                    baseline_bottom.mean((-2, -1)), raw.mean((-2, -1)), rtol=0, atol=2e-6,
                )
                expected = embedded.orbit_embeddings[key].flatten()[None].expand(len(raw), -1)
                torch.testing.assert_close(
                    (embedded_bottom - baseline_bottom).mean((-2, -1)), expected,
                    rtol=0, atol=2e-6,
                )
            # Isolate the explicit vector for the prediction intervention too.
            for key in baseline.active_sar:
                baseline.sar_adapters[key].load_state_dict(embedded.sar_adapters[key].state_dict())
            self.assertGreater(float((embedded(value)["logits"] - baseline(value)["logits"]).abs().max()), 1e-7)

    def test_sar_encoder_is_registered_once_and_private_adapters_are_not_aliases(self):
        model = build_model(configuration())
        self.assertIs(model.encoder_for("s1a"), model.encoder_for("s1d"))
        self.assertFalse(any(key.startswith("encoders.s1d.") for key in model.state_dict()))
        self.assertIsNot(model.sar_adapters["s1a"], model.sar_adapters["s1d"])
        parameters = list(model.parameters())
        self.assertEqual(len(parameters), len({id(value) for value in parameters}))
        independent = build_model(configuration(sar="independent"))
        self.assertLess(sum(value.numel() for value in parameters),
                        sum(value.numel() for value in independent.parameters()))
        single = build_model(configuration(("s1d",)))
        self.assertEqual(set(single.encoders), {"s1a"})
        self.assertEqual(set(single.sar_adapters), {"s1d"})

    def test_plain_control_has_no_adapters_and_s2_only_has_no_sar_parameters(self):
        model = build_model(configuration(features="plain", orbit_gate=False))
        self.assertFalse(hasattr(model, "sar_adapters"))
        self.assertFalse(hasattr(model, "orbit_gate"))
        optical = build_model(configuration(("s2",), embedding=True))
        self.assertEqual(set(optical.encoders), {"s2"})
        self.assertFalse(hasattr(optical, "sar_adapters"))
        self.assertFalse(hasattr(optical, "orbit_gate"))
        self.assertFalse(hasattr(optical, "orbit_embeddings"))

    def test_orbit_scorer_uses_features_without_positional_key_weights(self):
        model = build_model(configuration()).eval()
        value = batch()
        # Same masks/dates/counts permit an exact swap intervention. The
        # scorer receives [B,track,C], with the same Linear for each track.
        for key in ("s1a", "s1d"):
            value[key] = torch.randn(2, 1, 3, 8, 8)
            value[f"mask_{key}"] = torch.ones(2, 1, dtype=torch.bool)
            value[f"dates_{key}"] = torch.full((2, 1), 10)
        encoded = {key: {"bottom": torch.full((2, 1, 8, 4, 4), float(i + 1))}
                   for i, key in enumerate(MODALITIES)}
        with torch.no_grad():
            model.orbit_gate[0].weight.fill_(.1)
            model.orbit_gate[0].bias.zero_()
            model.orbit_gate[-1].weight.fill_(.2)
            weights = model._priors(value, encoded)[-1]
            swapped = dict(encoded, s1a=encoded["s1d"], s1d=encoded["s1a"])
            swapped_weights = model._priors(value, swapped)[-1]
        self.assertFalse(torch.equal(weights[:, 0], weights[:, 1]))
        torch.testing.assert_close(weights.flip(1), swapped_weights)

    def test_missing_rows_are_safe_and_have_no_prototype_contribution(self):
        model = build_model(configuration(gate="gap", embedding=True)).train()
        value = batch()
        for key in MODALITIES:
            value[f"mask_{key}"][:] = False
            value[key][:] = float("nan")
            value[f"dates_{key}"] = value[f"dates_{key}"].float().fill_(float("nan"))
        refresh(value)
        result = model(value, return_aux=True)
        self.assertTrue(bool(torch.isfinite(result["logits"]).all()))
        self.assertEqual(float(result["aux"]["modality_weights"].abs().sum()), 0)
        self.assertEqual(float(result["aux"]["orbit_weights"].abs().sum()), 0)
        for key in MODALITIES:
            self.assertFalse(bool(result["prototype_valid"][key].any()))
            self.assertFalse(bool(result["prototype_present"][key].any()))
            self.assertEqual(float(result["prototype_features"][key].abs().sum()), 0)
        F.cross_entropy(result["logits"], torch.randint(0, 19, (2, 8, 8))).backward()
        self.assertTrue(all(bool(torch.isfinite(parameter.grad).all())
                            for parameter in model.parameters() if parameter.grad is not None))
        self.assertIsNotNone(model.alignment.missing_token.grad)

    def test_prototype_features_exclude_missing_frames_and_reach_each_encoder(self):
        model = build_model(configuration(embedding=True)).train()
        value = batch()
        value["mask_s1d"][1] = False
        value["s1d"][1] = float("nan")
        refresh(value)
        result = model(value, return_aux=True)
        self.assertIs(result["prototype_features"], result["aux"]["prototype_features"])
        losses = []
        for key, features in result["prototype_features"].items():
            features.retain_grad()
            valid = result["prototype_valid"][key]
            target = torch.randn_like(features)
            losses.append((features - target).square().permute(0, 2, 3, 1)[valid].mean())
        self.assertFalse(bool(result["prototype_valid"]["s1d"][1].any()))
        self.assertEqual(float(result["prototype_features"]["s1d"][1].abs().sum()), 0)
        sum(losses).backward()
        for key, features in result["prototype_features"].items():
            self.assertIsNotNone(features.grad)
            self.assertGreater(float(features.grad.abs().sum()), 0)
            self.assertGreater(float(model.encoder_for(key).in_conv[0].weight.grad.abs().sum()), 0)
        for adapter in model.sar_adapters.values():
            self.assertGreater(float(adapter.layers[-1].weight.grad.abs().sum()), 0)
        for embedding in model.orbit_embeddings.values():
            self.assertGreater(float(embedding.grad.abs().sum()), 0)

    def test_m2_feature_and_gap_controls_have_paired_capacity_and_use_current_dates(self):
        def m2(mode):
            return configuration(gate=mode, sar="independent", features="plain",
                                 orbit_gate=False, disable_modality_embedding=False)
        gap = build_model(m2("gap")).eval()
        feature = build_model(m2("features")).eval()
        feature.load_state_dict(gap.state_dict(), strict=True)
        with torch.no_grad():
            for model in (gap, feature):
                model.reliability_gate[0].weight.zero_()
                model.reliability_gate[0].bias.zero_()
                model.reliability_gate[0].weight[0, 8 + 1] = 1
                model.reliability_gate[-1].weight.zero_()
                model.reliability_gate[-1].bias.zero_()
                model.reliability_gate[-1].weight[0, 0] = 1
        value = batch()
        changed = copy.deepcopy(value)
        changed["dates_s2"][:, 0] = 230
        with torch.no_grad():
            self.assertFalse(torch.equal(gap(value, return_aux=True)["aux"]["modality_weights"],
                                         gap(changed, return_aux=True)["aux"]["modality_weights"]))
            torch.testing.assert_close(feature(value, return_aux=True)["aux"]["modality_weights"],
                                       feature(changed, return_aux=True)["aux"]["modality_weights"], rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in gap.parameters()), sum(p.numel() for p in feature.parameters()))

    def test_configuration_and_date_order_are_validated(self):
        for bad_active in ([], ["s2", "s2"], ["unknown"]):
            with self.assertRaisesRegex(ValueError, "active_modalities"):
                build_model(configuration(bad_active))
        invalid = configuration()
        invalid["model"]["variant"] = "m1"
        with self.assertRaisesRegex(ValueError, "disables M1"):
            build_model(invalid)
        invalid = configuration()
        invalid["pilot"]["orbit_embedding"] = 1
        with self.assertRaises(ValueError):
            build_model(invalid)
        value = batch()
        value["dates_s1d"][:, [0, 1]] = value["dates_s1d"][:, [1, 0]]
        with self.assertRaisesRegex(ValueError, "nondecreasing"):
            build_model(configuration())(value)


if __name__ == "__main__":
    unittest.main()
