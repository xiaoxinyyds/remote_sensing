"""B1 scientific invariants: three real branches, explicit masks, and safe absence."""

from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "tools"))

import torch
import torch.nn.functional as F

from oatf.models import LateFusion
from verify_b1 import sample_batch, tiny_config, with_padding


class LateFusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(23)
        self.batch = sample_batch()
        self.model = LateFusion(tiny_config())

    def test_b4_asynchronous_inputs_have_finite_logits_and_all_three_branches_learn(self):
        self.model.train()
        logits = self.model(self.batch)["logits"]
        self.assertEqual(tuple(logits.shape), (4, 19, 16, 16))
        loss = F.cross_entropy(logits, self.batch["label"])
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        for key in ("s2", "s1a", "s1d"):
            grads = [p.grad for n, p in self.model.named_parameters() if n.startswith(f"branches.{key}.") and p.grad is not None]
            self.assertTrue(grads, key)
            self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads), key)
            self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0, key)

    def test_padding_and_masked_pixel_contents_cannot_change_real_output(self):
        self.model.eval()
        altered = copy.deepcopy(self.batch)
        for key in ("s2", "s1a", "s1d"):
            altered[key][~altered[f"mask_{key}"]] = -999.0
            altered[f"dates_{key}"][~altered[f"mask_{key}"]] = -777
        with torch.no_grad():
            expected = self.model(self.batch)["logits"]
            torch.testing.assert_close(expected, self.model(altered)["logits"], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(expected, self.model(with_padding(self.batch))["logits"], rtol=1e-5, atol=1e-6)

    def test_whole_modality_and_all_modality_absence_have_finite_fallbacks(self):
        self.model.eval()
        for absent in ((0,), (1, 2), (0, 1, 2)):
            batch = copy.deepcopy(self.batch)
            for index in absent:
                key = ("s2", "s1a", "s1d")[index]
                batch[f"mask_{key}"].zero_()
                batch[f"lengths_{key}"].zero_()
                batch["modality_present"][:, index] = False
            with self.subTest(absent=absent), torch.no_grad():
                logits = self.model(batch)["logits"]
                self.assertEqual(tuple(logits.shape), (4, 19, 16, 16))
                self.assertTrue(bool(torch.isfinite(logits).all()))

    def test_real_zero_observations_are_distinct_from_a_missing_modality(self):
        self.model.eval()
        observed = copy.deepcopy(self.batch)
        observed["s2"].zero_()
        missing = copy.deepcopy(observed)
        missing["mask_s2"].zero_()
        missing["lengths_s2"].zero_()
        missing["modality_present"][:, 0] = False
        with torch.no_grad():
            valid_features = self.model(observed, return_features=True)["branch_features"]["s2"]
            absent_features = self.model(missing, return_features=True)["branch_features"]["s2"]
        self.assertTrue(bool(torch.isfinite(valid_features).all()))
        self.assertGreater(float((valid_features - absent_features).abs().max()), 0)

    def test_frame_chunking_and_checkpointing_preserve_eval_and_training_gradients(self):
        config = tiny_config()
        config.update(frame_chunk_size=1, checkpoint_spatial=True)
        alternate = LateFusion(config)
        alternate.load_state_dict(self.model.state_dict())
        self.model.eval()
        alternate.eval()
        with torch.no_grad():
            torch.testing.assert_close(self.model(self.batch)["logits"], alternate(self.batch)["logits"], rtol=2e-5, atol=2e-6)
        # Different convolution batch shapes have small FP32 rounding changes.
        # Float64 isolates the mathematical chunk/checkpoint equivalence from
        # that backend numerical effect, including the subsequent decoder BN.
        self.model.double()
        alternate.double()
        batch = {key: value.double() if value.dtype.is_floating_point else value for key, value in self.batch.items()}
        self.model.train()
        alternate.train()
        torch.manual_seed(321)
        F.cross_entropy(self.model(batch)["logits"], batch["label"]).backward()
        torch.manual_seed(321)
        F.cross_entropy(alternate(batch)["logits"], batch["label"]).backward()
        lhs, rhs = dict(self.model.named_parameters()), dict(alternate.named_parameters())
        for name, parameter in lhs.items():
            if parameter.grad is None:
                self.assertIsNone(rhs[name].grad, name)
            else:
                self.assertTrue(bool(torch.isfinite(rhs[name].grad).all()), name)
                torch.testing.assert_close(parameter.grad, rhs[name].grad, rtol=1e-9, atol=1e-10, msg=name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
