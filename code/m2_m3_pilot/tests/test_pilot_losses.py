"""Objective boundaries: void/confidence masks and training-only prototypes."""
import pathlib
import sys
import unittest

import torch
from torch.nn import functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from oatf.pilot.losses import confidence_masked_kl, prototype_contrastive_loss


class DistillationTests(unittest.TestCase):
    def test_exact_fp32_masked_kl_and_frozen_teacher(self):
        student = torch.tensor([[[[.2, 2., 4.]], [[-.4, -2., -4.]]]], requires_grad=True)
        teacher = torch.tensor([[[[4., 0., -4.]], [[-4., 0., 4.]]]], requires_grad=True)
        labels = torch.tensor([[[0, 1, -100]]])
        actual = confidence_masked_kl(student, teacher, labels, temperature=2., min_confidence=.7)
        expected = F.kl_div(F.log_softmax(student[..., :1].float() / 2., 1),
            F.softmax(teacher[..., :1].detach().float() / 2., 1), reduction="sum") * 4.
        torch.testing.assert_close(actual, expected)
        self.assertEqual(actual.dtype, torch.float32)
        actual.backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(bool(student.grad[..., 0].abs().sum() > 0))
        self.assertEqual(float(student.grad[..., 1:].abs().sum()), 0.)

    def test_no_confident_pixels_has_differentiable_zero(self):
        logits = torch.zeros(1, 19, 2, 2, requires_grad=True)
        loss = confidence_masked_kl(logits, logits.detach(), torch.zeros(1, 2, 2, dtype=torch.long))
        loss.backward()
        self.assertEqual(float(loss), 0.)
        self.assertEqual(float(logits.grad.abs().sum()), 0.)

    def test_invalid_temperature_confidence_and_shape(self):
        logits, labels = torch.zeros(1, 19, 2, 2), torch.zeros(1, 2, 2, dtype=torch.long)
        for value in (0, -1, float("nan"), True):
            with self.assertRaises(ValueError):
                confidence_masked_kl(logits, logits, labels, temperature=value)
        with self.assertRaises(ValueError):
            confidence_masked_kl(logits, logits, labels, min_confidence=1.1)


class PrototypeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.labels = torch.tensor([[[0, 0, 1, 1], [0, 0, 1, 1],
                                     [0, 0, 1, 1], [-100, -100, -100, -100]]])

    def features(self, side=2):
        return {key: torch.randn(1, 4, side, side, requires_grad=True) for key in ("s2", "s1a", "s1d")}

    def test_downsampled_training_labels_produce_all_feature_gradients(self):
        features = self.features()
        loss = prototype_contrastive_loss(features, self.labels, min_samples_per_class=2)
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        for value in features.values():
            self.assertTrue(bool(torch.isfinite(value.grad).all()))
            self.assertGreater(float(value.grad.abs().sum()), 0.)

    def test_ignore_and_missing_modality_have_zero_gradient(self):
        features = self.features(4)
        loss = prototype_contrastive_loss(features, self.labels,
            modality_present={"s1d": torch.zeros(1, dtype=torch.bool)})
        loss.backward()
        self.assertEqual(float(features["s1d"].grad.abs().sum()), 0.)
        for key in ("s2", "s1a"):
            self.assertEqual(float(features[key].grad[..., -1, :].abs().sum()), 0.)

    def test_sampling_is_bounded_influence_and_reproducible(self):
        features = self.features(4)
        torch.manual_seed(9)
        first = prototype_contrastive_loss(features, self.labels, max_samples_per_class=2)
        torch.manual_seed(9)
        second = prototype_contrastive_loss(features, self.labels, max_samples_per_class=2)
        torch.testing.assert_close(first, second)
        first.backward()
        for value in features.values():
            nonzero_pixels = (value.grad.abs().sum(1) > 0).sum()
            self.assertLessEqual(int(nonzero_pixels), 4)

    def test_insufficient_or_no_crossmodal_support_is_differentiable_zero(self):
        for labels in (torch.full_like(self.labels, -100), self.labels):
            features = self.features()
            loss = prototype_contrastive_loss(features, labels, active_modalities=["s2"])
            loss.backward()
            self.assertEqual(float(loss), 0.)
            self.assertIsNotNone(features["s2"].grad)

    def test_validation_test_labels_cannot_build_prototypes(self):
        for split in ("val", "test"):
            with self.assertRaisesRegex(ValueError, "training-only"):
                prototype_contrastive_loss(self.features(), self.labels, split=split)
        for kwargs in ({"temperature": 0}, {"min_samples_per_class": 5, "max_samples_per_class": 2}):
            with self.assertRaises(ValueError):
                prototype_contrastive_loss(self.features(), self.labels, **kwargs)


if __name__ == "__main__":
    unittest.main()
