"""Checks of direction, masks, scaling and gradient ownership for KD."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oatf.nextstage.losses import confidence_masked_kl


class DistillationTests(unittest.TestCase):
    def test_matches_manual_teacher_to_student_kl_and_temperature_scaling(self):
        student = torch.tensor([[[[0.2]], [[-0.7]], [[0.4]]]], requires_grad=True)
        teacher = torch.tensor([[[[3.0]], [[0.1]], [[-0.8]]]], requires_grad=True)
        labels = torch.zeros((1, 1, 1), dtype=torch.int64); t = 2.0
        q = torch.softmax(teacher.detach() / t, dim=1)
        expected = (q * (torch.log(q) - torch.log_softmax(student / t, dim=1))).sum() * t*t
        actual = confidence_masked_kl(student, teacher, labels, temperature=t, min_confidence=0)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-6))
        actual.backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(bool(torch.isfinite(student.grad).all()))
        self.assertGreater(float(student.grad.abs().sum()), 0)

    def test_ignore_and_confidence_filter_are_applied_per_pixel(self):
        student = torch.tensor([[[[0.0, 100.0, -80.0]], [[0.0, -100.0, 80.0]]]], requires_grad=True)
        teacher = torch.tensor([[[[5.0, -5.0, 0.0]], [[-5.0, 5.0, 0.0]]]])
        labels = torch.tensor([[[0, -100, 1]]], dtype=torch.int64)
        loss = confidence_masked_kl(student, teacher, labels, min_confidence=0.7)
        reference = confidence_masked_kl(student[..., :1], teacher[..., :1], labels[..., :1], min_confidence=0.7)
        self.assertTrue(torch.equal(loss, reference))
        loss.backward()
        self.assertTrue(bool((student.grad[..., 1:] == 0).all()))

    def test_confidence_uses_unsoftened_teacher_probabilities(self):
        # T=100 would make this teacher uncertain if the wrong confidence were used.
        student = torch.zeros((1, 2, 1, 1), requires_grad=True)
        teacher = torch.tensor([[[[5.0]], [[-5.0]]]])
        loss = confidence_masked_kl(student, teacher, torch.zeros((1, 1, 1), dtype=torch.int64), temperature=100, min_confidence=0.99)
        self.assertGreater(float(loss), 0)

    def test_no_selected_pixels_has_safe_differentiable_zero(self):
        for all_ignore in [False, True]:
            student = torch.randn((2, 3, 2, 2), requires_grad=True)
            teacher = torch.zeros_like(student, requires_grad=True)
            labels = torch.full((2, 2, 2), -100 if all_ignore else 0, dtype=torch.int64)
            loss = confidence_masked_kl(student, teacher, labels, min_confidence=0.7)
            self.assertEqual(float(loss), 0)
            loss.backward()
            self.assertTrue(bool((student.grad == 0).all()))
            self.assertIsNone(teacher.grad)

    def test_identical_distributions_have_zero_loss(self):
        teacher = torch.tensor([[[[4.0, 0.0]], [[-4.0, 1.0]]]])
        student = teacher.clone().requires_grad_()
        loss = confidence_masked_kl(student, teacher, torch.zeros((1, 1, 2), dtype=torch.int64), min_confidence=0)
        self.assertLess(abs(float(loss)), 1e-6)

    def test_rejects_invalid_hyperparameters_and_nonfinite_logits(self):
        s = torch.zeros((1, 2, 1, 1)); t = s.clone(); y = torch.zeros((1, 1, 1), dtype=torch.int64)
        for temperature in [0, -1, float("nan"), True]:
            with self.subTest(temperature=temperature), self.assertRaises(ValueError):
                confidence_masked_kl(s, t, y, temperature=temperature)
        for threshold in [-0.1, 1.1, float("nan"), True]:
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                confidence_masked_kl(s, t, y, min_confidence=threshold)
        t[0, 0, 0, 0] = float("nan")
        with self.assertRaises(FloatingPointError): confidence_masked_kl(s, t, y)

    def test_fp16_input_computes_finite_fp32_loss(self):
        s = torch.tensor([[[[30.0]], [[-30.0]]]], dtype=torch.float16, requires_grad=True)
        t = -s.detach()
        loss = confidence_masked_kl(s, t, torch.zeros((1, 1, 1), dtype=torch.int64), min_confidence=0.7)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward(); self.assertTrue(bool(torch.isfinite(s.grad).all()))


if __name__ == "__main__":
    unittest.main()
