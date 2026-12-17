"""Offline CPU tests for model scheduling, GT shape and frozen clean protocols."""
import json
import unittest

import torch
from torch.nn import functional as F

import train_v2
from oatf.nextstage import runner
from v2_models.rsff import RSFFAdapted
from vendor.rsff.networks.mynet_multi_time2_64 import Mynet


def batch(size, n=2):
    x = {}
    for m, c in (("s2", 10), ("s1a", 3), ("s1d", 3)):
        x[m] = torch.randn(n, 3, c, size, size)
        x["dates_"+m] = torch.tensor([[0, 197, 460]]).expand(n, -1)
        x["mask_"+m] = torch.ones(n, 3, dtype=torch.bool)
        x["mask_"+m][0, -1] = False
    return x


class AdapterTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(174)

    def test_recipes(self):
        for method in ("rsff", "anysat", "anysat_tiny"):
            cfg = json.loads((train_v2.ROOT / f"configs/{method}.json").read_bytes())
            runner.validate_config(cfg)
            self.assertEqual(cfg["training"]["early_stopping"],
                             {"min_epochs": 40, "patience": 15, "min_delta": 0.0})
            self.assertEqual(cfg["training"]["batch_size"], 4)
            self.assertEqual(cfg["evaluation"]["test_scenarios"], ["none"])

    def test_rsff_bounded_forward_backward(self):
        # Exercise nontrivial masks, BatchNorm, both attention paths and dropout.
        # Float64 avoids magnifying small convolution rounding differences in
        # the discontinuous top-k attention selection and max-pool gradients.
        fast = RSFFAdapted({"rsff_slots": 3, "rsff_input_size": 64}).double()
        slow = RSFFAdapted({"rsff_slots": 3, "rsff_input_size": 64}).double()
        slow.network.forward = Mynet.forward.__get__(slow.network)
        slow.load_state_dict(fast.state_dict(), strict=True)
        x = batch(64)
        for name in ("s2", "s1a", "s1d"):
            x[name] = x[name].double()
        label = torch.randint(0, 19, (2, 64, 64))
        def run(model):
            torch.manual_seed(916)
            logits = model(x)["logits"]
            self.assertEqual(logits.shape, (2, 19, 64, 64))
            F.cross_entropy(logits, label).backward()
            return logits.detach()

        reference, actual = run(slow), run(fast)
        torch.testing.assert_close(actual, reference, atol=1e-8, rtol=1e-7)
        for (name, a), (_, b) in zip(fast.named_parameters(), slow.named_parameters()):
            if b.grad is None:
                self.assertIsNone(a.grad)
                continue
            self.assertTrue(torch.isfinite(a.grad).all(), name)
            torch.testing.assert_close(a.grad, b.grad, atol=1e-8, rtol=1e-7, msg=name)
        for a, b in zip(fast.buffers(), slow.buffers()):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)

    def test_anysat_padding_and_backward(self):
        from v2_models.anysat import AnySatSegmentation
        model = AnySatSegmentation(size="tiny", image_size=16, scale=4, row_chunk=8)
        x = batch(16)
        logits = model(x)["logits"]
        self.assertEqual(logits.shape, (2, 19, 16, 16))
        F.cross_entropy(logits, torch.randint(0, 19, (2, 16, 16))).backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads and all(torch.isfinite(t).all() for t in grads))
        model.eval()
        with torch.no_grad():
            first = model(x)["logits"]
            for key in ("s2", "s1a", "s1d"):
                x[key][0, -1] = 500
            torch.testing.assert_close(model(x)["logits"], first)


if __name__ == "__main__":
    unittest.main()
