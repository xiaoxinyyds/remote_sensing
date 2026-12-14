"""CPU-first B4 forward/backward and mask smoke check; no dataset or training job."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import torch
import torch.nn.functional as F


def tiny_config():
    return {"encoder_widths": [8, 8, 16, 16], "decoder_widths": [8, 8, 8, 16],
            "n_head": 4, "d_model": 16, "d_k": 4, "num_classes": 19,
            "frame_chunk_size": 2, "checkpoint_spatial": False}


def sample_batch(device="cpu", batch_size=4, spatial=16):
    generator = torch.Generator().manual_seed(17)
    batch = {"modality_present": torch.ones((batch_size, 3), dtype=torch.bool, device=device)}
    for key, channels, maximum in (("s2", 10, 2), ("s1a", 3, 3), ("s1d", 3, 4)):
        image = torch.randn((batch_size, maximum, channels, spatial, spatial), generator=generator).to(device)
        mask = torch.zeros((batch_size, maximum), dtype=torch.bool, device=device)
        lengths = []
        for row in range(batch_size):
            length = max(1, maximum - (row % 2))
            mask[row, :length] = True
            lengths.append(length)
        batch[key] = image
        batch[f"dates_{key}"] = (torch.arange(maximum, device=device) * 9 + channels).repeat(batch_size, 1)
        batch[f"mask_{key}"] = mask
        batch[f"lengths_{key}"] = torch.tensor(lengths, device=device)
    batch["label"] = torch.randint(0, 19, (batch_size, spatial, spatial), generator=generator).to(device)
    return batch


def with_padding(batch, extra=2):
    result = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    for key in ("s2", "s1a", "s1d"):
        x = result[key]
        result[key] = torch.cat([x, torch.full((x.shape[0], extra, *x.shape[2:]), 123.0, device=x.device)], dim=1)
        result[f"dates_{key}"] = torch.cat([result[f"dates_{key}"], torch.full((x.shape[0], extra), 777, dtype=torch.int64, device=x.device)], dim=1)
        result[f"mask_{key}"] = torch.cat([result[f"mask_{key}"], torch.zeros((x.shape[0], extra), dtype=torch.bool, device=x.device)], dim=1)
    return result


def run(device, amp=False):
    from oatf.models import LateFusion

    torch.set_num_threads(2)
    torch.manual_seed(23)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if amp and device.type != "cuda":
        raise ValueError("--amp requires --device cuda")
    config = tiny_config()
    if amp:
        config["checkpoint_spatial"] = True
    model = LateFusion(config).to(device)
    batch = sample_batch(device)
    model.train()
    attempts = []
    optimizer_steps = 0
    if amp:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scaler = torch.amp.GradScaler("cuda")
        # An initial FP16 overflow is expected to lower GradScaler's scale;
        # it is only a failure if no finite update can be completed.
        for attempt in range(12):
            optimizer.zero_grad(set_to_none=True)
            scale = scaler.get_scale()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                output = model(batch)["logits"]
                loss = F.cross_entropy(output, batch["label"])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            finite_gradients = all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
            scaler.step(optimizer)
            scaler.update()
            attempts.append({"attempt": attempt + 1, "scale_before": scale,
                             "scale_after": scaler.get_scale(), "gradients_finite": finite_gradients,
                             "loss": float(loss.detach())})
            if finite_gradients:
                optimizer_steps = 1
                break
        if optimizer_steps != 1:
            raise AssertionError("No finite AMP optimizer update after GradScaler retries")
        if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
            raise AssertionError("Nonfinite weights after AMP optimizer update")
    else:
        output = model(batch)["logits"]
        loss = F.cross_entropy(output, batch["label"])
        loss.backward()
    if tuple(output.shape) != (4, 19, 16, 16) or not bool(torch.isfinite(output).all()) or not bool(torch.isfinite(loss)):
        raise AssertionError("Invalid B4 segmentation output/loss")
    norms = {}
    for key in ("s2", "s1a", "s1d"):
        gradients = [p.grad for n, p in model.named_parameters() if n.startswith(f"branches.{key}.") and p.grad is not None]
        if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
            raise AssertionError(f"Missing or nonfinite gradients in {key}")
        norms[key] = sum(float(g.abs().sum()) for g in gradients)
        if norms[key] <= 0:
            raise AssertionError(f"No real gradient flows through {key}")
    model.eval()
    eval_context = torch.autocast(device_type="cuda", dtype=torch.float16) if amp else nullcontext()
    with torch.no_grad(), eval_context:
        reference = model(batch)["logits"]
        padded = model(with_padding(batch))["logits"]
        max_padding_difference = float((reference - padded).abs().max())
        torch.testing.assert_close(reference, padded, rtol=1e-3 if amp else 1e-5, atol=2e-4 if amp else 1e-6)
        missing_results = {}
        for name, missing in (("optical_missing", (0,)), ("sar_missing", (1, 2)), ("all_missing", (0, 1, 2))):
            altered = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            for index in missing:
                key = ("s2", "s1a", "s1d")[index]
                altered[f"mask_{key}"].zero_()
                altered[f"lengths_{key}"].zero_()
                altered["modality_present"][:, index] = False
            prediction = model(altered)["logits"]
            missing_results[name] = bool(torch.isfinite(prediction).all())
            if not missing_results[name]:
                raise AssertionError(f"NaN/Inf for {name}")
    return {"status": "passed", "device": str(device),
            "scope": "Random synthetic B4 inputs; tiny smoke check only, no dataset or formal training",
            "amp": amp, "optimizer_steps": optimizer_steps, "amp_attempts": attempts,
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "model_config": config, "logits_shape": list(output.shape), "loss": float(loss.detach()),
            "branch_gradient_l1": norms, "padding_max_abs_difference": max_padding_difference,
            "missing_cases_finite": missing_results, "parameter_count": sum(p.numel() for p in model.parameters()),
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--amp", action="store_true", help="CUDA FP16 + GradScaler + one finite optimizer update, encoder checkpointing on")
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs" / "b1_validation" / "model_smoke.json")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    report = run(torch.device(args.device), amp=args.amp)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
