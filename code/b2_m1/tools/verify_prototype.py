"""Paired synthetic B4 verification; CUDA by default, CPU only when requested."""

from __future__ import annotations

import argparse
import copy
from contextlib import nullcontext
import gc
import json
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import torch

from oatf.training.engine import move_to_device
from oatf.training.prototype_runner import (
    assert_local_imports, memory_summary, optimization_attempt,
    resolve_device, synthetic_batch,
)


def add_padding(batch, extra=2):
    result = dict(batch)
    for key in ("s2", "s1a", "s1d"):
        image = batch[key]
        tail = image.new_full((len(image), extra, *image.shape[2:]), 123.0)
        result[key] = torch.cat((image, tail), dim=1)
        result[f"dates_{key}"] = torch.cat((batch[f"dates_{key}"], batch[f"dates_{key}"].new_full((4, extra), 777)), dim=1)
        result[f"mask_{key}"] = torch.cat((batch[f"mask_{key}"], torch.zeros((4, extra), dtype=torch.bool, device=image.device)), dim=1)
        result[f"key_padding_mask_{key}"] = ~result[f"mask_{key}"]
    return result


def remove_modalities(batch, indices):
    result = dict(batch)
    result["modality_present"] = batch["modality_present"].clone()
    for index in indices:
        key = ("s2", "s1a", "s1d")[index]
        result[f"mask_{key}"] = torch.zeros_like(batch[f"mask_{key}"])
        result[f"key_padding_mask_{key}"] = ~result[f"mask_{key}"]
        result[f"lengths_{key}"] = torch.zeros_like(batch[f"lengths_{key}"])
        result["modality_present"][:, index] = False
    return result


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_verification(args):
    assert_local_imports()
    from oatf.models.fusion_segmenter import CrossModalSegmenter

    torch.set_num_threads(2)
    device = resolve_device(args.device)
    configs = {
        "b2": json.loads(args.b2_config.read_text(encoding="utf-8")),
        "m1": json.loads(args.m1_config.read_text(encoding="utf-8")),
    }
    paired = [copy.deepcopy(c) for c in configs.values()]
    for item in paired:
        item["model"].pop("variant")
    if paired[0] != paired[1] or configs["b2"]["model"]["variant"] != "b2" or configs["m1"]["model"]["variant"] != "m1":
        raise ValueError("Paired verification requires configs differing only by model.variant")
    report = {
        "scope": "synthetic_B4_development_verification_not_a_formal_training_result",
        "formal_result": False, "device": str(device), "torch": torch.__version__,
        "imported_source": str((PROJECT / "src" / "oatf").resolve()),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "batch_size": 4, "temporal_lengths": [5, 7, 9], "spatial_size": args.spatial_size,
        "paired_configs_only_differ_by_variant": True, "variants": {},
    }
    shared_state, initial_b2 = None, None
    batch_cpu = synthetic_batch(args.spatial_size, seed=17)
    for variant in ("b2", "m1"):
        config = copy.deepcopy(configs[variant]["model"])
        # Dropout is disabled only in this deterministic verification. The
        # actual development-training JSON retains the specified 0.2/0.1.
        config.update(temporal_dropout=0.0, attention_dropout=0.0, alignment_dropout=0.0)
        torch.manual_seed(23)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(23)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        model = CrossModalSegmenter(config)
        if shared_state is None:
            shared_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        else:
            model.load_state_dict(shared_state, strict=True)
        model = model.to(device)
        batch = move_to_device(batch_cpu, device)
        amp = bool(configs[variant]["training"]["amp"] and device.type == "cuda")

        def eval_context():
            return torch.autocast(device_type="cuda", dtype=torch.float16) if amp else nullcontext()

        model.eval()
        with torch.no_grad(), eval_context():
            initial = model(batch)["logits"].float().cpu()
        if initial_b2 is None:
            initial_b2 = initial
        else:
            torch.testing.assert_close(initial_b2, initial, rtol=2e-3 if amp else 1e-5, atol=2e-3 if amp else 1e-6)
            report["initial_zero_bias_b2_m1_max_abs_difference"] = float((initial_b2 - initial).abs().max())
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=0.001)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        bias_last = model.alignment.time_bias_mlp[-1]
        time_bias_before = float(bias_last.weight.detach().float().abs().sum())
        if variant == "m1" and time_bias_before != 0:
            raise AssertionError("M1's last relative-time-bias layer must start at zero")
        model.train()
        synchronize(device)
        began = time.perf_counter()
        attempts = []
        for attempt in range(configs[variant]["training"]["max_attempts_per_update"]):
            result = optimization_attempt(model, batch, optimizer, scaler, device=device, amp=amp)
            attempts.append({"attempt": attempt + 1, **result})
            if result["updated"]:
                break
        else:
            raise FloatingPointError(f"{variant} did not complete a finite optimizer update")
        synchronize(device)
        update_seconds = time.perf_counter() - began
        for key in ("encoders.s2", "encoders.s1a", "encoders.s1d"):
            if result["gradient_l1"][key] <= 0:
                raise AssertionError(f"No real gradient reached {variant} {key}")
        if variant == "m1" and result["gradient_l1"]["alignment.time_bias_mlp"] <= 0:
            raise AssertionError("M1's relative-time-bias MLP received no gradient")
        time_bias_after = float(bias_last.weight.detach().float().abs().sum())
        if variant == "m1" and time_bias_after <= 0:
            raise AssertionError("M1's zero-initialized relative-time-bias layer did not learn in the finite update")
        model.eval()
        with torch.no_grad(), eval_context():
            reference = model(batch, return_aux=True)
            logits, aux = reference["logits"], reference["aux"]
            if tuple(logits.shape) != (4, 19, args.spatial_size, args.spatial_size) or not bool(torch.isfinite(logits).all()):
                raise AssertionError("Invalid segmentation output")
            attention = aux["anchor_attention"]
            combined_mask = torch.cat([batch[f"mask_{k}"] for k in ("s2", "s1a", "s1d")], dim=1)
            invalid = ~combined_mask[None, :, None, :, None, None]
            if not bool((attention.masked_select(invalid) == 0).all()):
                raise AssertionError("Padding received nonzero anchor attention")
            first_s2 = aux["modality_slices"]["s2"][0]
            zero_frame_weight = float(attention[:, 0, :, first_s2].abs().max())
            if zero_frame_weight <= 0:
                raise AssertionError("A real zero-valued frame was incorrectly discarded")
            padded_logits = model(add_padding(batch))["logits"]
            padding_difference = float((logits - padded_logits).abs().max())
            torch.testing.assert_close(logits, padded_logits, rtol=2e-3 if amp else 1e-5, atol=2e-3 if amp else 1e-6)
            missing_results = {}
            for name, indices in (("optical_missing", (0,)), ("sar_missing", (1, 2)), ("all_missing", (0, 1, 2))):
                missing_logits = model(remove_modalities(batch, indices))["logits"]
                missing_results[name] = bool(torch.isfinite(missing_logits).all())
                if not missing_results[name]:
                    raise AssertionError(f"Nonfinite output for {variant}/{name}")
            aux_shapes = {key: list(value.shape) for key, value in aux.items() if isinstance(value, torch.Tensor)}
        synchronize(device)
        report["variants"][variant] = {
            "status": "passed", "amp": amp, "model_config": config,
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "optimizer_updates": 1, "attempts": attempts,
            "relative_time_bias_last_weight_l1_before": time_bias_before,
            "relative_time_bias_last_weight_l1_after": time_bias_after,
            "update_seconds_including_overflow_retries": update_seconds,
            "logits_shape": list(logits.shape), "aux_shapes": aux_shapes,
            "padding_max_abs_difference": padding_difference,
            "real_zero_frame_attention_max": zero_frame_weight,
            "missing_cases_finite": missing_results, **memory_summary(device),
        }
        del model, optimizer, scaler, batch, reference, logits, aux, attention, padded_logits, missing_logits, initial
        gc.collect()
    report["status"] = "passed"
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", help="Explicit --device cpu is required for CPU; no fallback")
    parser.add_argument("--spatial-size", type=int, choices=(16, 32), default=32)
    parser.add_argument("--b2-config", type=Path, default=PROJECT / "configs" / "b2_local.json")
    parser.add_argument("--m1-config", type=Path, default=PROJECT / "configs" / "m1_local.json")
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs" / "verification" / "prototype_smoke.json")
    args = parser.parse_args(argv)
    report = run_verification(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
