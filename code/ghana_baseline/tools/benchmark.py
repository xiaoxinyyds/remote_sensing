"""Compare CUDA training throughput and long-sequence memory on training tiles only."""

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ghana_baseline.collate import africa_collate
from ghana_baseline.constants import IGNORE_INDEX
from ghana_baseline.dataset import AfricaCropDataset
from ghana_baseline.engine import class_weights, make_grad_scaler, move_batch
from ghana_baseline.models import build_model


def choose_tiles(dataset, count, seed, model_type):
    """Stratify by actual frame count, then shuffle to include uneven padding."""
    modalities = ("s1", "s2") if model_type == "late_fusion" else ("s2",)
    lengths = []
    for index, sid in enumerate(dataset.ids):
        frames = 0
        for key in modalities:
            path = Path(dataset.region_dir) / key / f"{key}_{dataset.prefix}{sid}.json"
            frames += len(json.loads(path.read_text())["dates"])
        lengths.append((frames, index))
    lengths.sort()
    selected = [lengths[int((i + 0.5) * len(lengths) / count)][1] for i in range(count)]
    random.Random(seed).shuffle(selected)
    longest = [index for _, index in reversed(lengths)]
    return selected, longest, [lengths[0][0], lengths[-1][0]]


def peak(prefix=""):
    return {
        prefix + "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        prefix + "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
    }


def run_case(config, dataset, selected, longest, result, stress):
    batch_size = result["batch_size"]
    seed = config.get("seed", 1)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    model = build_model(config).to(device).train()
    weights = class_weights(config["region"], dataset.num_classes, config.get("loss_weights", "inv_sqrt"))
    criterion = nn.CrossEntropyLoss(weight=weights, ignore_index=IGNORE_INDEX).to(device)
    warmup = max(1, int(config.get("warmup_steps", 0)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"] / warmup,
                                  weight_decay=config.get("weight_decay", 1e-4))
    amp = config.get("amp", True)
    scaler = make_grad_scaler(device, amp)
    workers = int(config.get("num_workers", 4))
    indices = selected[:batch_size] + selected
    loader = DataLoader(dataset, sampler=indices, batch_size=batch_size, collate_fn=africa_collate,
                        num_workers=workers, pin_memory=True, generator=torch.Generator().manual_seed(seed))
    iterator = iter(loader)
    updates = 0
    skips = 0

    def update(raw):
        nonlocal updates, skips
        batch = move_batch(raw, device)
        if not (batch["label"] != IGNORE_INDEX).any():
            raise ValueError("Selected batch has no labeled pixels")
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=amp):
            logits = model(batch)["logits"]
            loss = criterion(logits.float(), batch["label"])
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = nn.utils.clip_grad_norm_(model.parameters(), config.get("clip_norm") or float("inf"))
        previous = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < previous:
            skips += 1
        elif not torch.isfinite(norm):
            raise FloatingPointError("Non-finite gradient norm")
        else:
            updates += 1
            for group in optimizer.param_groups:
                group["lr"] = config["lr"] * min(1, (updates + 1) / warmup)
        return loss.detach().item()

    result["phase"] = "warmup"
    update(next(iterator))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    result["phase"] = "timed"
    start = time.perf_counter()
    initial_updates = updates
    for _ in range(math.ceil(len(selected) / batch_size)):
        loss = update(next(iterator))
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    result.update(peak())
    result.update(seconds=round(seconds, 3), samples_per_second=round(len(selected) / seconds, 3),
                  amp_skips=skips, timed_updates=updates - initial_updates, last_loss=loss)
    del iterator, loader
    if updates == initial_updates:
        raise FloatingPointError("No successful optimizer steps during the timed interval")
    if stress:
        result["phase"] = "stress"
        raw = africa_collate([dataset[i] for i in longest[:batch_size]])
        result["stress_ids"] = raw["id"]
        torch.cuda.reset_peak_memory_stats()
        before = updates
        result["stress_loss"] = update(raw)
        torch.cuda.synchronize()
        result.update(peak("stress_"))
        result["stress_update"] = updates > before
        result["amp_skips"] = skips
        if updates == before:
            raise FloatingPointError("AMP skipped the long-sequence update")
    result.update(phase="complete", status="ok")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stats", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cases", default="4:8:1,4:32:0,8:32:0,8:64:1")
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--skip-stress", action="store_true")
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required")
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if args.workers is not None:
        config["num_workers"] = args.workers
    stats = json.loads(args.stats.read_text(encoding="utf-8-sig"))
    if stats.get("split", "train") != "train" or stats.get("region", config["region"]) != config["region"]:
        raise ValueError("Statistics must describe the training split of the selected region")
    dataset = AfricaCropDataset(args.data_root, config["region"], "train", stats)
    config["num_classes"] = dataset.num_classes
    if not 1 <= args.samples <= len(dataset):
        parser.error("--samples must lie within the training split")
    selected, longest, span = choose_tiles(dataset, args.samples, config.get("seed", 1), config["model_type"])
    report = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
              "gpu_total_mib": round(torch.cuda.get_device_properties(0).total_memory / 2**20),
              "config": config, "sample_count": len(selected), "training_frame_range": span,
              "timed_ids": [dataset.ids[index] for index in selected], "cases": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for spec in args.cases.split(","):
        batch, chunk, checkpoint = map(int, spec.split(":"))
        if not 1 <= batch <= len(selected) or chunk < 1 or checkpoint not in (0, 1):
            parser.error(f"Invalid batch:chunk:checkpoint case {spec}")
        settings = dict(batch_size=batch, frame_chunk_size=chunk, checkpoint_spatial=bool(checkpoint))
        result = dict(settings, case=spec, phase="setup")
        print(f"Starting {spec}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            run_case({**config, **settings}, dataset, selected, longest, result, not args.skip_stress)
        except (torch.cuda.OutOfMemoryError, FloatingPointError) as exc:
            result.update(peak("stress_" if result["phase"] == "stress" else ""))
            result.update(status="oom" if isinstance(exc, torch.cuda.OutOfMemoryError) else "nonfinite",
                          error=str(exc)[:500])
        report["cases"].append(result)
        temp = args.out.with_suffix(args.out.suffix + ".tmp")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(args.out)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
