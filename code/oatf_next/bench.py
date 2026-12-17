"""CUDA training throughput probe for a real train split. Does not save a model.

Run from oatf_next. For a concurrent test give two DIFFERENT methods the same
fresh --barrier directory and distinct --out files. Use --duration to make
their timed intervals similar. Each process keeps computing until both finish.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path.cwd()))


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("ghana", "sickle"), default="sickle")
    p.add_argument("--method", choices=("v21", "utae_segmask", "rsff", "maestro", "anysat"), required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="A new JSON file outside training directories")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--duration", type=float, default=0, help="Minimum timed seconds in addition to the step minimum")
    p.add_argument("--barrier", type=Path, help="Fresh directory shared only by this pair")
    p.add_argument("--timeout", type=float, default=240, help="Maximum time waiting for peer in seconds")
    p.add_argument("--max-reserved-mib", type=int, help="Optional PyTorch allocator cap, excluding driver overhead")
    if not Path("train.py").is_file():
        p.error("Start from the oatf_next project directory")
    a = p.parse_args()
    if min(a.steps, a.batch_size) < 1 or min(a.warmup, a.workers) < 0:
        p.error("Invalid step, batch, worker or warmup count")
    if not math.isfinite(a.duration) or a.duration < 0 or not math.isfinite(a.timeout) or a.timeout <= 0:
        p.error("Invalid duration or barrier timeout")
    if a.max_reserved_mib is not None and a.max_reserved_mib <= 0:
        p.error("--max-reserved-mib must be positive")
    if a.out.exists():
        p.error("Use a new output JSON path")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.barrier:
        a.barrier.mkdir(parents=True, exist_ok=True)
        # Exclusive claim prevents two workers with the same method or a stale run.
        (a.barrier / (a.method + ".claim")).touch(exist_ok=False)
    return a


def publish(path, payload):
    tmp = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
    with tmp.open("x", encoding="utf8") as f:
        json.dump(payload, f, allow_nan=False, indent=2)
    os.replace(tmp, path)


def check_peer(a, since):
    if list(a.barrier.glob("*.failed")):
        raise RuntimeError("A paired worker failed")
    if time.monotonic() - since > a.timeout:
        raise TimeoutError("Timed out waiting for benchmark peer")


def pair(a):
    if a.barrier is None:
        return None
    stamp = time.monotonic()
    publish(a.barrier / (a.method + ".ready"), dict(at=stamp, pid=os.getpid(), dataset=a.dataset))
    while True:
        check_peer(a, stamp)
        ready = list(a.barrier.glob("*.ready"))
        if len(ready) > 2:
            raise ValueError("Expected exactly two workers")
        if len(ready) == 2:
            path = next(p for p in ready if p.stem != a.method)
            state = json.loads(path.read_bytes())
            if abs(state["at"] - stamp) > a.timeout or (a.barrier / (path.stem + ".done")).exists():
                raise ValueError("Stale peer, use a fresh --barrier directory")
            target = max(stamp, state["at"]) + 0.35
            time.sleep(max(0, target - time.monotonic()))
            return path.stem
        time.sleep(0.025)


def run(a):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from train import EpochSampler, get_data, build, objective, move_batch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if a.max_reserved_mib:
        total_bytes = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., a.max_reserved_mib * 2**20 / total_bytes), 0)
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    device = torch.device("cuda")
    sets, spec, collate, _, _ = get_data(a.dataset, a.data_root)
    dataset = sets["train"]
    sampler = EpochSampler(dataset, 1)
    loader = DataLoader(dataset, batch_size=a.batch_size, sampler=sampler, num_workers=a.workers,
                        persistent_workers=a.workers > 0, pin_memory=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(1))
    total = len(loader) * 60
    warm = min(500, max(1, total // 10))

    def scale(step):
        if step < warm:
            return (step + 1) / warm
        return .5 * (1 + math.cos(math.pi * min(1., (step - warm) / max(1, total - warm))))

    lr = {"v21": 5e-4, "maestro": 1e-4, "anysat": 1e-4}.get(a.method, 1e-3)
    model = build(a.method, spec["channels"], spec["classes"], spec["window"], spec["side"], chunk=32)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, scale)
    scaler = torch.amp.GradScaler("cuda", init_scale=256.)
    weights = torch.tensor(spec["class_counts"], device=device, dtype=torch.float32)
    if len(weights) != spec["classes"] or not (weights > 0).all():
        raise ValueError("Invalid training class counts")
    weights = weights.rsqrt()
    weights /= weights.mean()
    epoch, stream = 1, iter(loader)

    def step():
        nonlocal epoch, stream
        try:
            batch = next(stream)
        except StopIteration:
            epoch += 1
            sampler.set_epoch(epoch, 0)
            stream = iter(loader)
            batch = next(stream)
        ids = batch["id"]
        pixels = int((batch["label"] != 255).sum())
        if pixels == 0:
            raise ValueError(f"Empty label batch {ids}")
        batch = move_batch(batch, device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda"):
            pred = model(batch)
            loss = objective(pred, batch["label"], weights, a.method)
        if not (torch.isfinite(loss) & torch.isfinite(pred["logits"]).all()):
            raise FloatingPointError(f"Nonfinite predictions or loss {ids}")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        updated = scaler.get_scale() >= before
        if updated:
            if not torch.isfinite(norm):
                raise FloatingPointError(f"Nonfinite applied gradient {ids}")
            sched.step()
        return float(loss.detach()), int(updated), ids, pixels

    warm_updates = sum(step()[1] for _ in range(a.warmup))
    torch.cuda.synchronize()
    warm_peak = torch.cuda.max_memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    peer = pair(a)
    start_unix, start = time.time(), time.monotonic()
    measured = []
    while len(measured) < a.steps or time.monotonic() - start < a.duration:
        measured.append(step())
    torch.cuda.synchronize()
    end, end_unix = time.monotonic(), time.time()
    elapsed = end - start
    updates = sum(row[1] for row in measured)
    samples = sum(len(row[2]) for row in measured)
    steps = len(measured)
    extra = 0
    if peer:
        publish(a.barrier / (a.method + ".done"), dict(at=end))
        while not (a.barrier / (peer + ".done")).is_file():
            check_peer(a, end)
            step()
            extra += 1
        torch.cuda.synchronize()
    report = dict(dataset=a.dataset, method=a.method, peer=peer, formal=False, amp=True, seed=1,
                  device=torch.cuda.get_device_name(0), torch=str(torch.__version__), lr=lr,
                  split_sha256=spec["split_sha256"], stats_sha256=spec["stats_sha256"],
                  workers=a.workers, batch_size=a.batch_size, warmup=a.warmup, warmup_updates=warm_updates,
                  steps=steps, updates=updates, skipped_updates=steps - updates, all_updated=updates == steps,
                  samples=samples, valid_pixels=sum(row[3] for row in measured), elapsed=elapsed, seconds=elapsed,
                  start_unix=start_unix, end_unix=end_unix, start_monotonic=start, end_monotonic=end,
                  samples_per_second=samples / elapsed, steps_per_second=steps / elapsed,
                  updates_per_second=updates / elapsed, seconds_per_step=elapsed / steps,
                  peak_MiB=math.ceil(torch.cuda.max_memory_allocated() / 2**20),
                  reserved_MiB=math.ceil(max(warm_peak, torch.cuda.max_memory_reserved()) / 2**20),
                  allocator_cap_MiB=a.max_reserved_mib, extra_steps_for_overlap=extra,
                  losses=[row[0] for row in measured], ids=[row[2] for row in measured])
    if a.dataset == "sickle" and not a.barrier and a.steps == 2 and a.duration == 0:
        from train import evaluate
        opt.zero_grad(set_to_none=True)
        subsets, _, val_collate, subset_ids, _ = get_data(a.dataset, a.data_root, smoke=8)
        validation = DataLoader(subsets['val'], batch_size=a.batch_size, collate_fn=val_collate)
        metrics = evaluate(model, validation, device, spec, True)
        assert metrics['samples']==len(subset_ids['val']) and min(map(sum,metrics['confusion_matrix']))>0
        report.update(validation=metrics, validation_ids=subset_ids['val'])
    publish(a.out, report)
    print(json.dumps({k: v for k, v in report.items() if k not in {"ids", "losses"}}), flush=True)
    if not updates:
        raise ValueError("No valid optimizer updates")


if __name__ == "__main__":
    args = options()
    try:
        run(args)
    except BaseException as exc:
        if args.barrier is not None:
            publish(args.barrier / (args.method + ".failed"), dict(error=type(exc).__name__))
        raise
