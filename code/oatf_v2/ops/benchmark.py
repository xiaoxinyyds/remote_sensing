"""Run a non-formal, paired PASTIS-R benchmark without touching formal runs."""
import argparse
import gc
from importlib import import_module
from itertools import islice
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter

import numpy as np
import torch

MIB = 1024**2


def gpu_free_mib():
    content = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True, timeout=5,
    )
    return int(content.splitlines()[0])


def make_optimizer(model, train):
    return torch.optim.Adam(model.parameters(), lr=train["lr"], betas=tuple(train["betas"]),
                            eps=train["epsilon"], weight_decay=train["weight_decay"])


def frame_counts(batch):
    return {name: int(batch[f"mask_{name}"].sum()) for name in ("s2", "s1a", "s1d")}


def prepare(loader, count):
    batches = list(islice(loader, count))
    if len(batches) != count or any(tuple(batch["label"].shape) != (4, 128, 128) for batch in batches):
        raise ValueError("This benchmark requires batch 4 at native 128 by 128.")
    return batches


def timed_epoch(model, batches, epoch, optimizer=None, scaler=None):
    durations = []
    torch.cuda.synchronize()
    previous = perf_counter()

    def step_finished(_):
        nonlocal previous
        torch.cuda.synchronize()
        now = perf_counter()
        durations.append(now - previous)
        previous = now

    result = epoch(model, batches, device="cuda", optimizer=optimizer, scaler=scaler,
                   amp=True, progress_callback=step_finished)
    return {"batch_seconds": durations, "median_seconds": statistics.median(durations),
            "mean_seconds": statistics.mean(durations), "samples": result["sample_count"],
            "valid_pixels": result["valid_pixels"], "patch_ids": result["patch_ids"],
            "optimizer_steps": result["optimizer_steps"], "loss": result["loss"]}


def run_case(config, train_batches, val_batches, use_model, epoch, move, seed, probe_ref):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    low_free = [gpu_free_mib()]
    stop = Event()
    def sample_gpu():
        while not stop.wait(0.30):
            try:
                low_free[0] = min(low_free[0], gpu_free_mib())
            except (OSError, subprocess.SubprocessError, ValueError):
                return
    monitor = Thread(target=sample_gpu, daemon=True)
    monitor.start()
    module = None
    op = None
    outcome = {}
    try:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        module = use_model(config).cuda()
        if config["adapter"] == "maestro":
            module.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                sample = move(val_batches[0], "cuda")
                logits = module(sample)["logits"].float().cpu()
                if probe_ref is None:
                    probe_ref = logits
                outcome["initial_logit_max_abs_diff"] = float((logits - probe_ref).abs().max())
                outcome["initial_pixel_agreement_pct"] = float(
                    (logits.argmax(1) == probe_ref.argmax(1)).float().mean() * 100)
                del sample, logits
        op = make_optimizer(module, config["training"])
        scaler = torch.amp.GradScaler("cuda")
        outcome["warmup"] = timed_epoch(module, train_batches[:1], epoch, op, scaler)
        outcome["train"] = timed_epoch(module, train_batches[1:], epoch, op, scaler)
        outcome["validation"] = timed_epoch(module, val_batches, epoch)
        outcome["status"] = "pass" if outcome["train"]["optimizer_steps"] == len(train_batches)-1 else "skipped_updates"
    except torch.cuda.OutOfMemoryError as error:
        outcome.update(status="oom_guard", detail=str(error).splitlines()[0][:550])
    finally:
        stop.set()
        monitor.join(timeout=6)
        outcome.update(peak_allocated_mib=round(torch.cuda.max_memory_allocated()/MIB, 1),
                       peak_reserved_mib=round(torch.cuda.max_memory_reserved()/MIB, 1),
                       min_board_free_mib=low_free[0])
        del module, op
        gc.collect()
        torch.cuda.empty_cache()
    return outcome, probe_ref


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--method", choices=["maestro", "utae_segmask", "ours"], required=True)
    parser.add_argument("--tiles", type=int, nargs="+", default=[1])
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--val-steps", type=int, default=2)
    parser.add_argument("--reserve-mib", type=int, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.project), str(args.project / "src")]
    from oatf.nextstage.data import build_loader
    from oatf.nextstage.engine import move_to_device, run_epoch

    config = json.loads((args.project / "configs" / (args.method + ".json")).read_text(encoding="utf-8"))
    build_model = import_module(f"v2_models.{args.method}").build_model
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or config["training"]["batch_size"] != 4:
        raise RuntimeError("CUDA and batch 4 are required.")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    free, total = torch.cuda.mem_get_info()
    free_mib = min(free // MIB, gpu_free_mib())
    budget_mib = free_mib - args.reserve_mib - 512
    if budget_mib <= 0:
        raise RuntimeError(f"Insufficient allocator headroom with {free_mib} MiB free.")
    torch.cuda.set_per_process_memory_fraction(budget_mib*MIB/total)
    train = prepare(build_loader(config, args.data_root, args.fold, "train", num_workers=0), args.steps+1)
    val = prepare(build_loader(config, args.data_root, args.fold, "val", num_workers=0), args.val_steps)
    print(json.dumps({"gpu":torch.cuda.get_device_name(), "torch":torch.__version__, "method":args.method,
                      "fold":args.fold, "batch_size":4, "shape":[128,128], "amp":True,
                      "board_free_at_start_mib":free_mib, "allocator_budget_mib":budget_mib,
                      "reserve_mib":args.reserve_mib, "train_frames":[frame_counts(b) for b in train],
                      "val_frames":[frame_counts(b) for b in val]}), flush=True)
    reference = None
    for tiles in args.tiles:
        if args.method == "maestro":
            config["model"]["tile_batch"] = tiles
        result, reference = run_case(config, train, val, build_model, run_epoch, move_to_device,
                                     config["training"]["seed"], reference)
        print(json.dumps({"method":args.method, "tile_batch":tiles if args.method=="maestro" else None,
                          **result}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
