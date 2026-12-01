"""Manual-loop MAESTRO smoke: 10 train + 6 val batches, no run_epoch wrapper."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import torch


PROJECT = Path(r"D:/Codex/workspaces/oatf_maestro_lr_fix_20261130/repro_new/project_earlystop")
DATA = Path(r"E:/remote_sensing/datasets/PASTIS-R")
CONFIG_PATH = PROJECT / "configs" / "maestro_lr1e4.json"
FOLD = 2
TRAIN_BATCHES = 10
VAL_BATCHES = 6

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "src"))

from v2_models.maestro import build_model
from oatf.nextstage.data import build_loader
from oatf.nextstage.engine import move_to_device


def smi_free():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", "0"],
        capture_output=True, text=True, check=True, timeout=10,
    ).stdout.strip()
    return int(out.splitlines()[0].strip())


def main():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    tcfg = config["training"]
    torch.manual_seed(tcfg["seed"])

    model = build_model(config).cuda()
    nparams = sum(p.numel() for p in model.parameters())
    print(f"model params {nparams}", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=tcfg["lr"], betas=tcfg["betas"],
                                 eps=tcfg["epsilon"], weight_decay=tcfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)

    loader = build_loader(config, DATA, FOLD, "train", num_workers=0)
    it = iter(loader)
    print("train loader ready", flush=True)

    model.train()
    torch.cuda.reset_peak_memory_stats()
    train_times = []
    losses = []
    t_start = time.monotonic()
    for i in range(TRAIN_BATCHES):
        t0 = time.monotonic()
        batch = move_to_device(next(it), "cuda:0")
        target = batch["label"]
        count = int((target != -100).sum())
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(batch)
            logits = out["logits"]
            loss = torch.nn.functional.cross_entropy(logits, target, ignore_index=-100, reduction="sum") / count
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach()))
        torch.cuda.synchronize()
        dt = time.monotonic() - t0
        train_times.append(dt)
        print(f"  train batch {i+1}: {dt:.2f}s loss={losses[-1]:.4f} smi_free={smi_free()} MiB", flush=True)
        del out, logits, loss, batch
    train_wall = time.monotonic() - t_start
    train_peak_alloc = torch.cuda.max_memory_allocated() / 1024 ** 2
    train_peak_resv = torch.cuda.max_memory_reserved() / 1024 ** 2
    train_bps = TRAIN_BATCHES / train_wall
    print(f"train: {TRAIN_BATCHES} batches / {train_wall:.2f}s = {train_bps:.3f} batch/s "
          f"peak_alloc {train_peak_alloc:.0f} resv {train_peak_resv:.0f}", flush=True)

    val_loader = build_loader(config, DATA, FOLD, "val", scenario="none", num_workers=0)
    vit = iter(val_loader)
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    val_times = []
    t_start = time.monotonic()
    with torch.no_grad():
        for i in range(VAL_BATCHES):
            t0 = time.monotonic()
            batch = move_to_device(next(vit), "cuda:0")
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(batch)
            torch.cuda.synchronize()
            dt = time.monotonic() - t0
            val_times.append(dt)
            print(f"  val batch {i+1}: {dt:.2f}s smi_free={smi_free()} MiB", flush=True)
            del out, batch
    val_wall = time.monotonic() - t_start
    val_peak_alloc = torch.cuda.max_memory_allocated() / 1024 ** 2
    val_peak_resv = torch.cuda.max_memory_reserved() / 1024 ** 2
    val_bps = VAL_BATCHES / val_wall

    out = {
        "status": "ok",
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "model": "maestro_lr1e4",
        "fold": FOLD,
        "batch_size": tcfg["batch_size"],
        "nparams": nparams,
        "train": {
            "batches": TRAIN_BATCHES, "wall_seconds": train_wall, "batches_per_second": train_bps,
            "batch_seconds": train_times, "peak_allocated_mib": train_peak_alloc,
            "peak_reserved_mib": train_peak_resv, "losses": losses,
        },
        "val": {
            "batches": VAL_BATCHES, "wall_seconds": val_wall, "batches_per_second": val_bps,
            "batch_seconds": val_times, "peak_allocated_mib": val_peak_alloc,
            "peak_reserved_mib": val_peak_resv,
        },
    }
    Path(r"D:/Codex/workspaces/oatf_dual_gpu_20261201/outputs/local_maestro_smoke.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
