"""Train and evaluate a single Ghana or SICKLE model. Smoke runs never touch test."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from adapters import METHODS, build
from ghana_baseline.state import EpochSampler, move_batch, write_json, _rng_state, _restore_rng, _snapshot
from protocol import ROOT, get_data, evaluate, sha


def settings():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["ghana","sickle"], required=True)
    p.add_argument("--method", choices=(*METHODS, "late_fusion"), required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--min-epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--keep", type=int, default=3, help="Recent epoch snapshots, in addition to best and last")
    p.add_argument("--step-save", type=int, default=100)
    p.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--resume", action="store_true", help="Resume the same run if last.pt exists")
    p.add_argument("--smoke", action="store_true", help="Two training batches and a small validation split")
    a = p.parse_args()
    if min(a.epochs,a.min_epochs,a.patience,a.batch_size,a.chunk,a.keep,a.step_save) < 1 or a.workers < 0:
        p.error("Positive schedule, batch and checkpoint intervals required")
    if not a.smoke and a.min_epochs > a.epochs:
        p.error("--min-epochs cannot exceed --epochs")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("No CUDA GPU. Use --device cpu for local checks.")
    if a.seed < 0 or a.seed >= 2**32:
        p.error("Invalid seed")
    return a


def model_fingerprint():
    files = [ROOT/"train.py", ROOT/"protocol.py"]
    for directory in ["adapters","core","ghana_baseline","vendor","sickle"]:
        files.extend(sorted((ROOT/directory).rglob("*.py"), key=lambda f: f.relative_to(ROOT).parts))
    return hashlib.sha256("".join(f.relative_to(ROOT).as_posix()+":"+sha(f) for f in files).encode()).hexdigest()


def objective(output, y, weights, method):
    if method == "utae_segmask":
        return output["training_loss"]
    logits = output["logits"].float()
    loss = F.cross_entropy(logits, y, weight=weights, ignore_index=255)
    if method == "v21":
        valid = y != 255
        hot = F.one_hot(y.masked_fill(~valid,0), logits.size(1)).movedim(-1,1) * valid[:,None]
        prob = logits.softmax(1) * valid[:,None]
        dims = (0,2,3)
        mass = hot.sum(dims)
        dice = (2*(prob*hot).sum(dims)+1e-6) / (prob.sum(dims)+mass+1e-6)
        loss = loss + 0.5 * (1-dice[mass>0].mean())
    return loss


def run(a):
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    amp = not a.fp32 and device.type == "cuda"
    sets, spec, collate, ids, stats = get_data(a.dataset, a.data_root, 2*a.batch_size if a.smoke else 0)
    lr = {"v21": 5e-4, "maestro": 1e-4, "anysat": 1e-4}.get(a.method, 1e-3)
    config = dict(dataset=a.dataset, method=a.method, seed=a.seed, smoke=a.smoke,
                  epochs=1 if a.smoke else a.epochs, batch_size=a.batch_size, chunk=a.chunk, amp=amp,
                  min_epochs=a.min_epochs, patience=a.patience, lr=lr, weight_decay=1e-4,
                  protocol=spec, code_sha256=model_fingerprint(), optimizer="AdamW",
                  loss={"utae_segmask":"MaskFormer + auxiliary CE", "v21":"weighted CE + 0.5 Dice"}.get(a.method,"weighted CE"))
    if a.method == "rsff" and a.dataset == "ghana":
        config["precision_policy"] = "fp32_qk_topk_softmax_v1"
    if a.dataset == "sickle" and a.method == "utae_segmask":
        config["loss"] = "MaskFormer full valid-pixel BCE/Dice + auxiliary CE"
    if a.dataset == "sickle" and a.method == "rsff":
        config["precision_policy"] = "fp32_qk_topk_softmax_v1"
    run_dir = a.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    def log(msg):
        print(msg, flush=True)
        with (run_dir/"train.log").open("a", encoding="utf-8") as f:
            print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, file=f)
    last, best = run_dir/"last.pt", run_dir/"best.pt"
    config_path = run_dir/"config.json"
    target = spec["target"]
    split = "test" if "test" in sets else "val"
    result = run_dir/("smoke.json" if a.smoke else "test_results.json" if split=="test" else "validation_results.json")
    if config_path.exists():
        if not a.resume or json.loads(config_path.read_bytes()) != config:
            raise ValueError("Existing run or different data/model/schedule. Use --resume for a matching run.")
        if result.exists():
            report = json.loads(result.read_bytes())
            if not report["complete"] or report["best_sha256"] != sha(best):
                raise ValueError("Final report does not match best.pt")
            print("Completed and verified",result,flush=True)
            return
    elif any(run_dir.iterdir()):
        raise FileExistsError("Use an empty run directory")
    write_json(config_path, config)
    write_json(run_dir/"split_ids.json", ids)
    write_json(run_dir/"train_stats.json", stats)
    sampler = EpochSampler(sets["train"], a.seed)
    def loader(key, index):
        return DataLoader(sets[key], batch_size=a.batch_size,
            sampler=sampler if key=="train" else None, num_workers=a.workers, drop_last=False,
            collate_fn=collate, persistent_workers=a.workers>0 and key!="test",
            pin_memory=device.type=="cuda", generator=torch.Generator().manual_seed(a.seed+index))
    train, val = loader("train",0), loader("val",1)
    steps = len(train)
    epochs = config["epochs"]
    total = steps*epochs
    warmup = min(500, max(1,total//10))
    def scale(step):
        if step < warmup:
            return (step+1)/warmup
        return float(0.5*(1+np.cos(np.pi*min(1.,(step-warmup)/max(1,total-warmup)))))
    model = build(a.method, spec["channels"], spec["classes"], spec["window"], spec["side"], chunk=a.chunk).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=config["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt,scale)
    scaler = torch.amp.GradScaler(device.type, enabled=amp, init_scale=256.)
    weights = torch.tensor(spec["class_counts"],dtype=torch.float32,device=device)
    if len(weights)!=spec["classes"] or (weights<=0).any():
        raise ValueError("Missing training classes")
    weights = weights.rsqrt()
    weights /= weights.mean()
    history, cursor, champion, stop = [], {}, dict(epoch=0, score=-1.), None
    def save():
        data = dict(config=config, model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                    scaler=scaler.state_dict(), rng=_rng_state(device), epochs_done=len(history), history=history,
                    cursor=cursor, best=champion, stop=stop)
        tmp = last.with_suffix(".pt.tmp")
        torch.save(data,tmp)
        os.replace(tmp,last)
    def publish():
        epoch = len(history)
        if epoch == champion["epoch"]:
            # last is always atomically replaced, never modified in place.
            # Hard-link immutable snapshots where possible to keep peak disk usage bounded.
            if not best.exists() or not os.path.samefile(last, best):
                alias = best.with_suffix(".pt.link")
                try:
                    alias.unlink(missing_ok=True)
                    os.link(last, alias)
                    os.replace(alias, best)
                except OSError:
                    alias.unlink(missing_ok=True)
                    _snapshot(last, best)
        dated = run_dir/f"ckpt_epoch_{epoch:04d}.pt"
        if not dated.exists():
            try:
                os.link(last,dated)
            except OSError:
                _snapshot(last,dated)
        for stale in sorted(run_dir.glob("ckpt_epoch_*.pt"))[:-a.keep]:
            stale.unlink()
        write_json(run_dir/"history.json",dict(history=history,best=champion,monitor=target,stop=stop))
    if a.resume and last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=False)
        if state["config"] != config:
            raise ValueError("Wrong checkpoint")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, cursor, champion, stop = (state[k] for k in ("history","cursor","best","stop"))
        _restore_rng(state["rng"],device)
        del state
        if history and not cursor:
            publish()
        log(f"Resumed at epoch {len(history)+1}, samples {cursor.get('samples',0)}")
    elif best.exists() or (run_dir/"history.json").exists():
        raise ValueError("Missing last.pt in a nonempty training run")
    log(f"{a.method} {a.dataset} seed={a.seed} monitor={target} amp={amp} smoke={a.smoke} steps={steps}")
    while len(history)<epochs and not stop:
        epoch = len(history)+1
        sampler.set_epoch(epoch,cursor.get("samples",0))
        started = time.monotonic()
        previous = cursor.get("seconds",0.)
        model.train()
        for batch in train:
            n = len(batch["id"])
            pixels = int((batch["label"] != 255).sum())
            if pixels:
                batch = move_batch(batch,device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type,enabled=amp):
                    pred = model(batch)
                    loss = objective(pred,batch["label"],weights,a.method)
                if a.method == "rsff" and not torch.isfinite(pred["logits"]).all():
                    raise FloatingPointError(f"Non-finite training logits for {batch['id']}")
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss for {batch['id']}")
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=not amp)
                before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= before:
                    sched.step()
                    cursor["updates"] = cursor.get("updates",0)+1
                cursor["sum"] = cursor.get("sum",0.)+float(loss.detach())*pixels
                cursor["pixels"] = cursor.get("pixels",0)+pixels
                del pred, loss
            cursor["samples"] = cursor.get("samples",0)+n
            cursor["step"] = step = cursor.get("step",0)+1
            cursor["seconds"] = previous + time.monotonic()-started
            if step%a.step_save==0 or (epoch==1 and step==10):
                save()
            if step%25==0 or step in (1,steps):
                log(f"[train] epoch={epoch} step={step}/{steps} elapsed={cursor['seconds']:.2f}s")
        if not cursor.get("updates") or cursor["samples"]!=len(sets["train"]):
            raise ValueError("No valid optimizer step or incomplete epoch. Try --fp32 if AMP overflowed.")
        if a.method == "rsff" and a.dataset in ("ghana", "sickle"):
            # A failed validation can be retried without training the last batches again.
            save()
        metrics = evaluate(model,val,device,spec,amp)
        if not a.smoke and a.dataset=="sickle":
            counts = [sum(row) for row in metrics["confusion_matrix"]]
            if counts != stats["pixel_counts"]["val"] or metrics["samples"] != stats["split_counts"]["val"]:
                raise ValueError("SICKLE validation coverage does not match the checked manifest")
        if not a.smoke and a.dataset=="ghana" and metrics["valid_pixels"]!=56671:
            raise ValueError("Unexpected Ghana validation coverage")
        score = metrics[target]
        if score > champion["score"]:
            champion = dict(epoch=epoch,score=score)
        stale = epoch-champion["epoch"]
        history.append(dict(epoch=epoch, train_loss=cursor["sum"]/cursor["pixels"],
            updates=cursor["updates"],lr=opt.param_groups[0]["lr"], score=score,
            validation=metrics,seconds=round(previous+time.monotonic()-started,3)))
        if epoch>=a.min_epochs and stale>=a.patience:
            stop = "early_stopping"
        elif epoch>=epochs:
            stop = "max_epochs"
        cursor = {}
        save()
        publish()
        log(f"[val] epoch={epoch} {target}={score:.4%} best={champion['epoch']} stale={stale}")
    ckpt = torch.load(best,map_location="cpu",weights_only=False)
    if ckpt["config"] != config or ckpt["epochs_done"] != champion["epoch"]:
        raise ValueError("Wrong validation winner")
    model.load_state_dict(ckpt["model"])
    del ckpt
    # Do not score test when only train/val labels are available.
    metrics = evaluate(model,loader("test",2),device,spec,amp) if split=="test" else history[champion["epoch"]-1]["validation"]
    if split=="test" and a.dataset=="ghana" and metrics["valid_pixels"]!=59256:
        raise ValueError("Unexpected Ghana test coverage")
    write_json(result,dict(complete=True, formal=not a.smoke, evaluation_split=split, config=config,
               best=champion, best_sha256=sha(best), stop=stop, epochs=len(history), metrics=metrics,
               device=torch.cuda.get_device_name() if device.type=="cuda" else "cpu", torch=str(torch.__version__)))
    log(f"[{split}] {target}={metrics[target]:.4%} {result.name}")


if __name__ == "__main__":
    run(settings())
