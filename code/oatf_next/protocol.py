"""Fixed-split data and scoring. All scores here are fractions in [0, 1]."""
from datetime import date
from pathlib import Path
from functools import partial
import json
import hashlib
import numpy as np
import torch
from torch.utils.data import Subset

from ghana_baseline.collate import africa_collate
from ghana_baseline.constants import TRAIN_LABEL_HIST
from ghana_baseline.dataset import AfricaCropDataset
from ghana_baseline.metrics import confusion_update, metrics_from_confusion
from ghana_baseline.state import move_batch
from sickle.dataset import SickleDataset, sickle_collate

ROOT = Path(__file__).resolve().parent
GHANA = ROOT / "protocol/ghana"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ghana_collate(samples):
    batch = africa_collate(samples)
    for m in ("s1", "s2"):
        dates, valid = batch["dates_"+m], batch["mask_"+m]
        days = (dates - date(2016, 1, 1).toordinal()).masked_fill(~valid, 0)
        if days.min() < 0 or days.max() > 365:
            raise ValueError("Ghana v1.0 expects acquisitions in calendar year 2016")
        batch["dates_"+m] = days
    del batch["raw_label"]
    return batch


def get_data(task, root, smoke=0):
    root = Path(root)
    if task == "ghana":
        meta = json.loads((GHANA / "data_check.json").read_bytes())
        stats = json.loads((GHANA / "train_stats.json").read_bytes())
        csv_path = root / "ghana/list_eval_partition.csv"
        if sha(csv_path) != meta["split_sha256"] or stats["num_grids"] != 2260:
            raise ValueError("Ghana split mismatch. Use the same Ghana v1.0 files as the frozen baseline.")
        sets = {s: AfricaCropDataset(root, "ghana", s, stats) for s in ("train", "val", "test")}
        if list(map(len, sets.values())) != meta["grids"]:
            raise ValueError("Ghana split counts differ from the published protocol")
        counts = [TRAIN_LABEL_HIST["ghana"][i] for i in range(1, 5)]
        spec = dict(channels={"s1":3,"s2":10}, classes=4, window=[0,365], side=64,
                    split_sha256=meta["split_sha256"], stats_sha256=sha(GHANA/"train_stats.json"),
                    class_counts=counts, target="miou", source_kind="official")
        collate = ghana_collate
    else:
        tr = SickleDataset(root, "train")
        stats = tr.stats
        if not smoke and (stats.get("synthetic", True) or stats.get("source_kind") != "official"):
            raise ValueError("Toy/synthetic SICKLE data are permitted only for --smoke")
        sets = {s: tr if s == "train" else SickleDataset(root, s) for s in tr.splits}
        spec = dict(channels=tr.channels, classes=2, window=list(tr.time_window), side=32,
                    split_sha256=stats["split_sha256"], stats_sha256=sha(root/"manifest.json"),
                    class_counts=stats["class_counts"], target="paddy_iou", source_kind=stats["source_kind"])
        collate = sickle_collate
    ids = {s: list(d.ids) for s,d in sets.items()}
    all_ids = [i for part in ids.values() for i in part]
    if len(all_ids) != len(set(all_ids)) or any(not part for part in ids.values()):
        raise ValueError("Duplicate or empty split")
    spec["counts"] = {s:len(d) for s,d in sets.items()}
    if smoke:
        selected = {}
        for s, dataset in sets.items():
            if s == "test":
                continue
            n = min(smoke, len(dataset))
            indices = list(range(n))
            if task == "sickle" and n >= 2:
                # IDs are grouped by plot. First-N can contain no rice at all.
                # Only short diagnostics use this class-coverage selection.
                witnesses = {}
                for i in range(len(dataset)):
                    labels = dataset.read_arrays(i)["label"]
                    for cls in (0,1):
                        if (labels == cls).any():
                            witnesses.setdefault(cls, i)
                    if len(witnesses) == 2:
                        break
                if len(witnesses) != 2:
                    raise ValueError(f"Cannot build a two-class SICKLE smoke split {s}")
                spread = np.linspace(0, len(dataset)-1, n, dtype=int).tolist()
                indices = list(dict.fromkeys([*witnesses.values(), *spread, *indices]))[:n]
            selected[s] = Subset(dataset, indices)
            ids[s] = [ids[s][i] for i in indices]
        sets = selected
        ids = {key: ids[key] for key in selected}
    return sets, spec, collate, ids, stats


@torch.no_grad()
def evaluate(model, loader, device, spec, amp):
    model.eval()
    n = spec["classes"]
    matrix = np.zeros((n,n), np.int64)
    ids = []
    for batch in loader:
        ids.extend(batch["id"])
        batch = move_batch(batch, device)
        with torch.autocast(device.type, enabled=amp):
            logits = model(batch)["logits"]
        if not torch.isfinite(logits).all():
            # Retry the same full batch once in fp32. Never drop a chip or label.
            from adapters.rsff_dual import RSFFAdapted
            if amp and isinstance(model, RSFFAdapted):
                print(f"[eval] FP32 retry for {batch['id']}", flush=True)
                with torch.autocast(device.type, enabled=False):
                    logits = model(batch)["logits"]
            if not torch.isfinite(logits).all():
                raise ValueError(f"Non-finite predictions for {batch['id']}")
        confusion_update(matrix, batch["label"].cpu().numpy(), logits.argmax(1).cpu().numpy())
    if len(ids) != len(loader.dataset) or len(set(ids)) != len(ids) or not matrix.sum():
        raise ValueError("Invalid evaluation coverage")
    if hasattr(loader.dataset, "ids") and any(a != b for a,b in zip(
            ids, (["ghana_"+s for s in loader.dataset.ids] if n==4 else loader.dataset.ids))):
        raise ValueError("Evaluation order/ID mismatch")
    metrics = metrics_from_confusion(matrix)
    metrics.update(confusion_matrix=matrix.tolist(), samples=len(ids))
    if n == 2:
        metrics["paddy_iou"] = metrics["per_class"][1]["iou"]
        if metrics["paddy_iou"] is None:
            raise ValueError("Undefined positive-class IoU for the selected split")
    return metrics
