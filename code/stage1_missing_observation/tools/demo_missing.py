"""Exercise real date-based missingness, image pairing and batch4 on CPU."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import torch

from oatf.data import PASTISAdapter, build_dataloader, pastis_collate
from oatf.data.missing_dataset import MissingDataset
from oatf.data.missing_schedule import MissingConfig, block_keep_indices, observed_statistics
from oatf.protocol import Protocol
from build_missing_manifests import manifest_file


def calendar(day, reference):
    return (date.fromisoformat(reference) + timedelta(days=day)).isoformat()


def run(root, normalization_dir, manifest_root, *, fold=1, split="val"):
    torch.set_num_threads(2)
    protocol, config = Protocol.from_file(), MissingConfig.from_file()
    base = PASTISAdapter(root, fold, split, normalization_dir / f"fold_{fold}.json", protocol=protocol)
    source = base[0]
    report = {"status": "passed", "protocol_fingerprint": protocol.fingerprint,
              "missing_config_fingerprint": config.fingerprint, "experiment_fold": fold,
              "split": split, "patch_id": source["patch_id"], "batch_size_default": protocol.config["training"]["batch_size"],
              "gpu_used": False, "scope": "Real samples, image/date correspondence, labels, missing statistics, collate; no model forward/backward",
              "scenarios": {}}
    for name in config.scenarios:
        dataset = MissingDataset(base, config=config, scenario=name,
            manifest_path=manifest_file(manifest_root, fold, split, name, config.seed))
        sample, plan = dataset[0], dataset.get_plan(0)
        if not torch.equal(sample["label"], source["label"]):
            raise AssertionError("Artificial missingness changed labels")
        batch = pastis_collate([sample, dataset[1]])
        detail = {"plan_id": plan["identity_sha256"], "manifest_fingerprint": dataset.manifest_fingerprint,
                  "audit": plan["audit"], "modality_present": sample["modality_present"].tolist(),
                  "source_s2_dates": [calendar(d, config.reference_date) for d in plan["source_dates"]["S2"]],
                  "kept_s2_dates": [calendar(int(d), config.reference_date) for d in sample["dates_s2"]],
                  "block_window": plan["block_window"], "batch_shapes": {}, "mask_counts": {}}
        if plan["block_window"]:
            detail["block_window_calendar"] = [calendar(d, config.reference_date) for d in plan["block_window"]]
        for modality in ("S2", "S1A", "S1D"):
            key = modality.lower()
            indices = torch.tensor(plan["keep_indices"][modality], dtype=torch.int64)
            if not torch.equal(sample[key], source[key].index_select(0, indices)):
                raise AssertionError("Deleted image frames do not match planned indices")
            if not torch.equal(sample[f"dates_{key}"], source[f"dates_{key}"].index_select(0, indices)):
                raise AssertionError("Dates do not match image frames")
            mask = batch[f"mask_{key}"]
            if not torch.equal(mask.sum(1), batch[f"lengths_{key}"]):
                raise AssertionError("Mask lengths differ")
            if not torch.isfinite(batch[key]).all() or not torch.equal(batch[f"key_padding_mask_{key}"], ~mask):
                raise AssertionError("Invalid batch values/masks")
            detail["batch_shapes"][key] = list(batch[key].shape)
            detail["mask_counts"][key] = mask.sum(1).tolist()
        report["scenarios"][name] = detail
        del batch, sample
    # Exercise the actual public loader factory with protocol batch4.
    loader = build_dataloader(root, fold, split, normalization_dir, protocol=protocol,
        missing_scenario="block_drop_30d", missing_manifest=manifest_file(manifest_root, fold, split, "block_drop_30d", config.seed))
    batch = next(iter(loader))
    expected_batch = min(protocol.config["training"]["batch_size"], len(base))
    if len(batch["patch_id"]) != expected_batch:
        raise AssertionError("Loader ignored protocol batch size")
    report["public_loader"] = {"batch_size": len(batch["patch_id"]), "patch_ids": batch["patch_id"].tolist(),
        "shapes": {key: list(batch[key].shape) for key in ("s2", "s1a", "s1d")},
        "drop_last": loader.drop_last}
    del batch, loader
    training = MissingDataset(PASTISAdapter(root, fold, "train", normalization_dir / f"fold_{fold}.json"),
        config=config, scenario="block_drop_30d")
    training.set_epoch(3)
    original = training.get_plan(0)
    training.set_epoch(4)
    training.get_plan(7)
    training.set_epoch(3)
    if original != training.get_plan(0):
        raise AssertionError("Training plan changed for same epoch/patch/seed")
    report["train_epoch_replay"] = "passed"
    return report


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT.parents[1] / "datasets" / "PASTIS-R")
    parser.add_argument("--normalization-dir", type=Path, default=PROJECT / "outputs/protocol_v1_1/normalization")
    parser.add_argument("--manifest-root", type=Path, default=PROJECT / "outputs/missing_v1")
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs/missing_validation/real_demo_fold_1_val.json")
    args = parser.parse_args()
    report = run(args.root, args.normalization_dir, args.manifest_root, fold=args.fold, split=args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"缺测生成器真实验证通过：第{args.fold}折 {args.split}，样本{report['patch_id']}，12个场景。")
    for name, item in report["scenarios"].items():
        a = item["audit"]["S2"]
        window = item.get("block_window_calendar")
        print(f"{name}: S2 {a['original_count']} -> {a['kept_count']}期，删除{a['deleted_count']}期，"
              f"固定窗最大缺口{a['max_gap_days']}天、内部{a['max_internal_gap_days']}天" + (f"，参考删除窗{window}" if window else ""))
    print(f"实际DataLoader默认batch={report['public_loader']['batch_size']}；本次只做CPU数据验证，模型显存待前反向预检。")
    toy = [0, 7, 18, 35, 60]
    kept = [toy[i] for i in block_keep_indices(toy, 10, 40)]
    stats = observed_statistics(kept, window=(0, 61), anchors=(30,))
    print(f"教学例子：日期{toy}，删除[10,40)，剩下{kept}，实际内部最大间隔{stats['max_internal_gap_days']}天。")
    print(f"详细报告：{args.output}")


if __name__ == "__main__":
    main()
