"""Freeze full validation/test missingness plans from metadata, without reading images."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from oatf.data.metadata import load_metadata
from oatf.data.missing_schedule import MissingConfig, generate_plan
from oatf.protocol import Protocol, canonical_sha256


def manifest_file(directory, fold, split, scenario, seed):
    return Path(directory) / "manifests" / f"fold_{fold}" / split / f"{scenario}_seed_{seed}.json"


def build_manifest(metadata, protocol, config, *, fold, split, scenario_name, seed):
    if split not in ("val", "test"):
        raise ValueError("Only evaluation splits have frozen manifests")
    folds = protocol.folds_for(fold, split)
    records = [record for record in metadata.records if record.fold in folds]
    ids = [record.patch_id for record in records]
    scenario = config.scenarios[scenario_name]
    plans = {str(record.patch_id): generate_plan(record.dates, patch_id=record.patch_id,
             experiment_fold=fold, scenario=scenario, seed=seed, window=config.window,
             anchors=config.anchors, epoch=None) for record in records}
    payload = {"schema_version": 1, "generator_version": config.generator_version,
               "experiment_fold": fold, "split": split, "scenario": scenario.as_dict(), "seed": seed,
               "protocol_fingerprint": protocol.fingerprint, "missing_config_fingerprint": config.fingerprint,
               "metadata_sha256": metadata.sha256, "patch_ids": ids,
               "patch_ids_sha256": canonical_sha256(ids), "plans": plans}
    payload["manifest_fingerprint"] = canonical_sha256(payload)
    return payload


def write_frozen(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != payload:
            raise ValueError(f"Frozen manifest differs; use a NEW version/output directory: {path}")
        return "existing_verified"
    # Same-directory rename prevents readers from seeing an incomplete JSON file.
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    return "created"


def distribution(values):
    return {"min": min(values), "mean": statistics.mean(values),
            "median": statistics.median(values), "max": max(values)}


def summarize(payload):
    plans = list(payload["plans"].values())
    result = {"patch_count": len(plans), "modalities": {}}
    for modality in ("S2", "S1A", "S1D"):
        audits = [plan["audit"][modality] for plan in plans]
        result["modalities"][modality] = {
            "original_count": distribution([a["original_count"] for a in audits]),
            "kept_count": distribution([a["kept_count"] for a in audits]),
            "deleted_count": distribution([a["deleted_count"] for a in audits]),
            "deleted_fraction": distribution([a["deleted_fraction"] for a in audits]),
            "max_gap_days": distribution([a["max_gap_days"] for a in audits]),
            "max_internal_gap_days": distribution([a["max_internal_gap_days"] for a in audits]),
            "zero_effect_patch_count": sum(a["zero_effect"] for a in audits),
            "empty_modality_patch_count": sum(a["kept_count"] == 0 for a in audits),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs" / "missing_v1")
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--missing-config", type=Path)
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(1, 6)))
    parser.add_argument("--splits", nargs="+", choices=("val", "test"), default=["val", "test"])
    parser.add_argument("--scenarios", nargs="+")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    protocol, config = Protocol.from_file(args.protocol), MissingConfig.from_file(args.missing_config)
    if config.base_protocol_fingerprint != protocol.fingerprint:
        raise ValueError("Missingness config and base protocol differ")
    metadata = load_metadata(args.root, config.reference_date)
    if metadata.sha256 != protocol.metadata_sha256:
        raise ValueError("Metadata does not match base protocol")
    names = args.scenarios or list(config.scenarios)
    if not set(names).issubset(config.scenarios):
        raise ValueError(f"Unknown scenario; choose from {tuple(config.scenarios)}")
    seed = config.seed if args.seed is None else args.seed
    report = {"status": "complete", "protocol_fingerprint": protocol.fingerprint,
              "missing_config_fingerprint": config.fingerprint, "metadata_sha256": metadata.sha256,
              "seed": seed, "gpu_used": False, "images_read": False,
              "fixed_window_days": list(config.window), "anchor_days": list(config.anchors), "manifests": []}
    for fold in args.folds:
        for split in args.splits:
            for name in names:
                payload = build_manifest(metadata, protocol, config, fold=fold, split=split, scenario_name=name, seed=seed)
                path = manifest_file(args.output, fold, split, name, seed)
                state = write_frozen(path, payload)
                report["manifests"].append({"path": str(path.relative_to(args.output)), "experiment_fold": fold,
                    "split": split, "scenario": name, "manifest_fingerprint": payload["manifest_fingerprint"],
                    "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "state": state, **summarize(payload)})
            print(f"Frozen fold={fold} split={split}, scenarios={len(names)}", flush=True)
    report["manifest_count"] = len(report["manifests"])
    report["patch_scenario_records"] = sum(item["patch_count"] for item in report["manifests"])
    # Subset checks must not overwrite the comprehensive full-grid report.
    complete_grid = (args.folds == list(range(1, 6)) and args.splits == ["val", "test"]
                     and names == list(config.scenarios))
    suffix = canonical_sha256({"folds": args.folds, "splits": args.splits, "scenarios": names, "seed": seed})[:12]
    report_name = "build_summary.json" if complete_grid and seed == config.seed else f"build_summary_subset_{suffix}.json"
    (args.output / report_name).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.output / "missing_config_resolved.json").write_text(json.dumps(config.config, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("status", "manifest_count", "patch_scenario_records")}), flush=True)


if __name__ == "__main__":
    main()
