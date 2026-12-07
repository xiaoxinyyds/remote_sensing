"""Validate five formal V2.1 test reports and summarize their clean results."""

import argparse
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev

import torch

from train_v2 import ROOT
from oatf.data.metadata import load_metadata
from oatf.protocol import Protocol, canonical_sha256
from oatf.training.metrics import ConfusionMatrix


def summarize(runs, data):
    config = json.loads((ROOT / "configs/ours_v21.json").read_text(encoding="utf-8"))
    protocol = Protocol.from_file(ROOT / config["data"]["protocol_path"])
    metadata = load_metadata(data, protocol.config["data"]["reference_date"])
    if metadata.sha256 != protocol.metadata_sha256:
        raise ValueError("Dataset metadata does not match the frozen PASTIS-R protocol")

    names = ("mIoU", "OA", "macro_F1")
    classes = config["model"]["num_classes"]
    pooled = ConfusionMatrix(classes)
    folds = []
    implementations = set()
    for fold in range(1, 6):
        path = runs / f"fold_{fold}" / "test_results.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        identity = report["trained_run_identity"]
        if (report["formal_result"] is not True or report["training_completion_verified"] is not True
                or report["completion_reason"] not in ("early_stopping", "max_epochs")
                or report["experiment_fold"] != fold or report["experiment"] != config["experiment"]
                or identity["model_variant"] != "v21" or identity["config_sha256"] != canonical_sha256(config)
                or identity["metadata_sha256"] != metadata.sha256
                or identity["base_protocol_fingerprint"] != protocol.fingerprint
                or set(report["scenarios"]) != {"none"}):
            raise ValueError(f"{path} does not match the final V2.1 test protocol")
        implementations.add(identity["implementation_fingerprint"])

        detail = report["scenarios"]["none"]
        expected = metadata.ids_for_folds(protocol.folds_for(fold, "test"))
        if (detail["complete_coverage"] is not True or detail["partial_dataset"] or detail["interrupted"]
                or detail["sample_count"] != len(expected) or sorted(detail["patch_ids"]) != expected
                or sorted(detail["expected_test_ids"]) != expected):
            raise ValueError(f"{path} does not cover all official test patches")

        matrix = detail["confusion_matrix"]
        if (len(matrix) != classes or any(len(row) != classes for row in matrix)
                or any(type(count) is not int or count < 0 for row in matrix for count in row)):
            raise ValueError(f"{path} has an invalid confusion matrix")
        metrics = ConfusionMatrix(classes)
        metrics.matrix += torch.tensor(matrix, dtype=torch.int64)
        actual = metrics.compute()
        if (actual["valid_pixels"] != detail["valid_pixels"] or actual["valid_pixels"] <= 0
                or any(not isclose(actual[name], detail["metrics"][name], rel_tol=0, abs_tol=1e-8)
                       for name in names)):
            raise ValueError(f"{path} has metrics inconsistent with its confusion matrix")
        pooled.matrix += metrics.matrix
        folds.append({"fold": fold, "patches": len(expected), "best_epoch": report["best_epoch"],
                      "last_epoch": report["last_epoch_completed"],
                      "checkpoint_sha256": report["checkpoint_sha256"], **actual})

    if len(implementations) != 1:
        raise ValueError("The five reports came from different source fingerprints")
    return {
        "experiment": config["experiment"], "patches": sum(row["patches"] for row in folds),
        "implementation_fingerprint": implementations.pop(), "folds": folds,
        "pooled": pooled.compute(), "pooled_confusion_matrix": pooled.matrix.tolist(),
        "fold_mean_percent": {name: mean(row[name] for row in folds) for name in names},
        "fold_sample_sd_percentage_points": {name: stdev(row[name] for row in folds) for name in names},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path, help="Directory containing fold_1 through fold_5")
    parser.add_argument("--data-root", required=True, type=Path)
    args = parser.parse_args()
    try:
        summary = summarize(args.runs, args.data_root)
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
