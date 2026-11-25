"""Freeze the protocol and exact patch lists for all five experiments."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oatf.data.metadata import load_metadata
from oatf.protocol import Protocol, canonical_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/protocol_v1_1"))
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    protocol = Protocol.from_file(args.protocol)
    metadata = load_metadata(args.root, protocol.config["data"]["reference_date"])
    if metadata.sha256 != protocol.metadata_sha256:
        raise ValueError("Dataset metadata does not match protocol_v1")
    if len(metadata.records) != protocol.config["data"]["expected_patch_count"]:
        raise ValueError("Unexpected patch count")
    out = args.output
    (out / "splits").mkdir(parents=True, exist_ok=True)
    summary = []
    for fold in range(1, 6):
        splits = {s: metadata.ids_for_folds(protocol.folds_for(fold, s)) for s in ("train", "val", "test")}
        all_ids = sum(splits.values(), [])
        if len(set(all_ids)) != len(metadata.records) or len(all_ids) != len(metadata.records):
            raise ValueError("Patch leakage or incomplete split")
        artifact = {"experiment_fold": fold, "protocol_fingerprint": protocol.fingerprint,
                    "metadata_sha256": metadata.sha256, "official_folds": {s: protocol.folds_for(fold, s) for s in splits},
                    "patch_ids": splits, "patch_ids_sha256": {s: canonical_sha256(ids) for s, ids in splits.items()}}
        (out / "splits" / f"fold_{fold}.json").write_text(json.dumps(artifact, indent=2), encoding="utf-8")
        summary.append({"experiment_fold": fold, **{s: len(ids) for s, ids in splits.items()}})
    (out / "protocol_resolved.json").write_text(json.dumps(protocol.config, indent=2), encoding="utf-8")
    import numpy as np
    import torch
    report = {"status": "passed", "protocol_fingerprint": protocol.fingerprint,
              "metadata_sha256": metadata.sha256, "fold_counts": summary,
              "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
                              "torch": torch.__version__, "gpu_used": False}}
    (out / "preparation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
