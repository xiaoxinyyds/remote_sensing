"""Read each original image once, fit per-official-fold moments, then merge TRAIN folds.

The resumable journal stores only numerical summaries, never images or labels.
Completed patches are reused only if their file size/mtime fingerprint still matches.
No test/validation summary is included in that experiment's final statistics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from oatf.data.metadata import load_metadata
from oatf.data.normalization import RunningMoments
from oatf.protocol import Protocol, canonical_sha256


def atomic_json(path, content):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(content, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def signatures(root, patch_id):
    result = {}
    for modality in ("S2", "S1A", "S1D"):
        path = root / f"DATA_{modality}" / f"{modality}_{patch_id}.npy"
        stat = path.stat()
        result[modality] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return result


def load_journal(path):
    if not path.exists():
        return {}
    # A killed writer can leave a partial final line; trim only that final record.
    payload = path.read_bytes()
    end = payload.rfind(b"\n") + 1
    if end != len(payload):
        with path.open("r+b") as stream:
            stream.truncate(end)
    records = {}
    for line in payload[:end].splitlines():
        record = json.loads(line)
        if record["patch_id"] in records:
            raise ValueError("Duplicate patch in normalisation journal")
        records[record["patch_id"]] = record
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/protocol_v1_1/normalization"))
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--chunk-frames", type=int, default=4)
    args = parser.parse_args()
    if args.chunk_frames < 1:
        raise ValueError("chunk-frames must be positive")
    # Keep this CPU-only preparation below normal process priority.
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    elif hasattr(os, "nice"):
        os.nice(10)
    protocol = Protocol.from_file(args.protocol)
    metadata = load_metadata(args.root, protocol.config["data"]["reference_date"])
    if metadata.sha256 != protocol.metadata_sha256:
        raise ValueError("Metadata identity does not match protocol")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    identity = {"metadata_sha256": metadata.sha256, "protocol_fingerprint": protocol.fingerprint,
                "method": "train_only_population", "root": str(args.root.resolve())}
    identity_path = output / "fit_identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text(encoding="utf-8")) != identity:
        raise ValueError("Existing fit belongs to another protocol/root; use a new output directory")
    atomic_json(identity_path, identity)
    journal = output / "patch_moments.jsonl"
    done = load_journal(journal)
    known_ids = {record.patch_id for record in metadata.records}
    if set(done) - known_ids:
        raise ValueError("Unknown patches in fit journal")
    channels = protocol.config["data"]["channels"]
    spatial = protocol.config["data"]["spatial_size"]
    fold_moments = {f: {m: RunningMoments(c) for m, c in channels.items()} for f in range(1, 6)}
    t0 = time.monotonic()
    read_bytes = 0
    fresh_count = 0
    print(f"Starting normalisation: {len(metadata.records)} patches, {len(done)} resumable records", flush=True)
    with journal.open("a", encoding="utf-8") as writer:
        for i, patch in enumerate(metadata.records, 1):
            signature = signatures(args.root, patch.patch_id)
            if patch.patch_id in done:
                item = done[patch.patch_id]
                if item["source_files"] != signature or item["official_fold"] != patch.fold:
                    raise ValueError(f"Original data changed for patch {patch.patch_id}; refusing stale moments")
            else:
                moments = {}
                for modality, count in channels.items():
                    path = args.root / f"DATA_{modality}" / f"{modality}_{patch.patch_id}.npy"
                    array = np.load(path, mmap_mode="r", allow_pickle=False)
                    expected = (len(patch.dates[modality]), count, spatial, spatial)
                    if array.shape != expected or array.dtype.kind not in "fiu":
                        raise ValueError(f"Unexpected array shape/dtype for {path}")
                    result = RunningMoments(count)
                    for first in range(0, len(array), args.chunk_frames):
                        result.update(array[first:first + args.chunk_frames])
                    moments[modality] = result.to_dict()
                    read_bytes += path.stat().st_size
                    del array
                if signatures(args.root, patch.patch_id) != signature:
                    raise ValueError("Original imagery changed while calculating statistics")
                item = {"patch_id": patch.patch_id, "official_fold": patch.fold,
                        "source_files": signature, "modalities": moments}
                writer.write(json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n")
                writer.flush()
                done[patch.patch_id] = item
                fresh_count += 1
            for modality in channels:
                fold_moments[patch.fold][modality].merge(RunningMoments.from_dict(item["modalities"][modality]))
            if i % 25 == 0 or i == len(metadata.records):
                elapsed = time.monotonic() - t0
                progress = {"status": "fitting", "completed_patches": i, "total_patches": len(metadata.records),
                            "new_patches": fresh_count, "elapsed_seconds": round(elapsed, 2),
                            "payload_mib_s": round(read_bytes / max(elapsed, 0.001) / 2**20, 2),
                            "gpu_used": False}
                atomic_json(output / "progress.json", progress)
                print(json.dumps(progress), flush=True)
    for fold in range(1, 6):
        atomic_json(output / f"official_fold_{fold}_moments.json", {
            **identity, "official_fold": fold, "scope": "reusable summary, not a training normalizer",
            "modalities": {m: stats.to_dict() for m, stats in fold_moments[fold].items()}})
    summaries = []
    for experiment_fold in range(1, 6):
        train_folds = protocol.folds_for(experiment_fold, "train")
        ids = metadata.ids_for_folds(train_folds)
        merged = {m: RunningMoments(c) for m, c in channels.items()}
        for fold in train_folds:
            for modality in channels:
                merged[modality].merge(fold_moments[fold][modality])
        artifact = {"schema_version": 1, "method": "train_only_population", "experiment_fold": experiment_fold,
                    "protocol_fingerprint": protocol.fingerprint, "metadata_sha256": metadata.sha256,
                    "training_folds": train_folds, "training_patch_ids": ids,
                    "training_patch_ids_sha256": canonical_sha256(ids), "ddof": 0,
                    "modalities": {m: s.to_dict() for m, s in merged.items()}}
        for modality, stats in artifact["modalities"].items():
            if min(stats["std"]) < protocol.config["normalization"]["minimum_std"]:
                raise ValueError(f"Degenerate standard deviation for {modality}")
        atomic_json(output / f"fold_{experiment_fold}.json", artifact)
        summaries.append({"experiment_fold": experiment_fold, "train_patch_count": len(ids),
                          "train_folds": train_folds, "counts_per_modality": {m: s.count for m, s in merged.items()}})
    summary = {**identity, "status": "complete", "patches_fully_checked_finite": len(metadata.records),
               "all_image_payloads_scanned": len(metadata.records) * 3, "gpu_used": False,
               "algorithm": "float64 chunk moments merged by count/mean/M2; population ddof=0",
               "journal_sha256": hashlib.sha256(journal.read_bytes()).hexdigest(),
               "folds": summaries, "elapsed_seconds_this_run": round(time.monotonic() - t0, 2)}
    atomic_json(output / "fit_summary.json", summary)
    atomic_json(output / "progress.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
