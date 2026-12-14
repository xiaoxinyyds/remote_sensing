"""Verify this server passed both B1 GPU cases before a launcher starts training."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import torch
from oatf.protocol import Protocol, canonical_sha256


def main():
    config = json.loads((PROJECT / "configs/b1_late_fusion.json").read_text(encoding="utf-8"))
    protocol = Protocol.from_file(PROJECT / config["protocol_path"])
    source = canonical_sha256({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((PROJECT / "src/oatf/models").glob("*.py"))})
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check the GPU environment.")
    peak = 0.0
    for case in ("worst_shape", "real"):
        path = PROJECT / f"outputs/b1_preflight/{case}.json"
        if not path.is_file():
            raise SystemExit("GPU preflight missing. First run: bash server/preflight.sh DATA_ROOT 1")
        report = json.loads(path.read_text(encoding="utf-8"))
        expected = {"status": "passed", "case": case, "batch_size": 4,
                    "protocol_fingerprint": protocol.fingerprint, "config_fingerprint": canonical_sha256(config),
                    "model_source_fingerprint": source, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
        if any(report.get(key) != value for key, value in expected.items()):
            raise SystemExit(f"Preflight {case} belongs to another configuration/model/GPU. Rerun bash server/preflight.sh.")
        peak = max(peak, report["peak_reserved_gib"])
    free, _ = torch.cuda.mem_get_info()
    if free / 2**30 < peak + 1:
        raise SystemExit(f"Currently free {free/2**30:.2f} GiB; measured reservation {peak:.2f} GiB plus 1 GiB margin needed. Inspect other jobs before retrying.")
    print(f"B1 preflight passed; measured peak reservation {peak:.2f} GiB, currently free {free/2**30:.2f} GiB.")


if __name__ == "__main__":
    main()
