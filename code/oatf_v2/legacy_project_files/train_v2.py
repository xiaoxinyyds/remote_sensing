"""Clean PASTIS-R five-fold entry point using the archived data and metrics."""

from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from oatf.nextstage import runner


def install_budget_guard():
    reserve = 4 * 1024 ** 3
    overhead = 512 * 1024 ** 2
    free, total = torch.cuda.mem_get_info()
    limit = free - reserve - overhead
    if limit <= 0:
        raise RuntimeError("GPU has insufficient free memory for the 4 GiB reserve")
    torch.cuda.set_per_process_memory_fraction(min(1.0, limit / total))
    print(f"Available GPU memory {free / 1024**3:.2f} GiB. "
          f"PyTorch allocator limit {limit / 1024**3:.2f} GiB.", flush=True)


def run():
    args = runner.build_parser().parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    name = config["adapter"]
    adapter = import_module(f"v2_models.{name}")
    if args.device == "cuda":
        install_budget_guard()
    source_tree_fingerprint = runner.implementation_fingerprint()
    sources = [ROOT / "train_v2.py", Path(adapter.__file__)]
    sources.extend(path for path in sorted((ROOT / "vendor" / name).rglob("*"))
                   if path.is_file() and path.suffix in {".py", ".json", ".yaml"})
    digest = sha256(source_tree_fingerprint.encode())
    for source in sources:
        digest.update(str(source.relative_to(ROOT)).encode())
        digest.update(source.read_bytes())
    runner.implementation_fingerprint = digest.hexdigest
    runner.required_test_scenarios = lambda _config: {"none"}
    result = runner.run_training(args, model_factory=adapter.build_model)
    print(json.dumps({"status": result.get("status"), "formal_result": result.get("formal_result")}), flush=True)
    if result.get("status") == "stopped":
        raise SystemExit(75)


if __name__ == "__main__":
    run()
