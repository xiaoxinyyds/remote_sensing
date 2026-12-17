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


def fingerprint_sources(project, name, adapter_path):
    """Hash only the selected adapter and its implementation dependencies."""
    sources = project / "src" / "oatf"
    core = {p.relative_to(sources).as_posix(): runner.sha256(p)
            for p in sorted(sources.rglob("*.py"))}
    entry_sources = [project / "train_v2.py", project / adapter_path]
    if name == "rsff":
        entry_sources.append(project / "v2_models/rsff_memory.py")
    entry_sources.extend(path for path in sorted((project / "vendor" / name).rglob("*"))
                         if path.is_file() and path.suffix in {".py", ".json", ".yaml"})
    digest = sha256(runner.canonical_sha256(core).encode())
    audited = {f"src/oatf/{key}": value for key, value in core.items()}
    for source in entry_sources:
        relative = source.relative_to(project)
        raw = source.read_bytes()
        digest.update(relative.as_posix().encode())
        digest.update(raw)
        audited[relative.as_posix()] = sha256(raw).hexdigest()
    return digest.hexdigest(), audited


def run():
    parser = runner.build_parser()
    parser.description = "Train or evaluate one PASTIS-R fold with RSFF or AnySat."
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    name = config["adapter"]
    if name not in ("rsff", "anysat") or config["distillation"]["enabled"]:
        raise ValueError("This entry point supports only the non-distilled RSFF and AnySat adapters")
    if any(config["evaluation"][key] != ["none"] for key in ("selection_scenarios", "test_scenarios")):
        raise ValueError("Only the complete-observation protocol is bundled")
    adapter = import_module(f"v2_models.{name}")
    adapter_path = Path(adapter.__file__).resolve().relative_to(ROOT)
    fingerprint, _ = fingerprint_sources(ROOT, name, adapter_path)
    if args.device == "cuda":
        install_budget_guard()
    runner.implementation_fingerprint = lambda: fingerprint
    runner.required_test_scenarios = lambda _config: {"none"}
    result = runner.run_training(args, model_factory=adapter.build_model)
    print(json.dumps({"status": result.get("status"), "formal_result": result.get("formal_result")}), flush=True)
    if result.get("status") == "stopped":
        raise SystemExit(75)


if __name__ == "__main__":
    run()
