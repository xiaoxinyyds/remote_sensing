"""Clean PASTIS-R five-fold entry point using the archived data and metrics."""

import copy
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
    """Reproduce the previous V2 entry point's exact fingerprint format."""
    sources = project / "src" / "oatf"
    core = {p.relative_to(sources).as_posix(): runner.sha256(p)
            for p in sorted(sources.rglob("*.py"))}
    entry_sources = [project / "train_v2.py", project / adapter_path]
    entry_sources.extend(path for path in sorted((project / "vendor" / name).rglob("*"))
                         if path.is_file() and path.suffix in {".py", ".json", ".yaml"})
    digest = sha256(runner.canonical_sha256(core).encode())
    audited = {f"src/oatf/{key}": value for key, value in core.items()}
    for source in entry_sources:
        relative = source.relative_to(project)
        raw = source.read_bytes()
        digest.update(str(relative).encode())
        digest.update(raw)
        audited[relative.as_posix()] = sha256(raw).hexdigest()
    return digest.hexdigest(), audited


def previous_recipe(args, config, name, adapter_path, current_sources):
    if args.previous_project is None:
        return None
    if args.resume != "auto" or args.evaluate_only or "early_stopping" not in config["training"]:
        raise ValueError("--previous-project requires --resume auto and a stopping policy")
    previous_root = args.previous_project.resolve(strict=True)
    if previous_root == ROOT:
        raise ValueError("The previous project must be a separate, unchanged copy")
    relative = args.config.resolve().relative_to(ROOT)
    old_config = json.loads((previous_root / relative).read_text(encoding="utf-8"))
    unchanged_recipe = copy.deepcopy(config)
    del unchanged_recipe["training"]["early_stopping"]
    if old_config != unchanged_recipe:
        raise ValueError("The previous config must differ only by the new stopping policy")
    old_fingerprint, old_sources = fingerprint_sources(previous_root, name, adapter_path)
    allowed = {"train_v2.py", "src/oatf/nextstage/runner.py"}
    changes = {path for path in set(old_sources) | set(current_sources)
               if old_sources.get(path) != current_sources.get(path)}
    if not changes <= allowed:
        raise ValueError("Migration refuses other code changes: " + ", ".join(sorted(changes - allowed)))
    return old_config, old_fingerprint


def run():
    parser = runner.build_parser()
    parser.add_argument("--previous-project", type=Path,
                        help="Archived, unchanged entry point and recipe for a stopping-policy-only resume")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    name = config["adapter"]
    adapter = import_module(f"v2_models.{name}")
    adapter_path = Path(adapter.__file__).resolve().relative_to(ROOT)
    fingerprint, sources = fingerprint_sources(ROOT, name, adapter_path)
    legacy = previous_recipe(args, config, name, adapter_path, sources)
    if args.device == "cuda":
        install_budget_guard()
    runner.implementation_fingerprint = lambda: fingerprint
    runner.required_test_scenarios = lambda _config: {"none"}
    result = runner.run_training(args, model_factory=adapter.build_model, previous_recipe=legacy)
    print(json.dumps({"status": result.get("status"), "formal_result": result.get("formal_result")}), flush=True)
    if result.get("status") == "stopped":
        raise SystemExit(75)


if __name__ == "__main__":
    run()
