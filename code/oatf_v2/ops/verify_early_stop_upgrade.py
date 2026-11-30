"""Check the staged policy against the active run without changing either run."""

from importlib import import_module
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def main(root):
    root = Path(root).resolve()
    project = root / "project_earlystop"
    sys.path.insert(0, str(project))
    from train_v2 import fingerprint_sources, previous_recipe, runner

    state = json.loads((root / "queue_state.json").read_text(encoding="utf-8"))
    current = state.get("current")
    if not current:
        raise RuntimeError("Expected an active fold for migration validation")
    name, fold = current["model"], current["fold"]
    run = root / "runs" / name / f"fold_{fold}"
    config_path = project / "configs" / f"{name}.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    runner.validate_config(config)
    adapter = import_module(f"v2_models.{name}")
    relative_adapter = Path(adapter.__file__).resolve().relative_to(project)
    new_fingerprint, new_files = fingerprint_sources(project, name, relative_adapter)
    flags = SimpleNamespace(config=config_path, previous_project=root / "project", resume="auto", evaluate_only=False)
    before, old_fingerprint = previous_recipe(flags, config, name, relative_adapter, new_files)
    archived = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    checkpoint = runner.load_checkpoint(run / "last.pt", device="cpu")
    identity = archived["run_identity"]
    if identity != checkpoint["run_identity"] or archived["config"] != before:
        raise ValueError("The staged previous recipe does not match the active checkpoint")
    if old_fingerprint != identity["implementation_fingerprint"]:
        raise ValueError("The staged previous code hash does not match the active checkpoint")
    old_protocol = runner.project_path(config["data"]["protocol_path"])
    protocol_spec = json.loads(old_protocol.read_text(encoding="utf-8"))
    if runner.canonical_sha256(protocol_spec) != identity["base_protocol_fingerprint"]:
        raise ValueError("Active data protocol identity changed")
    if runner.sha256(Path(archived["data_root"]) / "metadata.geojson") != identity["metadata_sha256"]:
        raise ValueError("Active dataset metadata changed")
    norm = runner.project_path(config["data"]["normalization_dir"]) / f"fold_{fold}.json"
    if runner.sha256(norm) != identity["normalization_sha256"]:
        raise ValueError("Active normalization artifact changed")
    policy = config["training"]["early_stopping"]
    if runner.early_stop_point(checkpoint["history"], policy) is not None:
        raise ValueError("Current checkpoint already reached its early stopping threshold")
    if not all(checkpoint.get(key) for key in ("rng_state", "model_state", "optimizer_state", "best_model_state")):
        raise ValueError("Checkpoint state is incomplete")
    print(json.dumps({"job": current["id"], "checkpoint_epoch_verified": checkpoint["epoch"],
                      "old_implementation_verified": True, "only_stopping_policy_changed": True,
                      "new_implementation_fingerprint": new_fingerprint, "policy": policy}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
