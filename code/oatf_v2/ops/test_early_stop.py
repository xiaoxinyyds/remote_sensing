import argparse
import ast
import copy
import hashlib
import json
import math
import pickle
from pathlib import Path
import random
import time
import tempfile
from types import SimpleNamespace


PACKAGE = Path(__file__).resolve().parents[1]
OVERLAY = PACKAGE / "project_earlystop"
PRIOR = PACKAGE / "legacy_project_files"


def functions(path, names, context):
    source = ast.parse(path.read_text(encoding="utf-8"))
    definitions = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), context)
    return context


def canonical(mapping):
    return hashlib.sha256(json.dumps(mapping, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row(epoch, score):
    return {"epoch": epoch, "validation_score": score, "selection_scenarios": ["none"], "smoke_run": False,
            "train": {"interrupted": False, "valid_pixels": 100, "optimizer_steps": 2},
            "validation": {"none": {"interrupted": False, "metrics": {"mIoU": score}}}}


runner = OVERLAY / "src/oatf/nextstage/runner.py"
rules = functions(runner, {"early_stop_point", "completion_reason", "validate_config"}, {
    "math": math, "STANDARD_SCENARIOS": {"none"}, "ORBIT_TEST_SCENARIOS": set(),
})
stop_point, complete = rules["early_stop_point"], rules["completion_reason"]
old_config = json.loads((PRIOR / "configs/ours.json").read_text(encoding="utf-8"))
config = copy.deepcopy(old_config)
policy = {"min_epochs": 40, "patience": 15, "min_delta": 0}
config["training"]["early_stopping"] = policy
assert rules["validate_config"](config)["early_stopping"] == policy
history = [row(epoch, min(25, epoch)) for epoch in range(1, 41)]
assert stop_point(history[:-1], policy) is None
assert stop_point(history, policy) == {"epoch": 40, "reference_epoch": 25,
                                       "validation_epochs_without_improvement": 15}
last = {"epoch": 40, "best_epoch": 25, "best_val_score": 25, "history": history}
best = {"epoch": 25, "best_val_score": 25}
assert complete(last, best, config)[0] == "early_stopping"
assert complete(last, best, old_config)[0] is None
for bad_change in ("smoke", "score", "beyond", "truncated"):
    bad = copy.deepcopy(last)
    if bad_change == "smoke":
        bad["history"][-1]["smoke_run"] = True
    elif bad_change == "score":
        bad["history"][-1]["validation"]["none"]["metrics"]["mIoU"] = 18
    elif bad_change == "beyond":
        bad["epoch"] = 41
        bad["history"].append(row(41, 25))
    else:
        bad["history"].pop()
    assert complete(bad, best, config)[0] is None
full_history = [row(epoch, epoch) for epoch in range(1, 101)]
assert complete({"epoch": 100, "best_epoch": 100, "best_val_score": 100, "history": full_history},
                {"epoch": 100, "best_val_score": 100}, config)[0] == "max_epochs"
full_history = [row(epoch, min(epoch, 85)) for epoch in range(1, 101)]
assert complete({"epoch": 100, "best_epoch": 85, "best_val_score": 85, "history": full_history},
                {"epoch": 85, "best_val_score": 85}, config)[0] == "max_epochs"

with tempfile.TemporaryDirectory(dir=OVERLAY.parent) as tmp:
    fixture = Path(tmp)
    new = fixture / "new"
    old = fixture / "old"
    sample_files = ["train_v2.py", "src/oatf/nextstage/runner.py", "src/oatf/other.py", "v2_models/ours.py"]
    for root in (new, old):
        for filename in sample_files:
            path = root / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(filename, encoding="utf-8")
        (root / "configs").mkdir()
    (new / "train_v2.py").write_text("allowed change", encoding="utf-8")
    (new / "configs/ours.json").write_text(json.dumps(config), encoding="utf-8")
    (old / "configs/ours.json").write_text(json.dumps(old_config), encoding="utf-8")
    scope = functions(OVERLAY / "train_v2.py", {"fingerprint_sources", "previous_recipe"}, {
        "runner": SimpleNamespace(sha256=digest, canonical_sha256=canonical), "sha256": hashlib.sha256,
        "copy": copy, "json": json, "ROOT": new,
    })
    fp, unchanged = scope["fingerprint_sources"](new, "ours", Path("v2_models/ours.py"))
    args = argparse.Namespace(previous_project=old, resume="auto", evaluate_only=False, config=new / "configs/ours.json")
    assert scope["previous_recipe"](args, config, "ours", Path("v2_models/ours.py"), unchanged)[0] == old_config
    (new / "src/oatf/other.py").write_text("unauthorized change", encoding="utf-8")
    fp, changed = scope["fingerprint_sources"](new, "ours", Path("v2_models/ours.py"))
    try:
        scope["previous_recipe"](args, config, "ours", Path("v2_models/ours.py"), changed)
    except ValueError as exc:
        assert "other.py" in str(exc)
    else:
        raise AssertionError("Migration accepted an unapproved source change")

print("Stopping boundaries, proof checks, late stopping rejection, recipe/source allowlist verified.")


class Scalar:
    def __init__(self, value):
        self.value = value

    def detach(self):
        return self

    def cpu(self):
        return self

    def clone(self):
        return Scalar(self.value)


class Model:
    def __init__(self):
        self.value = Scalar(0)

    def to(self, device):
        return self

    def state_dict(self):
        return {"value": self.value}

    def load_state_dict(self, state, strict):
        self.value = state["value"].clone()

    def parameters(self):
        return [self.value]


class Optimizer:
    def __init__(self, *args, **kwargs):
        self.steps = 0

    def state_dict(self):
        return {"steps": self.steps}

    def load_state_dict(self, state):
        self.steps = state["steps"]


class Reporter:
    stop_at = None
    reached = False

    def __init__(self, run_dir, interval, epochs, device):
        self.started = time.monotonic()
        self.context = {}

    def write(self, *args, **kwargs):
        pass

    def log(self, *args):
        pass

    def event(self, record):
        if record["epoch"] == Reporter.stop_at:
            Reporter.reached = True


def save_python(path, object):
    path.write_bytes(pickle.dumps(object))


def save_json(path, object):
    path.write_text(json.dumps(object), encoding="utf-8")


def fake_epoch(model, loader, optimizer=None, **kwargs):
    if optimizer is not None:
        optimizer.steps += 1
        model.value.value += 1
    return {"interrupted": False, "sample_count": 1, "patch_ids": [loader.dataset.patch_ids[0]],
            "valid_pixels": 50, "optimizer_steps": int(optimizer is not None),
            "metrics": {"mIoU": min(25, model.value.value)}, "confusion_matrix": [[50]]}


with tempfile.TemporaryDirectory(dir=OVERLAY.parent) as tmp:
    from contextlib import nullcontext
    from datetime import datetime, timezone
    import platform
    import signal
    import traceback

    root = Path(tmp)
    norm = root / "assets/normalization/fold_1.json"
    norm.parent.mkdir(parents=True)
    save_json(norm, {"fixture": True})
    run = root / "run"
    ids = {"train": [1], "val": [2], "test": [3]}
    protocol = SimpleNamespace(fingerprint="mock-protocol", folds_for=lambda fold, split: split)
    metadata = SimpleNamespace(sha256="mock-data", ids_for_folds=lambda split: ids[split])
    torch = SimpleNamespace(
        device=lambda kind: SimpleNamespace(type=kind), manual_seed=lambda seed: None,
        cuda=SimpleNamespace(is_available=lambda: True, manual_seed_all=lambda seed: None,
                             OutOfMemoryError=MemoryError),
        backends=SimpleNamespace(cudnn=SimpleNamespace()), __version__="fake",
        optim=SimpleNamespace(Adam=Optimizer), amp=SimpleNamespace(GradScaler=Optimizer),
        is_tensor=lambda value: False,
    )
    module_context = {
        "math": math, "STANDARD_SCENARIOS": {"none"}, "ORBIT_TEST_SCENARIOS": set(), "json": json,
        "MIXTURE_VERSION": 1, "canonical_sha256": canonical, "sha256": digest, "PROJECT": root,
        "Path": Path, "signal": signal, "random": random, "torch": torch, "platform": platform,
        "np": SimpleNamespace(random=random, __version__="fake"), "RunLock": lambda path: nullcontext(),
        "RunReporter": Reporter, "atomic_json": save_json, "atomic_torch_save": save_python,
        "load_checkpoint": lambda path, device: pickle.loads(path.read_bytes()),
        "capture_rng_state": lambda loaders, device: random.getstate(),
        "restore_rng_state": lambda state, loaders, device: random.setstate(state),
        "time": time, "traceback": traceback, "datetime": datetime, "timezone": timezone,
        "run_epoch": fake_epoch, "required_test_scenarios": lambda config: {"none"},
        "implementation_fingerprint": lambda: "old-source",
    }
    runner_scope = functions(runner, {"run_training", "project_path", "validate_config", "_identity", "validate_identity",
                                      "_check_coverage", "_serial", "_resolve_checkpoint", "_test",
                                      "early_stop_point", "completion_reason"}, module_context)
    recipe = root / "config.json"
    save_json(recipe, old_config)
    args = argparse.Namespace(config=recipe, data_root=root, run_dir=run, fold=1, device="cuda", resume=None,
                              evaluate_only=False, checkpoint="best", test_after_training=True, epochs=None,
                              max_train_batches=None, max_val_batches=None, max_test_batches=None, num_workers=None,
                              progress_seconds=1.0)

    def loader(config, data_root, fold, split, **kwargs):
        class Dataset(SimpleNamespace):
            def __len__(self):
                return len(self.patch_ids)

        return SimpleNamespace(dataset=Dataset(protocol=protocol, metadata=metadata, patch_ids=ids[split]))

    Reporter.stop_at = 8
    result = runner_scope["run_training"](args, model_factory=lambda config: Model(), loader_factory=loader,
                                          stop_requested=lambda: Reporter.reached)
    assert result == {"status": "stopped", "formal_result": False, "last_complete_epoch": 8}
    old_last = pickle.loads((run / "last.pt").read_bytes())
    assert old_last["optimizer_state"]["steps"] == old_last["model_state"]["value"].value == 8
    Reporter.stop_at, Reporter.reached = None, False
    runner_scope["implementation_fingerprint"] = lambda: "new-source"
    save_json(recipe, config)
    args.resume = "auto"
    result = runner_scope["run_training"](args, model_factory=lambda config: Model(), loader_factory=loader,
                                          previous_recipe=(old_config, "old-source"))
    new_last = pickle.loads((run / "last.pt").read_bytes())
    assert result["formal_result"] and result["completion_reason"] == "early_stopping"
    assert result["last_epoch_completed"] == 40 and result["best_epoch"] == 25
    assert new_last["history"][:8] == old_last["history"]
    assert new_last["optimizer_state"]["steps"] == new_last["model_state"]["value"].value == 40
    assert (run / "early_stop_migration.json").is_file()

print("End-to-end mocked older checkpoint resume, optimizer continuity and formal early completion verified.")
