import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from oatf.nextstage import runner
from oatf.nextstage.losses import masked_dice_loss
from oatf.training.checkpoint import load_checkpoint


PROJECT = Path(__file__).resolve().parents[1]


def read_config(name="ours_v21"):
    return json.loads((PROJECT / "configs" / f"{name}.json").read_text(encoding="utf-8"))


def test_masked_dice_uses_present_classes_including_background():
    labels = torch.tensor([[[0, 2, -100]]])
    logits = torch.zeros(1, 3, 1, 3, requires_grad=True)
    loss = masked_dice_loss(logits, labels)
    assert loss.item() == pytest.approx(.6, abs=1e-6)
    changed = logits.detach().clone()
    changed[0, :, 0, 2] = torch.tensor([-500., 300., 100.])
    torch.testing.assert_close(loss, masked_dice_loss(changed, labels))
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad[0, :, 0, :2]) > 0
    assert torch.count_nonzero(logits.grad[0, :, 0, 2]) == 0


def test_masked_dice_stays_fp32_under_autocast_and_handles_all_void():
    labels = torch.tensor([[[0, 2], [2, -100]]])
    logits = torch.randn(1, 3, 2, 2, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        low_precision_logits = logits.to(torch.bfloat16)
        loss = masked_dice_loss(low_precision_logits, labels)
    assert loss.dtype == torch.float32
    torch.testing.assert_close(loss, masked_dice_loss(low_precision_logits.float(), labels))
    loss.backward()
    assert torch.isfinite(logits.grad).all()

    logits.grad = None
    empty_loss = masked_dice_loss(logits, torch.full_like(labels, -100))
    assert empty_loss.item() == 0 and empty_loss.requires_grad
    empty_loss.backward()
    assert torch.count_nonzero(logits.grad) == 0


def test_training_recipe_and_lr_boundaries():
    config = read_config()
    assert config["adapter"] == "ours_v21"
    assert config["experiment"] == "v21_pastis_final"
    assert config["loss"] == {"dice_weight": .5}
    assert not config["distillation"]["enabled"] and not config["augmentation"]["enabled"]
    assert config["evaluation"]["selection_scenarios"] == config["evaluation"]["test_scenarios"] == ["none"]
    training = runner.validate_config(config)
    assert training["optimizer"] == "AdamW" and training["weight_decay"] == 1e-4
    assert (training["epochs"], training["batch_size"], training["seed"], training["amp"]) == (100, 4, 1, True)
    assert training["early_stopping"] == {"min_epochs": 40, "patience": 15, "min_delta": 0.0}
    rates = [runner.epoch_lr(epoch, training) for epoch in range(1, 101)]
    assert [rates[0], rates[4], rates[-1]] == pytest.approx([1e-4, 5e-4, 1e-5])
    assert all(left < right for left, right in zip(rates[:4], rates[1:5]))
    assert all(left > right for left, right in zip(rates[4:-1], rates[5:]))

    legacy = runner.validate_config(read_config("ours"))
    assert legacy["optimizer"] == "Adam" and legacy["scheduler"] == "none"
    assert runner.epoch_lr(1, legacy) == runner.epoch_lr(100, legacy) == legacy["lr"]


@pytest.mark.parametrize(("field", "value"), [
    ("optimizer", "SGD"), ("scheduler", "step"),
    ("warmup_epochs", 0), ("warmup_epochs", True), ("warmup_epochs", 100),
    ("min_lr", -1e-6), ("min_lr", .001),
    ("weight_decay", -1.), ("weight_decay", float("inf")),
])
def test_invalid_optimizer_and_scheduler_settings_are_rejected(field, value):
    config = read_config()
    config["training"][field] = value
    with pytest.raises(ValueError, match=field):
        runner.validate_config(config)


class TinySplit(Dataset):
    split_ids = {"train": list(range(1, 9)), "val": [11, 12], "test": [21, 22]}

    def __init__(self, split):
        self.patch_ids = self.split_ids[split]
        self.protocol = SimpleNamespace(fingerprint="synthetic-protocol", folds_for=self.folds_for)
        self.metadata = SimpleNamespace(sha256="synthetic-metadata", ids_for_folds=self.ids_for_folds)

    @staticmethod
    def folds_for(_fold, split):
        return split

    def ids_for_folds(self, split):
        return self.split_ids[split]

    def __len__(self):
        return len(self.patch_ids)

    def __getitem__(self, index):
        patch = self.patch_ids[index]
        values = torch.arange(32, dtype=torch.float32).reshape(2, 4, 4) / 32
        label = (torch.arange(16).reshape(4, 4) + patch) % 4
        label[0, 0] = -100
        return {"image": values * patch / 8, "label": label, "patch_id": patch}


def make_tiny_loader(config, _data_root, _fold, split, **kwargs):
    return DataLoader(TinySplit(split), batch_size=config["training"]["batch_size"],
                      shuffle=split == "train", num_workers=kwargs["num_workers"],
                      generator=torch.Generator().manual_seed(123))


class TinySegmentationModel(nn.Module):
    def __init__(self, _config):
        super().__init__()
        self.dropout = nn.Dropout(.3)
        self.head = nn.Conv2d(2, 19, 1)

    def forward(self, batch):
        return {"logits": self.head(self.dropout(batch["image"]))}


def run_tiny(config_path, run_dir, *, epochs=7, resume=None, stop=None):
    options = ["--config", str(config_path), "--run-dir", str(run_dir), "--data-root",
               str(run_dir.parent), "--device", "cpu", "--epochs", str(epochs), "--num-workers", "0"]
    if resume is not None:
        options.extend(["--resume", str(resume)])
    args = runner.build_parser().parse_args(options)
    return runner.run_training(args, model_factory=TinySegmentationModel,
                               loader_factory=make_tiny_loader, stop_requested=stop)


def test_interrupted_training_resume_replays_epoch_and_preserves_lr(tmp_path):
    config_path = PROJECT / "configs/ours_v21.json"
    uninterrupted = tmp_path / "uninterrupted"
    interrupted = tmp_path / "interrupted"
    assert run_tiny(config_path, uninterrupted)["last_epoch_completed"] == 7
    last_path = interrupted / "last.pt"
    checks_after_commit = 0

    def interrupt_mid_epoch():
        nonlocal checks_after_commit
        if last_path.is_file():
            checks_after_commit += 1
        # Enter the next epoch, then stop after its first uncommitted update.
        return checks_after_commit >= 2

    stopped = run_tiny(config_path, interrupted, stop=interrupt_mid_epoch)
    assert stopped["status"] == "stopped" and stopped["last_complete_epoch"] == 1
    first = load_checkpoint(last_path)
    assert first["global_step"] == 2
    assert first["optimizer_state"]["param_groups"][0]["lr"] == pytest.approx(1e-4)
    assert first["optimizer_state"]["param_groups"][0]["weight_decay"] == pytest.approx(1e-4)
    assert first["run_identity"]["experiment"] == "v21_pastis_final"
    assert first["run_identity"]["model_variant"] == "v21"
    assert first["run_identity"]["loss"] == {"dice_weight": .5}
    assert first["run_identity"]["smoke_run"] is True

    done = run_tiny(config_path, interrupted, resume="auto")
    assert done["status"] == "trained" and done["last_epoch_completed"] == 7
    expected = load_checkpoint(uninterrupted / "last.pt")
    result = load_checkpoint(last_path)
    assert expected["global_step"] == result["global_step"] == 14
    assert expected["best_epoch"] == result["best_epoch"]
    expected_rates = [runner.epoch_lr(n, read_config()["training"]) for n in range(1, 8)]
    assert [row["lr"] for row in expected["history"]] == pytest.approx(expected_rates)
    assert [row["lr"] for row in result["history"]] == pytest.approx(expected_rates)
    for name, tensor in expected["model_state"].items():
        torch.testing.assert_close(result["model_state"][name], tensor, atol=0, rtol=0)
    progress = json.loads((interrupted / "progress.json").read_text(encoding="utf-8"))
    assert progress["lr"] == pytest.approx(expected_rates[-1])

    changed = copy.deepcopy(read_config())
    changed["training"]["seed"] = 2
    changed_path = tmp_path / "changed.json"
    changed_path.write_text(json.dumps(changed), encoding="utf-8")
    provenance = (interrupted / "run_config.json").read_bytes()
    with pytest.raises(ValueError, match="Checkpoint identity mismatch"):
        run_tiny(changed_path, interrupted, resume="auto")
    assert (interrupted / "run_config.json").read_bytes() == provenance


def test_one_epoch_budget_uses_v21_warmup_and_legacy_checkpoint_is_rejected(tmp_path):
    updated = PROJECT / "configs/ours_v21.json"
    legacy = tmp_path / "legacy"
    assert run_tiny(PROJECT / "configs/ours.json", legacy, epochs=1)["status"] == "trained"
    with pytest.raises(ValueError, match="Checkpoint identity mismatch"):
        run_tiny(updated, tmp_path / "incompatible", epochs=1, resume=legacy / "last.pt")

    preflight = tmp_path / "preflight"
    assert run_tiny(updated, preflight, epochs=1)["status"] == "trained"
    resumed = load_checkpoint(preflight / "last.pt")
    assert resumed["epoch"] == 1 and resumed["global_step"] == 2
    assert resumed["history"][0]["lr"] == pytest.approx(1e-4)
    assert resumed["resolved_config"]["smoke_run"] is True
