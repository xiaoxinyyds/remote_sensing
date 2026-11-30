"""Deterministic missing-input training views and frozen evaluation inputs.

The old protocol object authenticates preprocessing and train-only statistics.
The execution batch size is taken from the new experiment configuration and
must be recorded separately by its runner; changing it does not refit norms.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from numbers import Integral, Real
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from oatf.data.collate import pastis_collate
from oatf.data.loaders import seed_worker
from oatf.data.metadata import MODALITIES
from oatf.data.missing_dataset import MissingDataset
from oatf.data.missing_schedule import MissingConfig, generate_plan
from oatf.data.pastis_adapter import PASTISAdapter
from oatf.protocol import Protocol, canonical_sha256


PROJECT = Path(__file__).resolve().parents[3]
MIXTURE_VERSION = "oatf_train_mixture_v1"
ORBIT_GENERATOR_VERSION = "oatf_orbit_missing_v1"
ORBIT_SCENARIOS = {"s1a_missing": "S1A", "s1d_missing": "S1D"}


def project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT / path


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _config_missing(config):
    data = config.get("data", {})
    return MissingConfig.from_file(project_path(data.get("missing_config", "configs/missing_v1.json")))


def resolve_manifest_path(config, fold, split, scenario="none") -> Path:
    """Resolve the shipped exact layout, including a frozen `none` condition."""
    if split not in ("val", "test"):
        raise ValueError("Frozen missing manifests apply only to val or test")
    fold = _integer(fold, "fold", 1)
    if fold not in range(1, 6):
        raise ValueError("fold must be 1..5")
    missing = _config_missing(config)
    if scenario not in missing.scenarios and scenario not in ORBIT_SCENARIOS:
        raise ValueError(f"Unknown missing scenario: {scenario!r}")
    seed = _integer(config.get("evaluation", {}).get("mask_seed", missing.seed), "evaluation mask_seed")
    root = project_path(config.get("data", {}).get("manifest_root", "assets/missing_v1/manifests"))
    if scenario in ORBIT_SCENARIOS:
        configured = config.get("data", {}).get("orbit_manifest_root")
        root = project_path(configured) if configured is not None else root.parent / "orbit_manifests"
    path = root / f"fold_{fold}" / split / f"{scenario}_seed_{seed}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Frozen evaluation manifest is missing: {path}")
    return path


def apply_plan(sample: dict, plan: dict) -> dict:
    """Select paired frames/dates without passing any deletion oracle onward.

    Returned fields are a strict whitelist. The raw plan, original observation
    counts, deleted dates and even the synthetic scenario name stay outside
    the student input. `get_plan` remains available as a separate audit API.
    """
    if not isinstance(plan, dict) or "source_dates" not in plan or "keep_indices" not in plan:
        raise ValueError("A missing-input plan must contain source_dates and keep_indices")
    result = {"label": sample["label"].clone(), "patch_id": sample["patch_id"], "fold": sample["fold"],
              "modality_present": torch.zeros(len(MODALITIES), dtype=torch.bool)}
    for position, modality in enumerate(MODALITIES):
        key = modality.lower()
        if key not in sample:
            continue
        images, dates, mask = sample[key], sample[f"dates_{key}"], sample[f"mask_{key}"]
        if dates.ndim != 1 or mask.dtype != torch.bool or mask.shape != dates.shape or images.shape[0] != len(dates):
            raise ValueError(f"{modality}: images, dates and mask do not describe the same frames")
        if not bool(mask.all()):
            raise ValueError("apply_plan expects unpadded samples containing real observations only")
        if modality not in plan["source_dates"] or dates.tolist() != plan["source_dates"][modality]:
            raise ValueError(f"patch {sample['patch_id']}/{modality}: source dates differ from plan")
        raw = plan["keep_indices"].get(modality)
        if not isinstance(raw, (list, tuple)) or any(isinstance(i, bool) or not isinstance(i, Integral) for i in raw):
            raise ValueError(f"{modality}: keep_indices must be integer indices")
        kept = [int(i) for i in raw]
        if kept != sorted(set(kept)) or any(i < 0 or i >= len(dates) for i in kept):
            raise ValueError(f"{modality}: keep_indices must be unique, ordered and in bounds")
        indices = torch.tensor(kept, dtype=torch.int64)
        result[key] = images.index_select(0, indices)
        result[f"dates_{key}"] = dates.index_select(0, indices)
        result[f"mask_{key}"] = mask.index_select(0, indices)
        result["modality_present"][position] = bool(kept)
    return result


class MixedMissingDataset(Dataset):
    """Pick a reproducible training condition from patch/epoch/fold/seed.

    The experiment name is deliberately absent from the sampling identity:
    ordinary-gate and gap-gate controls see exactly the same missing views.
    """

    def __init__(self, dataset, *, missing_config=None, augmentation=None, teacher=False):
        if dataset.split != "train":
            raise ValueError("MixedMissingDataset is training-only")
        if not isinstance(teacher, bool):
            raise ValueError("teacher must be boolean")
        self.base_dataset = dataset
        self.config = missing_config if isinstance(missing_config, MissingConfig) else MissingConfig.from_file(missing_config)
        self.protocol, self.metadata = dataset.protocol, dataset.metadata
        self.records, self.patch_ids = dataset.records, dataset.patch_ids
        self.experiment_fold, self.split = dataset.experiment_fold, dataset.split
        self.modalities = dataset.modalities
        self.reference_date = dataset.reference_date
        if self.config.base_protocol_fingerprint != self.protocol.fingerprint:
            raise ValueError("Missing-input configuration and preprocessing protocol differ")
        if self.config.reference_date != dataset.reference_date:
            raise ValueError("Missing-input configuration and dataset date references differ")
        augmentation = dict(augmentation or {})
        self.enabled = augmentation.get("enabled", False)
        if not isinstance(self.enabled, bool):
            raise ValueError("augmentation.enabled must be boolean")
        self.seed = _integer(augmentation.get("seed", self.config.seed), "augmentation seed")
        self.teacher = teacher
        self.epoch = 0
        scenarios = augmentation.get("scenarios", ["none"]) if self.enabled else ["none"]
        weights = augmentation.get("weights", [1.0] * len(scenarios)) if self.enabled else [1.0]
        if not isinstance(scenarios, (list, tuple)) or not scenarios or any(not isinstance(s, str) for s in scenarios):
            raise ValueError("augmentation.scenarios must be a non-empty sequence of names")
        if len(set(scenarios)) != len(scenarios) or any(s not in self.config.scenarios for s in scenarios):
            raise ValueError("Training mixture contains repeated or unknown scenarios")
        if not isinstance(weights, (list, tuple)) or len(weights) != len(scenarios):
            raise ValueError("augmentation.weights must match scenarios")
        if any(isinstance(w, bool) or not isinstance(w, Real) or not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError("Mixture weights must be finite non-negative numbers")
        exact = [Fraction(str(w)) for w in weights]
        denominator = math.lcm(*(v.denominator for v in exact))
        self._weights = [v.numerator * (denominator // v.denominator) for v in exact]
        self._total_weight = sum(self._weights)
        if self._total_weight <= 0:
            raise ValueError("At least one training mixture weight must be positive")
        self.scenario_names = tuple(scenarios)

    def __len__(self):
        return len(self.base_dataset)

    def set_epoch(self, epoch):
        self.epoch = _integer(epoch, "epoch")

    def scenario_for(self, patch_id):
        identity = {"version": MIXTURE_VERSION, "fold": self.experiment_fold,
                    "patch_id": _integer(patch_id, "patch_id"), "epoch": self.epoch, "seed": self.seed}
        # Exact rational weights and rejection avoid platform float rounding
        # and modulo bias when choosing a finite categorical condition.
        domain = 1 << 256
        cutoff = domain - domain % self._total_weight
        counter = 0
        while True:
            payload = json.dumps({**identity, "counter": counter}, sort_keys=True, separators=(",", ":")).encode()
            value = int.from_bytes(hashlib.sha256(payload).digest(), "big")
            if value < cutoff:
                ticket = value % self._total_weight
                break
            counter += 1
        cumulative = 0
        for name, weight in zip(self.scenario_names, self._weights):
            cumulative += weight
            if ticket < cumulative:
                return name
        raise AssertionError("Categorical selection did not terminate")

    def get_plan(self, item):
        record = self.records[item]
        return generate_plan(record.dates, patch_id=record.patch_id, experiment_fold=self.experiment_fold,
                             scenario=self.config.scenarios[self.scenario_for(record.patch_id)], seed=self.seed,
                             window=self.config.window, anchors=self.config.anchors, epoch=self.epoch)

    def __getitem__(self, item):
        full = self.base_dataset[item]
        student = apply_plan(full, self.get_plan(item))
        return {"student": student, "teacher": full} if self.teacher else student


class FrozenMissingDataset(MissingDataset):
    """Keep the existing strict manifest authentication; sanitize model input."""
    def __getitem__(self, item):
        return apply_plan(self.base_dataset[item], self.get_plan(item))


class FrozenTrackMissingDataset(Dataset):
    """Authenticate a single-track removal recipe against the frozen clean view.

    The original missingness generator stays unchanged. This supplemental
    manifest explicitly binds the fold, split, IDs and clean manifest, then
    removes all observations of exactly one named SAR orbit.
    """

    def __init__(self, none_dataset, *, scenario, manifest_path, seed):
        if scenario not in ORBIT_SCENARIOS:
            raise ValueError("Single-track evaluation requires s1a_missing or s1d_missing")
        if (none_dataset.split not in ("val", "test")
                or getattr(none_dataset, "scenario_name", None) != "none"
                or not getattr(none_dataset, "manifest_fingerprint", None)):
            raise ValueError("Track removal must start from an authenticated evaluation none manifest")
        self.base_dataset = none_dataset
        self.protocol, self.metadata = none_dataset.protocol, none_dataset.metadata
        self.records, self.patch_ids = none_dataset.records, none_dataset.patch_ids
        self.experiment_fold, self.split = none_dataset.experiment_fold, none_dataset.split
        self.modalities, self.config = none_dataset.modalities, none_dataset.config
        self.reference_date = none_dataset.base_dataset.reference_date
        self.scenario_name, self.dropped_modality = scenario, ORBIT_SCENARIOS[scenario]
        self.seed = _integer(seed, "single-track evaluation seed")
        self.manifest_path = Path(manifest_path)
        recipe = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if not isinstance(recipe, dict):
            raise ValueError("Single-track manifest must be an object")
        content = {k: v for k, v in recipe.items() if k != "manifest_fingerprint"}
        if recipe.get("manifest_fingerprint") != canonical_sha256(content):
            raise ValueError("Single-track manifest fingerprint mismatch")
        expected = {"schema_version": 1, "generator_version": ORBIT_GENERATOR_VERSION,
                    "experiment_fold": self.experiment_fold, "split": self.split, "scenario": scenario,
                    "dropped_modality": self.dropped_modality, "seed": self.seed,
                    "base_none_manifest_fingerprint": none_dataset.manifest_fingerprint,
                    "metadata_sha256": self.metadata.sha256,
                    "protocol_fingerprint": self.protocol.fingerprint,
                    "patch_ids_sha256": canonical_sha256(list(self.patch_ids)),
                    "operation": "remove_all_observations_of_named_orbit"}
        if set(content) != set(expected):
            raise ValueError("Single-track manifest fields differ from the frozen recipe schema")
        for name, value in expected.items():
            if content[name] != value:
                raise ValueError(f"Single-track manifest {name} mismatch")
        self.manifest_fingerprint = recipe["manifest_fingerprint"]
        self.base_none_manifest_fingerprint = none_dataset.manifest_fingerprint

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, item):
        sample = self.base_dataset[item]
        key = self.dropped_modality.lower()
        result = dict(sample)
        result[key] = sample[key][:0].clone()
        result[f"dates_{key}"] = sample[f"dates_{key}"][:0].clone()
        result[f"mask_{key}"] = sample[f"mask_{key}"][:0].clone()
        result["modality_present"] = sample["modality_present"].clone()
        result["modality_present"][MODALITIES.index(self.dropped_modality)] = False
        return result


def collate_views(samples):
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    paired = ["student" in sample or "teacher" in sample for sample in samples]
    if any(paired):
        if not all(paired) or any(set(sample) != {"student", "teacher"} for sample in samples):
            raise ValueError("A distillation batch must have matching student and teacher views")
        for sample in samples:
            if sample["student"]["patch_id"] != sample["teacher"]["patch_id"]:
                raise ValueError("Teacher/student patch IDs differ")
            if not torch.equal(sample["student"]["label"], sample["teacher"]["label"]):
                raise ValueError("Teacher/student labels differ")
        return {"student": pastis_collate([s["student"] for s in samples]),
                "teacher": pastis_collate([s["teacher"] for s in samples])}
    return pastis_collate(samples)


def build_loader(config, data_root, fold, split, scenario="none", teacher=False, num_workers=None):
    """Build one ordered/full-coverage split, never enabling persistent workers."""
    if split not in ("train", "val", "test"):
        raise ValueError("split must be train, val or test")
    if not isinstance(teacher, bool) or (teacher and split != "train"):
        raise ValueError("Teacher views are allowed only during training")
    data, training = config.get("data", {}), config["training"]
    protocol = Protocol.from_file(project_path(data.get("protocol_path", "configs/protocol_v1_1.json")))
    protocol.folds_for(fold, split)
    batch_size = _integer(training["batch_size"], "training.batch_size", 1)
    seed = _integer(training["seed"], "training.seed")
    workers = _integer(training.get("num_workers", 2) if num_workers is None else num_workers, "num_workers")
    base = PASTISAdapter(data_root, fold, split,
                         project_path(data.get("normalization_dir", "assets/normalization")) / f"fold_{fold}.json",
                         protocol=protocol)
    missing = _config_missing(config)
    if split == "train":
        if scenario != "none":
            raise ValueError("Training scenarios come from augmentation.scenarios, not evaluation overrides")
        augmentation = config.get("augmentation", {"enabled": False})
        dataset = MixedMissingDataset(base, missing_config=missing, augmentation=augmentation, teacher=teacher)
    else:
        path = resolve_manifest_path(config, fold, split, scenario)
        seed_eval = _integer(config.get("evaluation", {}).get("mask_seed", missing.seed), "evaluation mask_seed")
        if scenario in ORBIT_SCENARIOS:
            none = FrozenMissingDataset(base, config=missing, scenario="none",
                                         manifest_path=resolve_manifest_path(config, fold, split, "none"), seed=seed_eval)
            dataset = FrozenTrackMissingDataset(none, scenario=scenario, manifest_path=path, seed=seed_eval)
        else:
            dataset = FrozenMissingDataset(base, config=missing, scenario=scenario, manifest_path=path, seed=seed_eval)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size,
                      shuffle=bool(protocol.config["training"]["shuffle"]) if split == "train" else False,
                      drop_last=False, num_workers=workers, collate_fn=collate_views,
                      generator=generator, worker_init_fn=seed_worker,
                      pin_memory=False, persistent_workers=False)
