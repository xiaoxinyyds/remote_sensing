"""Apply date-only missing-observation plans to the unified PASTIS interface.

Evaluation uses a frozen, verified manifest. Training derives each plan from
patch ID and epoch, so shuffling and worker scheduling cannot change it.
Audit fields stay in the manifest; models receive only current observations.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from oatf.protocol import canonical_sha256
from .metadata import MODALITIES
from .missing_schedule import GENERATOR_VERSION, MissingConfig, generate_plan, observed_statistics


def _nonnegative_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


class MissingDataset(Dataset):
    """Wrap a unified dataset without modifying its samples or raw files.

    Empty image series are legitimate missing inputs, represented as T=0 here.
    ``pastis_collate`` turns them into masked placeholders, never observations.
    A future model must select its missing-token/fallback branch whenever
    ``modality_present=False``; ordinary all-masked Attention is not safe.
    """

    def __init__(self, dataset, *, config=None, scenario="none", manifest_path=None, seed=None):
        self.base_dataset = dataset
        self.config = config if isinstance(config, MissingConfig) else MissingConfig.from_file(config)
        self.protocol = dataset.protocol
        self.metadata = dataset.metadata
        self.experiment_fold = dataset.experiment_fold
        self.split = dataset.split
        self.records = dataset.records
        self.patch_ids = dataset.patch_ids
        self.modalities = dataset.modalities
        self.seed = _nonnegative_integer(self.config.seed if seed is None else seed, "seed")
        if scenario not in self.config.scenarios:
            raise ValueError(f"Unknown missing scenario {scenario!r}; choose from {tuple(self.config.scenarios)}")
        self.scenario_name = scenario
        self.scenario = self.config.scenarios[scenario]
        if self.config.base_protocol_fingerprint != self.protocol.fingerprint:
            raise ValueError("Missing config belongs to another base protocol")
        if self.config.reference_date != dataset.reference_date:
            raise ValueError("Missing config and dataset use different date reference days")
        self.epoch = 0 if self.split == "train" else None
        if self.split == "train" and manifest_path is not None:
            raise ValueError("Training uses epoch-dependent plans; evaluation manifest cannot be used for train")
        if self.split != "train" and scenario != "none" and manifest_path is None:
            raise ValueError("Validation/test missingness requires a frozen manifest_path")
        self.manifest_path = Path(manifest_path) if manifest_path is not None else None
        self._plans = None
        self.manifest_fingerprint = None
        if self.manifest_path is not None:
            self._load_manifest()

    def __len__(self):
        return len(self.base_dataset)

    def set_epoch(self, epoch):
        """Call before creating the training loader's iterator each epoch.

        Workers are recreated each iteration (persistent_workers=False in the
        loader), so the updated epoch is copied to all worker processes.
        """
        epoch = _nonnegative_integer(epoch, "epoch")
        if self.split != "train":
            raise ValueError("Validation/test masks are frozen; set_epoch is training-only")
        self.epoch = epoch

    def _make_plan(self, record, epoch):
        return generate_plan(
            record.dates,
            patch_id=record.patch_id,
            experiment_fold=self.experiment_fold,
            scenario=self.scenario,
            seed=self.seed,
            window=self.config.window,
            anchors=self.config.anchors,
            epoch=epoch,
        )

    def _load_manifest(self):
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("Missingness manifest must be a JSON object")
        content = {key: value for key, value in manifest.items() if key != "manifest_fingerprint"}
        if manifest.get("manifest_fingerprint") != canonical_sha256(content):
            raise ValueError("Missingness manifest fingerprint mismatch")
        expected = {
            "schema_version": 1,
            "generator_version": GENERATOR_VERSION,
            "experiment_fold": self.experiment_fold,
            "split": self.split,
            "scenario": self.scenario.as_dict(),
            "seed": self.seed,
            "protocol_fingerprint": self.protocol.fingerprint,
            "missing_config_fingerprint": self.config.fingerprint,
            "metadata_sha256": self.metadata.sha256,
            "patch_ids": list(self.patch_ids),
            "patch_ids_sha256": canonical_sha256(list(self.patch_ids)),
        }
        for field, value in expected.items():
            if manifest.get(field) != value:
                raise ValueError(f"Missingness manifest {field} mismatch")
        plans = manifest.get("plans")
        if not isinstance(plans, dict) or set(plans) != {str(pid) for pid in self.patch_ids}:
            raise ValueError("Missingness manifest must cover exactly the full dataset split")
        # Recomputing dates-only plans verifies index bounds, source dates,
        # actual deletion statistics, and the complete deterministic identity.
        for record in self.records:
            if plans[str(record.patch_id)] != self._make_plan(record, None):
                raise ValueError(f"Missingness manifest plan mismatch for patch {record.patch_id}")
        self._plans = plans
        self.manifest_fingerprint = manifest["manifest_fingerprint"]

    def get_plan(self, item):
        """Return an audit copy for reports, not for model/gate inputs."""
        record = self.records[item]
        if self._plans is not None:
            return copy.deepcopy(self._plans[str(record.patch_id)])
        return self._make_plan(record, self.epoch)

    def __getitem__(self, item):
        source = self.base_dataset[item]
        plan = self.get_plan(item)
        sample = dict(source)
        sample["modality_present"] = torch.zeros(len(MODALITIES), dtype=torch.bool)
        visible_stats = {}
        for modality in self.modalities:
            key = modality.lower()
            source_dates = source[f"dates_{key}"]
            if source_dates.tolist() != plan["source_dates"][modality]:
                raise ValueError(f"patch {source['patch_id']}/{modality}: sample dates differ from missingness plan")
            indices = torch.tensor(plan["keep_indices"][modality], dtype=torch.int64)
            # index_select creates independent tensors even for the none plan,
            # keeping teacher/full-observation source samples untouched.
            sample[key] = source[key].index_select(0, indices)
            sample[f"dates_{key}"] = source_dates.index_select(0, indices)
            sample[f"mask_{key}"] = source[f"mask_{key}"].index_select(0, indices)
            present = len(indices) > 0
            sample["modality_present"][MODALITIES.index(modality)] = present
            visible_stats[key] = observed_statistics(
                sample[f"dates_{key}"].tolist(), window=self.config.window, anchors=self.config.anchors
            )
        sample["observation_stats"] = visible_stats
        sample["missing_scenario"] = self.scenario_name
        sample["missing_plan_id"] = plan["identity_sha256"]
        return sample
