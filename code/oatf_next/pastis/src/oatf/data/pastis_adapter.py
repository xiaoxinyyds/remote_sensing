"""PASTIS-R semantic samples under the frozen OATF experimental protocol.

Data layout and semantic target selection follow the MIT-licensed reference
VSainteuf/pastis-benchmark/code/dataloader.py. This independent reader avoids
its implicit normalization and date-presence-table behavior. See THIRD_PARTY
documentation in the project for the exact source and attribution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from oatf.protocol import Protocol
from .metadata import CHANNELS, MODALITIES, load_metadata


class PASTISAdapter(Dataset):
    """Return one patch with independent S2/S1A/S1D time axes.

    ``normalize=False`` is an explicit raw-data debugging option, not the
    training protocol. Normal training requires a train-only statistics file.
    Tensors remain on the CPU; the training loop controls transfer to a GPU.
    """

    def __init__(
        self,
        root: str | Path,
        experiment_fold: int,
        split: str,
        normalization_path: str | Path | None = None,
        *,
        modalities: Sequence[str] = MODALITIES,
        normalize: bool = True,
        protocol: Protocol | None = None,
    ):
        super().__init__()
        self.root = Path(root)
        self.protocol = protocol if protocol is not None else Protocol.from_file()
        self.experiment_fold = experiment_fold
        self.split = split
        self.sample_folds = tuple(self.protocol.folds_for(experiment_fold, split))
        self.modalities = tuple(modalities)
        if not self.modalities or len(set(self.modalities)) != len(self.modalities):
            raise ValueError("modalities must be non-empty and contain no duplicates")
        if not set(self.modalities).issubset(MODALITIES):
            raise ValueError(f"Unknown modality; choose from {MODALITIES}")
        data_config = self.protocol.config.get("data", {})
        self.reference_date = data_config.get("reference_date", "2018-09-01")
        spatial = data_config.get("spatial_size", 128)
        self.spatial_size = (spatial, spatial) if isinstance(spatial, int) else tuple(spatial)
        if len(self.spatial_size) != 2 or any(not isinstance(s, int) or s <= 0 for s in self.spatial_size):
            raise ValueError("protocol data.spatial_size must be a positive integer or [H,W]")
        self.channels = dict(data_config.get("channels", CHANNELS))
        self.metadata = load_metadata(self.root, self.reference_date)
        if self.metadata.sha256 != self.protocol.metadata_sha256:
            raise ValueError("metadata SHA256 does not match the frozen protocol; check dataset version")
        self.metadata_sha256 = self.metadata.sha256
        self.records = tuple(r for r in self.metadata.records if r.fold in self.sample_folds)
        self.patch_ids = tuple(r.patch_id for r in self.records)
        if not self.records:
            raise ValueError(f"No patches in {split} folds {self.sample_folds}")
        self.normalizer = None
        if normalize:
            if normalization_path is None:
                raise ValueError("Training requires normalization_path; fit train-only statistics first. "
                                 "Use normalize=False only to inspect raw data.")
            from .normalization import TrainOnlyNormalizer

            training_ids = self.metadata.ids_for_folds(self.protocol.folds_for(experiment_fold, "train"))
            self.normalizer = TrainOnlyNormalizer(
                normalization_path,
                expected_training_ids=training_ids,
                metadata_sha256=self.metadata.sha256,
                experiment_fold=experiment_fold,
                protocol_fingerprint=self.protocol.fingerprint,
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, item: int) -> dict:
        record = self.records[item]
        patch_id = record.patch_id
        target_path = self.root / "ANNOTATIONS" / f"TARGET_{patch_id}.npy"
        target = np.load(target_path, allow_pickle=False)
        # PASTIS-R TARGET contains multiple annotation planes. Only plane zero
        # is the semantic class map; the other planes can contain IDs > 19.
        if target.ndim == 3 and target.shape[0] >= 1:
            target = target[0]
        if target.shape != self.spatial_size:
            raise ValueError(f"patch {patch_id}: target shape {target.shape} != {self.spatial_size}")
        target_is_real = np.issubdtype(target.dtype, np.integer) or np.issubdtype(target.dtype, np.floating)
        if not target_is_real or not np.isfinite(target).all():
            raise ValueError(f"patch {patch_id}: target must contain finite integer labels")
        if not np.equal(target, np.floor(target)).all() or ((target < 0) | (target > 19)).any():
            raise ValueError(f"patch {patch_id}: expected semantic labels 0..19")
        label = target.astype(np.int64, copy=True)
        label[label == 19] = -100
        sample = {
            "label": torch.from_numpy(label),
            "patch_id": patch_id,
            "fold": record.fold,
            "modality_present": torch.tensor([m in self.modalities for m in MODALITIES], dtype=torch.bool),
        }
        for modality in self.modalities:
            key = modality.lower()
            path = self.root / f"DATA_{modality}" / f"{modality}_{patch_id}.npy"
            array = np.load(path, allow_pickle=False)
            expected_t = len(record.dates[modality])
            expected_shape = (expected_t, self.channels[modality], *self.spatial_size)
            if array.shape != expected_shape:
                raise ValueError(f"patch {patch_id}/{modality}: image shape {array.shape} != {expected_shape}; "
                                 "check date/frame count and channel layout")
            input_is_real = np.issubdtype(array.dtype, np.integer) or np.issubdtype(array.dtype, np.floating)
            if not input_is_real or not np.isfinite(array).all():
                raise ValueError(f"patch {patch_id}/{modality}: non-numeric, NaN or Inf input")
            order = record.frame_order[modality]
            if order != tuple(range(expected_t)):
                array = array[list(order)]
            image = torch.from_numpy(np.asarray(array, dtype=np.float32, order="C"))
            if array.dtype != np.float32 and not bool(torch.isfinite(image).all()):
                raise ValueError(f"patch {patch_id}/{modality}: values overflow float32")
            if self.normalizer is not None:
                image = self.normalizer(image, modality)
            sample[key] = image
            sample[f"dates_{key}"] = torch.tensor(record.dates[modality], dtype=torch.int64)
            sample[f"mask_{key}"] = torch.ones(expected_t, dtype=torch.bool)
        return sample
