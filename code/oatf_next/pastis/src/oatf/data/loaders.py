"""Build data loaders using the same frozen contract as the dataset."""

from __future__ import annotations

from pathlib import Path
import random
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from oatf.protocol import Protocol
from .collate import pastis_collate
from .metadata import MODALITIES
from .pastis_adapter import PASTISAdapter


def seed_worker(worker_id: int) -> None:
    """Give each DataLoader worker reproducible Python and NumPy randomness.

    PyTorch has already assigned a distinct initial seed to each worker. This
    top-level function also works with Windows' spawned worker processes.
    """
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_dataloader(
    root: str | Path,
    experiment_fold: int,
    split: str,
    normalization_dir: str | Path,
    *,
    modalities: Sequence[str] = MODALITIES,
    protocol: Protocol | None = None,
    num_workers: int | None = None,
    missing_scenario: str = "none",
    missing_config=None,
    missing_manifest: str | Path | None = None,
    missing_seed: int | None = None,
) -> DataLoader:
    """Build a CPU loader; validation/test are ordered and never lose a tail.

    The caller controls model/device setup. Calling this function starts no
    training, moves no tensors to a GPU and enables no pinned-memory buffers.
    Training shuffle progresses normally across epochs; constructing a new
    loader resets its independent generator to the protocol seed.
    """
    protocol = protocol if protocol is not None else Protocol.from_file()
    protocol.folds_for(experiment_fold, split)  # Validate before looking for files.
    training = protocol.config["training"]
    batch_size = training["batch_size"]
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("Protocol training.batch_size must be a positive integer")
    if num_workers is None:
        num_workers = training.get("num_workers_local", 0)
    if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError("num_workers must be a non-negative integer; use 0 for local debugging")
    seed = training["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Protocol training.seed must be a non-negative integer")
    if not isinstance(training["shuffle"], bool) or training["drop_last"] is not False:
        raise ValueError("Protocol shuffle must be boolean and drop_last must be false")
    normalization_path = Path(normalization_dir) / f"fold_{experiment_fold}.json"
    if not normalization_path.is_file():
        raise FileNotFoundError(f"Train-only normalization is missing: {normalization_path}. "
                                "Run tools/fit_normalization.py before building a training/evaluation loader.")
    dataset = PASTISAdapter(
        root,
        experiment_fold,
        split,
        normalization_path,
        modalities=modalities,
        protocol=protocol,
    )
    if missing_scenario != "none" or missing_manifest is not None:
        from .missing_dataset import MissingDataset

        dataset = MissingDataset(
            dataset, config=missing_config, scenario=missing_scenario,
            manifest_path=missing_manifest, seed=missing_seed,
        )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training["shuffle"] if split == "train" else False,
        drop_last=False,
        num_workers=num_workers,
        collate_fn=pastis_collate,
        generator=generator,
        worker_init_fn=seed_worker,
        pin_memory=False,
    )
