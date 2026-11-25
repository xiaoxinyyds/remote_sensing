"""Machine-readable experiment contract, shared by every data split."""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import date
from pathlib import Path

DEFAULT_PROTOCOL = Path(__file__).resolve().parents[2] / "configs" / "protocol_v1_1.json"


def canonical_sha256(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Protocol:
    def __init__(self, config: dict):
        self._config = copy.deepcopy(config)
        self._validate()

    @classmethod
    def from_file(cls, path=None):
        return cls(json.loads(Path(path or DEFAULT_PROTOCOL).read_text(encoding="utf-8")))

    @property
    def config(self):
        # Callers cannot mutate a frozen contract by changing a returned dict.
        return copy.deepcopy(self._config)

    @property
    def fingerprint(self):
        return canonical_sha256(self._config)

    @property
    def metadata_sha256(self):
        return self._config["data"]["metadata_sha256"]

    def folds_for(self, experiment_fold: int, split: str):
        if isinstance(experiment_fold, bool) or not isinstance(experiment_fold, int) or experiment_fold not in range(1, 6):
            raise ValueError("experiment_fold must be an integer from 1 to 5")
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val or test")
        return list(self._config["splits"][str(experiment_fold)][split])

    def _validate(self):
        c = self._config
        if not isinstance(c.get("protocol_id"), str):
            raise ValueError("protocol_id is required")
        d = c["data"]
        if len(d["metadata_sha256"]) != 64:
            raise ValueError("metadata_sha256 must identify the exact metadata file")
        date.fromisoformat(d["reference_date"])
        if isinstance(d["spatial_size"], bool) or not isinstance(d["spatial_size"], int) or d["spatial_size"] <= 0 or d["channels"] != {"S2": 10, "S1A": 3, "S1D": 3}:
            raise ValueError("Invalid spatial size or channel specification")
        if d["temporal_sampling"] != "all_original_observations" or d["interpolation"] != "none":
            raise ValueError("v1 preserves original observation dates and all frames")
        if c["labels"]["valid_ids"] != list(range(19)) or c["labels"]["raw_void_id"] != 19:
            raise ValueError("v1 uses raw classes 0..18 and raw void=19")
        if c["labels"]["num_classes"] != 19 or c["labels"]["ignore_index"] != -100:
            raise ValueError("v1 uses 19 logits and ignore_index=-100")
        if c["normalization"]["method"] != "train_only_population":
            raise ValueError("v1 requires train-only population statistics")
        for f in range(1, 6):
            split = c["splits"][str(f)]
            groups = [split[k] for k in ("train", "val", "test")]
            if list(map(len, groups)) != [3, 1, 1] or sorted(sum(groups, [])) != [1, 2, 3, 4, 5]:
                raise ValueError(f"Overlapping/incomplete split for experiment fold {f}")
            if groups != [[(f - 1 + i) % 5 + 1 for i in range(3)], [(f + 2) % 5 + 1], [(f + 3) % 5 + 1]]:
                raise ValueError(f"Experiment fold {f} is not the official cyclic split")
        for k in ("validation_shuffle", "validation_drop_last", "test_shuffle", "test_drop_last"):
            if c["training"][k]:
                raise ValueError("Evaluation must be ordered and include every patch")
