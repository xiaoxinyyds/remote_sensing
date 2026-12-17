"""Deterministic, date-based artificial missing-observation plans.

This module operates on dates and indices only. It never reads image values,
labels or quality masks, and never mutates an original sample. Reproducible
plans use SHA256 identities rather than process-salted ``hash`` or global RNG.
Frozen evaluation manifests remain the authoritative cross-environment record.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import date
import hashlib
import json
import math
from numbers import Integral, Real
from pathlib import Path
import re
from typing import Mapping, Sequence

from oatf.protocol import canonical_sha256


GENERATOR_VERSION = "oatf_missing_v1"
MODALITIES = ("S2", "S1A", "S1D")
DEFAULT_MISSING_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "missing_v1.json"


def _integer(value, name: str, *, minimum=None, maximum=None) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, never bool or float")
    result = int(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return result


def _window(window) -> tuple[int, int]:
    if isinstance(window, (str, bytes)) or len(window) != 2:
        raise ValueError("window must contain exactly [start,end) integer days")
    start, end = (_integer(v, "window boundary") for v in window)
    if end <= start:
        raise ValueError("window must have positive duration")
    return start, end


def _dates(dates, *, window=None) -> tuple[int, ...]:
    if isinstance(dates, (str, bytes)):
        raise ValueError("dates must be a sequence of integer day offsets")
    result = tuple(_integer(d, "observation date") for d in dates)
    if any(a > b for a, b in zip(result, result[1:])):
        raise ValueError("Observation dates must be non-decreasing; keep duplicates")
    if window is not None:
        start, end = _window(window)
        if any(d < start or d >= end for d in result):
            raise ValueError("Every observation date must be within the fixed [start,end) window")
    return result


def _anchors(anchors, window) -> tuple[int, ...]:
    result = _dates(anchors, window=window)
    if not result:
        raise ValueError("At least one fixed time anchor is required")
    return result


@dataclass(frozen=True)
class MissingScenario:
    """An explicit missingness condition; random rates describe KEEP fractions."""

    name: str
    mode: str
    keep_fraction: float | None = None
    block_days: int | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(r"[A-Za-z0-9_]+", self.name):
            raise ValueError("Scenario name must use letters, digits and underscores")
        modes = {"none", "random_drop", "block_drop", "random_matched", "optical_missing", "sar_missing"}
        if self.mode not in modes:
            raise ValueError(f"Unknown missingness mode: {self.mode!r}")
        if self.mode == "random_drop":
            value = self.keep_fraction
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError("random_drop requires 0 < keep_fraction <= 1")
            object.__setattr__(self, "keep_fraction", float(value))
        elif self.keep_fraction is not None:
            raise ValueError("keep_fraction applies only to random_drop")
        if self.mode in {"block_drop", "random_matched"}:
            days = _integer(self.block_days, "block_days", minimum=1)
            object.__setattr__(self, "block_days", days)
            prefix = "block_drop" if self.mode == "block_drop" else "random_matched"
            if self.name != f"{prefix}_{days}d":
                raise ValueError(f"{self.mode} scenario name must be {prefix}_{days}d")
        elif self.block_days is not None:
            raise ValueError("block_days applies only to block_drop or random_matched")

    def as_dict(self):
        result = {"name": self.name, "mode": self.mode}
        if self.keep_fraction is not None:
            result["keep_fraction"] = self.keep_fraction
        if self.block_days is not None:
            result["block_days"] = self.block_days
        return result


class MissingConfig:
    """A versioned supplement to the immutable preprocessing protocol v1."""

    def __init__(self, config: dict):
        self._config = copy.deepcopy(config)
        c = self._config
        if c.get("generator_version") != GENERATOR_VERSION:
            raise ValueError(f"generator_version must be {GENERATOR_VERSION}")
        fingerprint = c.get("base_protocol_fingerprint")
        if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
            raise ValueError("base_protocol_fingerprint must be a lowercase SHA256 digest")
        self.base_protocol_fingerprint = fingerprint
        self.reference_date = c["reference_date"]
        reference = date.fromisoformat(self.reference_date)
        self.seed = _integer(c["seed"], "seed", minimum=0)
        bounds = c["window"]
        if not isinstance(bounds, dict) or set(bounds) != {"start", "end"}:
            raise ValueError("window must specify ISO calendar start and exclusive end")
        self.window = _window(tuple((date.fromisoformat(bounds[k]) - reference).days for k in ("start", "end")))
        anchor_count = _integer(c["anchor_count"], "anchor_count", minimum=1)
        start, end = self.window
        if anchor_count > end - start:
            raise ValueError("anchor_count exceeds the integer-day window duration")
        # Midpoints of equal-width bins; integer arithmetic avoids float rounding.
        self.anchors = tuple(start + ((2 * i + 1) * (end - start)) // (2 * anchor_count) for i in range(anchor_count))
        raw_scenarios = c["scenarios"]
        if not isinstance(raw_scenarios, list) or not raw_scenarios:
            raise ValueError("scenarios must be a non-empty list")
        scenarios = [MissingScenario(**item) for item in raw_scenarios]
        if len({s.name for s in scenarios}) != len(scenarios):
            raise ValueError("Scenario names must be unique")
        self.scenarios = {s.name: s for s in scenarios}
        for scenario in scenarios:
            if scenario.block_days is not None and scenario.block_days > end - start:
                raise ValueError("block_days cannot exceed the fixed window duration")
            if scenario.mode == "random_matched":
                reference_name = f"block_drop_{scenario.block_days}d"
                reference_scenario = self.scenarios.get(reference_name)
                if reference_scenario is None or reference_scenario.mode != "block_drop":
                    raise ValueError(f"{scenario.name} requires the reference scenario {reference_name}")

    @classmethod
    def from_file(cls, path=None):
        return cls(json.loads(Path(path or DEFAULT_MISSING_CONFIG).read_text(encoding="utf-8")))

    @property
    def config(self):
        return copy.deepcopy(self._config)

    @property
    def fingerprint(self):
        return canonical_sha256(self._config)

    @property
    def generator_version(self):
        return GENERATOR_VERSION


def observed_statistics(dates, *, window, anchors):
    """Features available from the student's CURRENT observations only.

    No deleted dates or original observation counts enter these features.
    Boundary-inclusive maximum gap is separate from internal inter-observation
    gaps. A missing modality uses the fixed window duration as finite sentinel.
    """
    bounds = _window(window)
    sequence = _dates(dates, window=bounds)
    anchor_sequence = _anchors(anchors, bounds)
    start, end = bounds
    duration = end - start
    internal = max((b - a for a, b in zip(sequence, sequence[1:])), default=0)
    maximum = max([sequence[0] - start, end - sequence[-1], internal]) if sequence else duration
    nearest = [min(abs(anchor - d) for d in sequence) for anchor in anchor_sequence] if sequence else [duration] * len(anchor_sequence)
    return {"count": len(sequence), "density_per_30_days": len(sequence) * 30.0 / duration,
            "max_gap_days": maximum, "max_internal_gap_days": internal,
            "nearest_anchor_days": nearest, "modality_present": bool(sequence)}


def block_keep_indices(dates, start, end):
    """Indices outside the real calendar-day half-open deletion interval."""
    sequence = _dates(dates)
    start, end = _window((start, end))
    return [i for i, day in enumerate(sequence) if not start <= day < end]


def _digest(identity, purpose, counter=0):
    return hashlib.sha256(json.dumps({"identity": identity, "purpose": purpose, "counter": counter},
                                     sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).digest()


def _uniform_int(identity, purpose, n):
    """Uniform integer in [0,n), using rejection to avoid modulo bias."""
    if n <= 0:
        raise ValueError("Uniform integer range must be positive")
    domain = 1 << 256
    cutoff = domain - domain % n
    counter = 0
    while True:
        value = int.from_bytes(_digest(identity, purpose, counter), "big")
        if value < cutoff:
            return value % n
        counter += 1


def _random_indices(length, count, identity):
    if not 0 <= count <= length:
        raise ValueError("Requested keep count is outside sequence length")
    # Ranking independent hashes provides a reproducible without-replacement
    # random subset. Restore source order after selection to keep paired dates.
    ranking = sorted(range(length), key=lambda i: (_digest(identity, "S2_frame_rank", i), i))
    return sorted(ranking[:count])


def _identity(*, patch_id, experiment_fold, scenario, seed, window, anchors, epoch):
    return {"generator_version": GENERATOR_VERSION, "patch_id": patch_id,
            "experiment_fold": experiment_fold, "scenario": scenario.as_dict(),
            "seed": seed, "epoch": epoch, "window": list(window), "anchors": list(anchors)}


def generate_plan(dates_by_modality: Mapping[str, Sequence[int]], *, patch_id,
                  experiment_fold, scenario: MissingScenario, seed, window,
                  anchors, epoch=None):
    """Generate an auditable keep-index plan without touching any imagery.

    Evaluation passes ``epoch=None``. Training can vary ``epoch`` while keeping
    the same plan across runs, worker counts and sample visitation orders.
    A block window may delete zero observations; it is never re-sampled to force
    an effect. ``random_matched`` preserves exactly its block reference count.
    """
    patch_id = _integer(patch_id, "patch_id", minimum=0)
    experiment_fold = _integer(experiment_fold, "experiment_fold", minimum=1, maximum=5)
    seed = _integer(seed, "seed", minimum=0)
    if epoch is not None:
        epoch = _integer(epoch, "epoch", minimum=0)
    if not isinstance(scenario, MissingScenario):
        raise ValueError("scenario must be a MissingScenario")
    bounds = _window(window)
    anchor_sequence = _anchors(anchors, bounds)
    if not isinstance(dates_by_modality, Mapping) or set(dates_by_modality) != set(MODALITIES):
        raise ValueError("dates_by_modality must provide S2, S1A and S1D")
    source = {m: _dates(dates_by_modality[m], window=bounds) for m in MODALITIES}
    if scenario.block_days is not None and scenario.block_days > bounds[1] - bounds[0]:
        raise ValueError("block_days exceeds the fixed observation window")
    identity = _identity(patch_id=patch_id, experiment_fold=experiment_fold, scenario=scenario,
                         seed=seed, window=bounds, anchors=anchor_sequence, epoch=epoch)
    keep = {m: list(range(len(source[m]))) for m in MODALITIES}
    block_window = None
    matched_reference = None
    if scenario.mode == "random_drop":
        length = len(source["S2"])
        count = max(1, math.ceil(length * scenario.keep_fraction)) if length else 0
        keep["S2"] = _random_indices(length, count, identity)
    elif scenario.mode in {"block_drop", "random_matched"}:
        # The matched random condition MUST use the exact same block identity
        # as its separately generated block_drop_<days>d reference condition.
        reference_scenario = MissingScenario(f"block_drop_{scenario.block_days}d", "block_drop", block_days=scenario.block_days)
        block_identity = _identity(patch_id=patch_id, experiment_fold=experiment_fold, scenario=reference_scenario,
                                   seed=seed, window=bounds, anchors=anchor_sequence, epoch=epoch)
        start = bounds[0] + _uniform_int(block_identity, "block_start", bounds[1] - bounds[0] - scenario.block_days + 1)
        block_window = [start, start + scenario.block_days]
        block_indices = block_keep_indices(source["S2"], *block_window)
        if scenario.mode == "block_drop":
            keep["S2"] = block_indices
        else:
            keep["S2"] = _random_indices(len(source["S2"]), len(block_indices), identity)
            matched_reference = {"scenario": reference_scenario.as_dict(),
                                 "identity_sha256": canonical_sha256(block_identity),
                                 "kept_count": len(block_indices), "block_window": block_window}
    elif scenario.mode == "optical_missing":
        keep["S2"] = []
    elif scenario.mode == "sar_missing":
        keep["S1A"] = []
        keep["S1D"] = []
    audit = {}
    for modality in MODALITIES:
        before = observed_statistics(source[modality], window=bounds, anchors=anchor_sequence)
        after = observed_statistics([source[modality][i] for i in keep[modality]], window=bounds, anchors=anchor_sequence)
        deleted = before["count"] - after["count"]
        audit[modality] = {"original_count": before["count"], "kept_count": after["count"],
                           "deleted_count": deleted, "deleted_fraction": deleted / before["count"] if before["count"] else 0.0,
                           "original_max_gap_days": before["max_gap_days"], "max_gap_days": after["max_gap_days"],
                           "max_internal_gap_days": after["max_internal_gap_days"], "zero_effect": deleted == 0,
                           "observed_statistics": after}
    return {"schema_version": 1, **identity, "identity_sha256": canonical_sha256(identity),
            "source_dates": {m: list(source[m]) for m in MODALITIES}, "keep_indices": keep,
            "block_window": block_window, "matched_reference": matched_reference,
            "zero_effect": all(a["zero_effect"] for a in audit.values()), "audit": audit}
