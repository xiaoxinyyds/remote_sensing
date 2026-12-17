"""Generate a deliberately labelled fixture without any satellite data or rasterio."""
import argparse
from pathlib import Path
import numpy as np

from .cache import build_cache
from .dataset import CHANNELS, SIZE, IGNORE


def create(out, with_test=False):
    splits = ["train"] * 4 + ["val"] * 2 + ["test"] * (2 if with_test else 0)
    rows = [{"id": i, "plot": i, "split": s} for i, s in enumerate(splits, 1)]

    def fixture(row, plots, quality):
        i = row["id"]
        rng = np.random.default_rng(i)
        sample = {}
        for key, c in CHANNELS.items():
            t = (2 if key == "s1" else 3) + i % 3
            sample[key] = rng.normal(size=(t, c, SIZE, SIZE)).astype(np.float32)
            sample["dates_" + key] = np.linspace(1, 183, t, dtype=np.int64)
        y = (sample["s2"][0, 0] > 0).astype(np.uint8)
        y[:4] = IGNORE
        sample["label"] = y
        return sample

    return build_cache(out, rows, fixture, "synthetic", {"name": "synthetic", "purpose": "tests"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--with-test", action="store_true", help="Include a fake test split for unit tests")
    opts = cli.parse_args()
    print("Synthetic data only", create(opts.out, opts.with_test)["split_counts"])
