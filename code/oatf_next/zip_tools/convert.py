"""Build the SICKLE public train/val cache directly from the indexed ZIP64."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import io
import json
from multiprocessing import get_context
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .index_zip import CSV, CSV_SHA, INDEX_SHA, ZIP_SHA, read_at, verify
else:
    from index_zip import CSV, CSV_SHA, INDEX_SHA, ZIP_SHA, read_at, verify

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from rasterio.io import MemoryFile
from sickle import prepare
from sickle.dataset import check_partition, validate_sample

MANIFEST_SHA = "f855a7f02b5bf3aa2f4d58f0867140f392b4460436d0f83606cca8d90b1d0f7d"
PROBE_SHA = {
    "train": "a083a4f3fb63d021942f64b4e6ae2726433e2e0f52e50a27c8c5a415ee32f4ca",
    "val": "004963e01af88ce80122b1157af4be96436f0d2881b280132813dd08e58f03a2",
}


class Frame(io.BytesIO):
    def __init__(self, name, data):
        super().__init__(data)
        self.name = name
        self.stem = Path(name).stem

    def __lt__(self, other):
        return self.name < other.name


class Folder:
    """Minimal read-only interface for the shared sickle.prepare.read_series."""
    def __init__(self, entries, f, prefix=""):
        self.entries, self.f, self.prefix = entries, f, prefix

    def __truediv__(self, key):
        return Folder(self.entries, self.f, self.prefix + str(key) + "/")

    def glob(self, pattern):
        if pattern != "*.npz":
            raise ValueError("Only NPZ sequences are supported")
        return [Frame(e[0], read_at(self.f, e)) for e in self.entries
                if e[0].startswith(self.prefix) and e[0].endswith(".npz")]


def decode(job):
    archive, row, entries, allowed, expected = job
    q = Counter()
    with archive.open("rb") as f:
        mask, = [e for e in entries if e[0].startswith("masks/")]
        with MemoryFile(read_at(f, mask)) as mf:
            with mf.open() as ds:
                plot, crop = ds.read((1, 2), masked=True).filled(0)
            # These diagnostics are part of the recorded manifest, never model inputs.
            own = (plot == row["plot"]) & (crop != 0) & (crop != 255) & (crop != 65535)
            q["own_plot_pixels"] += int(own.sum())
            q["own_disagree"] += int(((crop[own] == 1) != expected).sum())
            q["empty_own_plot"] += int(not own.any())
            arrays = {"label": prepare.labels(mf.name, allowed, q)}
        for sensor in ("s1", "s2"):
            arrays[sensor], arrays["dates_" + sensor] = prepare.read_series(
                Folder(entries, f), row, sensor, q)
    validate_sample(arrays)
    return row["id"], arrays, q


def inputs(archive, work):
    verify(archive, ZIP_SHA)
    verify(work / CSV, CSV_SHA)
    verify(work / "index.json", INDEX_SHA)
    rows, source = prepare.table(work, public_only=True)
    idx = json.loads((work / "index.json").read_bytes())
    allowed = check_partition(rows)
    with (work / CSV).open(encoding="utf-8-sig", newline="") as f:
        expected = {int(r["UNIQUE_ID"]): r["CROP"] == "Paddy" for r in csv.DictReader(f)}
    labelled = {int(k) for k, entries in idx.items() if any(e[0].startswith("masks/") for e in entries)}
    if labelled != {r["id"] for r in rows} or Counter(r["split"] for r in rows) != {"train": 1937, "val": 227}:
        raise ValueError("Unexpected labelled partition")
    jobs = [(archive, r, idx[str(r["id"])], allowed[r["split"]], expected[r["id"]]) for r in rows]
    counts = Counter(e[0].split("/")[1].lower() for _, _, entries, _, _ in jobs
                     for e in entries if e[0].startswith("images/"))
    source.update(raw_frames=dict(counts), zip_sha256=ZIP_SHA, quality_band={"s1": "VV", "s2": "B2"},
                  max_zero_fraction_exclusive=0.25)
    return rows, jobs, source


def ordered(jobs, workers):
    if workers == 1:
        yield from map(decode, jobs)
        return
    # Keep results in split-table order and bound the number of decoded tiles in RAM.
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        width = 2 * workers
        for i in range(0, len(jobs), width):
            yield from pool.map(decode, jobs[i:i + width])


def build(rows, jobs, source, workers, out):
    stream = ordered(jobs, workers)

    def read_tile(row, allowed, quality):
        uid, arrays, q = next(stream)
        if uid != row["id"]:
            raise ValueError("Unexpected tile order")
        quality.update(q)
        return arrays

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sickle-", dir=out.parent) as tmp:
        cache = Path(tmp) / "cache"
        try:
            prepare.build_cache(cache, rows, read_tile, "official", source)
        finally:
            stream.close()
        manifest = cache / "manifest.json"
        # The original cache used CRLF. Retain its exact hash on Unix as well.
        raw = manifest.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA:
            raise ValueError("Manifest differs from the experiment. Check Python and NumPy versions.")
        manifest.write_bytes(raw)
        prepare.inspect_cache(cache)
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        cache.rename(out)
    print("Verified 2164 tiles and manifest SHA-256:", MANIFEST_SHA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", dest="archive", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="Directory prepared by index_zip.py")
    parser.add_argument("--workers", type=int, default=1)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="New cache directory")
    mode.add_argument("--probe", action="store_true", help="Verify one sample per split in memory")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker.")
    if args.out and (args.out.exists() or args.out.is_symlink()):
        parser.error("Use a new output path.")
    rows, jobs, source = inputs(args.archive, args.work)
    if args.probe:
        cases = [next(j for j in jobs if j[1]["split"] == split) for split in PROBE_SHA]
        for split, (_, arrays, _) in zip(PROBE_SHA, ordered(cases, args.workers), strict=True):
            data = io.BytesIO()
            np.savez(data, **arrays)
            if hashlib.sha256(data.getvalue()).hexdigest() != PROBE_SHA[split]:
                raise ValueError(f"{split} sample differs from the archived cache")
            print(split, "sample SHA-256 OK")
        return
    build(rows, jobs, source, args.workers, args.out)


if __name__ == "__main__":
    main()
