"""Rolling windows and a deterministic resume cursor for the PASTIS-R loader."""
import os
import shutil
from pathlib import Path
from itertools import islice


def snapshot(last, kind, label, keep):
    # last is always replaced atomically, so links never change their contents.
    if keep == 0:
        return
    if kind not in ("step", "epoch") or keep < 0:
        raise ValueError("Invalid snapshot policy")
    last = Path(last)
    name = last.with_name(f"ckpt_{kind}_{label}.pt")
    tmp = name.with_suffix(f".pending_{os.getpid()}")
    try:
        try:
            os.link(last, tmp)
        except OSError:
            shutil.copyfile(last, tmp)
        os.replace(tmp, name)
    finally:
        tmp.unlink(missing_ok=True)
    for f in sorted(last.parent.glob(f"ckpt_{kind}_*.pt"))[:-keep]:
        f.unlink()


class SkipProcessed:
    """Skip indices, not batches of images. Validate the exact consumed prefix."""
    def __init__(self, sampler, dataset, ids):
        self.inner, self.dataset, self.ids = sampler, dataset, ids

    def __iter__(self):
        it = iter(self.inner)
        seen = [int(self.dataset.patch_ids[i]) for i in islice(it, len(self.ids))]
        if seen != self.ids:
            raise RuntimeError("Shuffled prefix changed. Use the same data, code and PyTorch version.")
        yield from it

    def __len__(self):
        return len(self.inner) - len(self.ids)
