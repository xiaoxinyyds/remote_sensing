"""Keep container memory headroom by advising eviction of clean PASTIS-R pages."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import stat
import time


CGROUP = Path("/sys/fs/cgroup/memory")
GIB = 2 ** 30
ARRAY_DIRS = ("DATA_S2", "DATA_S1A", "DATA_S1D", "ANNOTATIONS")


def memory_sample():
    keys = ("memory.usage_in_bytes", "memory.limit_in_bytes", "memory.memsw.usage_in_bytes", "memory.memsw.failcnt")
    result = {key: int((CGROUP / key).read_text()) for key in keys if (CGROUP / key).is_file()}
    totals = dict(line.split() for line in (CGROUP / "memory.stat").read_text().splitlines())
    result.update({name: int(totals[name]) for name in ("total_cache", "total_rss", "total_active_file")})
    return result


def emit(event, **fields):
    print(json.dumps({"at_utc": datetime.now(timezone.utc).isoformat(), "event": event, **fields}), flush=True)


def training_controller(pid, root):
    try:
        proc = Path(f"/proc/{pid}")
        argv = (proc / "cmdline").read_bytes().split(b"\0")
        fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        supervisor = Path(__file__).resolve().with_name("v21_supervisor.py")
        if (os.fsencode(supervisor) in argv and b"west_b" in argv
                and b"--root" in argv and os.fsencode(root) in argv):
            return int(fields[19])
    except FileNotFoundError:
        return None
    return None


def advise(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Unexpected PASTIS-R file type: {path}")
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def trim(files, cursor, target):
    before = memory_sample()
    examined = 0
    while examined < len(files):
        for _ in range(min(64, len(files) - examined)):
            advise(files[cursor])
            cursor = (cursor + 1) % len(files)
            examined += 1
        if int((CGROUP / "memory.usage_in_bytes").read_text()) <= target:
            break
    after = memory_sample()
    emit("scoped_cache_advice", before=before, after=after, files_examined=examined, target_bytes=target)
    return cursor, after["memory.usage_in_bytes"] <= target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--queue-pid", type=int)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    data = args.data_root.resolve(strict=True)
    if not hasattr(os, "posix_fadvise") or data.name != "PASTIS-R":
        parser.error("A POSIX PASTIS-R directory is required")
    if not (data / "metadata.geojson").is_file():
        parser.error("PASTIS-R metadata is missing")
    folders = [data / name for name in ARRAY_DIRS]
    if any(not path.is_dir() or path.is_symlink() or path.resolve().parent != data for path in folders):
        parser.error("The array paths must be physical subdirectories of PASTIS-R")
    files = [path for subdir in folders for path in sorted(subdir.glob("*.npy"))
             if path.is_file() and not path.is_symlink()]
    if len(files) < 9000:
        parser.error("The PASTIS-R array set is unexpectedly small")
    os.nice(8)
    (root / "recoveries").mkdir(exist_ok=True)
    with (root / "recoveries" / "cache_guard.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initial = memory_sample()
        limit = initial["memory.limit_in_bytes"]
        if not 32 * GIB <= limit <= 128 * GIB:
            raise RuntimeError(f"Unexpected container memory limit: {limit}")
        target, threshold = limit - 16 * GIB, limit - 12 * GIB
        if args.queue_pid is None:
            if initial["memory.usage_in_bytes"] <= target:
                emit("headroom_available", memory=initial, target_bytes=target)
                return 0
            return 0 if trim(files, 0, target)[1] else 1

        start_ticks = training_controller(args.queue_pid, root)
        if start_ticks is None:
            raise RuntimeError("The selected West B controller is not running")
        emit("guard_started", queue_pid=args.queue_pid, threshold_bytes=threshold, target_bytes=target, memory=initial)
        cursor = 0
        while training_controller(args.queue_pid, root) == start_ticks:
            memory = int((CGROUP / "memory.usage_in_bytes").read_text())
            if memory > threshold:
                cursor, _ = trim(files, cursor, target)
            time.sleep(5)
        emit("guard_stopped", queue_pid=args.queue_pid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
