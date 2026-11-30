"""Transfer the live queue to the new protocol after a committed epoch."""

import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import signal
import sys
import time

from queue_worker import read, save


POLICY = {"min_epochs": 40, "patience": 15, "min_delta": 0.0}


def committed_epoch(run):
    history = read(run / "history.json", [])
    if not history:
        return 0
    if not (run / "last.pt").is_file() or history[-1].get("smoke_run"):
        raise RuntimeError("Expected a committed, full-size training checkpoint")
    return history[-1]["epoch"]


def run_directory(root, current):
    return root / "runs" / current["model"] / f"fold_{current['fold']}"


def arguments(pid):
    try:
        return [field.decode(errors="replace") for field in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")]
    except FileNotFoundError:
        return []


def owns_legacy_queue(pid, root, host):
    argv = arguments(pid)
    return any(Path(token).name == "queue_worker.py" for token in argv) and str(root) in argv and host in argv


def wait_for_lock(path, timeout=300):
    with path.open("a+b") as stream:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Still waiting for writer lock at {path.name}")
                time.sleep(1)


def archive_previous(root, run, job, epoch):
    if epoch == 0:
        return None
    backup = root / "before_early_stopping" / job / f"epoch_{epoch:03d}"
    backup.mkdir(parents=True, exist_ok=True)
    for name in ("last.pt", "best.pt", "run_config.json", "history.json"):
        destination = backup / name
        if (run / name).is_file() and not destination.exists():
            os.link(run / name, destination)
    return str(backup)


def switch(root, shared, host, data_root, receipt):
    live_path = root / "queue_state.json"
    initial = read(live_path)
    old_pid = int(initial["pid"])
    current = initial.get("current")
    job = current["id"] if current else None
    run = run_directory(root, current) if current else None
    baseline_epoch = committed_epoch(run) if run else None
    status = {"host": host, "legacy_pid": old_pid, "active_job": job, "policy": POLICY}

    def report(phase, **fields):
        status.update(phase=phase, updated_at_utc=datetime.now(timezone.utc).isoformat(), **fields)
        save(receipt, status)

    if not owns_legacy_queue(old_pid, root, host):
        raise RuntimeError("Cannot identify the legacy queue supervisor")
    report("waiting_for_checkpoint", initial_committed_epoch=baseline_epoch)
    while owns_legacy_queue(old_pid, root, host):
        current_state = read(live_path, {})
        live = current_state.get("current")
        live_id = live["id"] if live else None
        if current_state.get("pid") != old_pid:
            raise RuntimeError("The queue supervisor was replaced while waiting")
        if live_id != job:
            job = live_id
            run = run_directory(root, live) if live else None
            baseline_epoch = committed_epoch(run) if run else None
            report("waiting_for_checkpoint", active_job=job, initial_committed_epoch=baseline_epoch)
        if run is None or committed_epoch(run) > baseline_epoch:
            report("stopping_legacy_queue")
            os.kill(old_pid, signal.SIGTERM)
            break
        time.sleep(1)
    wait_for_lock(root / "queue.lock")
    saved_epoch = None
    backup = None
    if run is not None:
        wait_for_lock(run / ".training.lock")
        saved_epoch = committed_epoch(run)
        backup = archive_previous(root, run, job, saved_epoch)
    report("starting_new_queue", retained_epoch=saved_epoch, archived_checkpoint_directory=backup)
    os.execv(sys.executable, [sys.executable, "-B", "-u", str(root / "queue_earlystop.py"),
                              "--root", str(root), "--shared", str(shared), "--host", host,
                              "--data-root", str(data_root)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--host", choices=("west_e", "west_b"), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    receipt = args.shared / args.host / "early_stop_switch.json"
    with (args.root / "early_stop_switch.lock").open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            switch(args.root, args.shared, args.host, args.data_root, receipt)
        except Exception as exc:
            status = read(receipt, {})
            save(receipt, {**status, "phase": "error", "error": type(exc).__name__})
            raise


if __name__ == "__main__":
    main()
