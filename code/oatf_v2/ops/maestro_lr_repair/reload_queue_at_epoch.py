"""Reload the west_e V2 supervisor at a saved epoch or queue transition."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import time

from linux_pidfd import open_pidfd, terminate_pidfd
from typing import NamedTuple


HOST = "west_e"
REQUIRED_MODEL = "maestro_lr1e4"
ACTIVE = {"queued", "running"}
POLL_SECONDS = 3
EPOCH_TIMEOUT = 3 * 60 * 60
STOP_TIMEOUT = 10 * 60
START_TIMEOUT = 60


class Worker(NamedTuple):
    pid: int
    argv: list[str]
    cwd: Path


def read_json(path, default=None):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return default


def plan_ids(shared):
    jobs = read_json(shared / "queue_plan.json", {}).get(HOST, [])
    enabled = [job for job in jobs if not job.get("conditional")]
    if not any(job.get("model") == REQUIRED_MODEL for job in enabled):
        raise RuntimeError(f"The shared {HOST} plan does not activate {REQUIRED_MODEL}")
    return tuple(job["id"] for job in enabled)


def job_key(job):
    if job is None:
        return None
    model, fold, job_id = job.get("model"), job.get("fold"), job.get("id")
    if (not isinstance(model, str) or not re.fullmatch(r"[a-z0-9_]+", model)
            or type(fold) is not int or not 1 <= fold <= 5
            or job_id != f"{model}-f{fold}"):
        raise RuntimeError(f"Unexpected active job identity: {job_id}")
    return model, fold, job_id


def committed_epoch(root, key):
    if key is None:
        return None
    model, fold, _ = key
    run = root / "runs" / model / f"fold_{fold}"
    history = read_json(run / "history.json", [])
    if not history:
        return 0
    epoch = history[-1]["epoch"]
    # The trainer atomically writes last.pt before replacing history.json.
    if type(epoch) is not int or epoch != len(history) or not (run / "last.pt").is_file():
        raise RuntimeError(f"Inconsistent committed history for {key[2]}")
    return epoch


def find_worker(root, shared, data_root, state):
    pid = state.get("pid")
    if type(pid) is not int or pid <= 1:
        return None
    proc = Path("/proc") / str(pid)
    try:
        argv = [os.fsdecode(part) for part in (proc / "cmdline").read_bytes().split(b"\0") if part]
        cwd = Path(os.readlink(proc / "cwd"))
    except (FileNotFoundError, ProcessLookupError):
        return None
    script = (root / "queue_earlystop.py").resolve()
    for index, value in enumerate(argv[1:], start=1):
        if Path(value).name != script.name or (cwd / value).resolve() != script:
            continue
        if not re.fullmatch(r"python(?:[0-9]+(?:\.[0-9]+)?)?", Path(argv[0]).name):
            return None
        if any(option not in {"-B", "-u", "-Bu", "-uB"} for option in argv[1:index]):
            return None
        tail = argv[index + 1:]
        if len(tail) != 8:
            return None
        flags = dict(zip(tail[::2], tail[1::2]))
        if set(flags) != {"--root", "--shared", "--host", "--data-root"}:
            return None
        if (flags["--host"] != HOST or (cwd / flags["--root"]).resolve() != root
                or (cwd / flags["--shared"]).resolve() != shared
                or (cwd / flags["--data-root"]).resolve() != data_root):
            return None
        return Worker(pid, argv, cwd)
    return None


def loaded_plan(state, ids):
    expected = set(ids)
    actual = tuple(job["id"] for job in state.get("jobs", []) if job["id"] in expected)
    return state.get("status") in ACTIVE and actual == ids


def reload_queue(root, shared, data_root):
    state_file = root / "queue_state.json"
    ids = plan_ids(shared)
    state = read_json(state_file, {})
    old = find_worker(root, shared, data_root, state)
    if old is None or state.get("status") not in ACTIVE:
        raise RuntimeError("No active, verified west_e queue supervisor to reload")
    if loaded_plan(state, ids):
        return {"status": "already_loaded", "pid": old.pid}

    old_job = job_key(state.get("current"))
    first_epoch = committed_epoch(root, old_job)
    pidfd = open_pidfd(old.pid)
    try:
        if find_worker(root, shared, data_root, state) != old:
            raise RuntimeError("The original worker changed before monitoring began")
        original = select.poll()
        original.register(pidfd, select.POLLIN)
        deadline = time.monotonic() + EPOCH_TIMEOUT
        while True:
            state = read_json(state_file, {})
            worker = find_worker(root, shared, data_root, state)
            if worker is not None and loaded_plan(state, ids):
                return {"status": "already_loaded", "pid": worker.pid}
            if state.get("pid") != old.pid:
                raise RuntimeError("Another supervisor changed the queue during the wait")
            if original.poll(0) and state.get("status") != "complete":
                raise RuntimeError("Original supervisor exited before a safe reload")
            now_epoch = committed_epoch(root, old_job)
            if old_job is None or job_key(state.get("current")) != old_job:
                boundary = "idle_or_job_transition"
                break
            if now_epoch > first_epoch:
                boundary = "epoch_committed"
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("No new complete epoch or job transition within three hours")
            time.sleep(POLL_SECONDS)

        if plan_ids(shared) != ids:
            raise RuntimeError("The shared west_e plan changed while waiting")
        state = read_json(state_file, {})
        worker = find_worker(root, shared, data_root, state)
        if worker is not None and loaded_plan(state, ids):
            return {"status": "already_loaded", "pid": worker.pid}
        if state.get("pid") != old.pid or (not original.poll(0) and worker != old):
            raise RuntimeError("Refusing to signal a changed queue supervisor")
        if not original.poll(0):
            try:
                terminate_pidfd(pidfd)
            except ProcessLookupError:
                pass
            if not original.poll(STOP_TIMEOUT * 1000):
                raise TimeoutError("The original supervisor did not exit gracefully")
    finally:
        os.close(pidfd)

    log = root / "queue_earlystop_west_e_reload.log"
    child = None
    deadline = time.monotonic() + START_TIMEOUT
    with (root / "queue.lock").open("r+b") as queue_lock:
        while time.monotonic() < deadline:
            state = read_json(state_file, {})
            worker = find_worker(root, shared, data_root, state)
            if worker is not None and worker.pid != old.pid and loaded_plan(state, ids):
                return {
                    "status": "reloaded" if child is not None and child.pid == worker.pid else "already_loaded",
                    "old_pid": old.pid,
                    "new_pid": worker.pid,
                    "job": old_job[2] if old_job else None,
                    "initial_epoch": first_epoch,
                    "committed_epoch": committed_epoch(root, old_job),
                    "boundary": boundary,
                    "log": str(log),
                }
            if child is None:
                try:
                    fcntl.flock(queue_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    if plan_ids(shared) != ids:
                        raise RuntimeError("The shared west_e plan changed before launch")
                    fcntl.flock(queue_lock, fcntl.LOCK_UN)
                    with log.open("ab") as output:
                        child = subprocess.Popen(
                            old.argv, cwd=old.cwd, stdin=subprocess.DEVNULL,
                            stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
                        )
            time.sleep(POLL_SECONDS)
    exit_code = child.poll() if child is not None else None
    raise RuntimeError(f"No verified replacement supervisor. Launch exit={exit_code}, log={log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    try:
        root, shared, data_root = (path.resolve(strict=True) for path in (args.root, args.shared, args.data_root))
        with (root / ".queue_reload.lock").open("a", encoding="ascii") as reload_lock:
            fcntl.flock(reload_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            receipt = reload_queue(root, shared, data_root)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
