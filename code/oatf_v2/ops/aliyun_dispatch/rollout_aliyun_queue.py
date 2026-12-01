"""Replace one verified AutoDL supervisor while its active trainer keeps running."""

import argparse
import ctypes
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import select
import signal
import subprocess
import sys
import time
import uuid

from queue_aliyun import (
    ADOPTION_FILE, PYTHON, process_invocation, process_stat, read, read_dispatch,
    result_path, save, verify_adopted_process,
)


STOCK_HASH = "bbf6f6129b3aed2cdd986df11ff9bf124d6d9ecf432ca37b49e1827a69f7cda7"


def linux_pidfd_syscall(number, *args):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("pidfd wrappers unavailable and syscall table only verified for Linux x86_64")
    # Linux x86_64 asm/unistd_64.h: 424 pidfd_send_signal, 434 pidfd_open.
    entry = ctypes.CDLL(None, use_errno=True).syscall
    entry.restype = ctypes.c_long
    result = entry(ctypes.c_long(number), *args)
    if result < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return result


def open_pidfd(pid):
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    return linux_pidfd_syscall(434, ctypes.c_int(pid), ctypes.c_uint(0))


def signal_pidfd(fd, signum):
    if hasattr(signal, "pidfd_send_signal"):
        signal.pidfd_send_signal(fd, signum)
    else:
        linux_pidfd_syscall(424, ctypes.c_int(fd), ctypes.c_int(signum), ctypes.c_void_p(), ctypes.c_uint(0))


def verified_stock_process(pid, root, shared, host, data_root):
    argv, cwd = process_invocation(pid)
    if not argv or not PYTHON.fullmatch(Path(argv[0]).name):
        raise RuntimeError("Unexpected old supervisor interpreter")
    script = root / "queue_earlystop.py"
    index = next((i for i, arg in enumerate(argv[1:], 1) if (cwd / arg).resolve() == script), None)
    if index is None or any(arg not in {"-B", "-u", "-Bu", "-uB"} for arg in argv[1:index]):
        raise RuntimeError("No matching stock queue supervisor")
    flags = argv[index + 1:]
    observed = dict(zip(flags[::2], flags[1::2]))
    expected = {"--root": str(root), "--shared": str(shared), "--host": host, "--data-root": str(data_root)}
    if len(flags) != 8 or observed != expected:
        raise RuntimeError("Old supervisor paths or host do not match")
    if sha256(script.read_bytes()).hexdigest() != STOCK_HASH:
        raise RuntimeError("Old supervisor source does not match validated version")
    return argv, cwd


def supervisor_environment(pid):
    encoded = (Path("/proc") / str(pid) / "environ").read_bytes()
    return dict(os.fsdecode(item).split("=", 1) for item in encoded.split(b"\0") if item)


def direct_live_children(pid):
    children = []
    for item in Path(f"/proc/{pid}/task/{pid}/children").read_text(encoding="ascii").split():
        child = int(item)
        stat = process_stat(child)
        if stat is not None and stat[0] not in {"Z", "X"} and stat[1] == pid:
            children.append((child, stat[2]))
    return children


def confirm_unstarted_assignments(root, shared, host, state, assignments):
    original = read(shared / "queue_plan.json")[host]
    current = state.get("current")
    states = {job["id"]: job["status"] for job in state["jobs"]}
    for job in original:
        if job["id"] not in assignments:
            continue
        if current and current["id"] == job["id"]:
            raise RuntimeError(f"Assigned job is already current on {host}: {job['id']}")
        if states.get(job["id"]) not in {"queued", "waiting"} or result_path(root, job).exists():
            raise RuntimeError(f"Assigned job has prior local evidence on {host}: {job['id']}")


def capture_adoption(pid, root, data_root, state):
    children = direct_live_children(pid)
    if children:
        if len(children) != 1 or not state.get("current"):
            raise RuntimeError("Old supervisor does not have exactly one identified active trainer")
        child, ticks = children[0]
        job = state["current"]
        if verify_adopted_process(root, data_root, job, child, ticks):
            return {"pid": child, "start_ticks": ticks, "job_id": job["id"]}
    return None


def ready_or_progress(process, filename, deadline, match):
    while time.monotonic() < deadline:
        record = read(filename, {})
        if record.get("pid") == process.pid and match(record):
            return record
        if process.poll() is not None:
            raise RuntimeError(f"Replacement exited with code {process.returncode} before verification")
        time.sleep(0.25)
    raise TimeoutError(f"Replacement did not update {filename.name}")


def rollout(root, shared, host, data_root):
    state_path = root / "queue_state.json"
    old_state = read(state_path, {})
    old_pid = old_state.get("pid")
    if type(old_pid) is not int or old_pid <= 1:
        raise RuntimeError("No old queue PID in local state")
    marker_path = root / ADOPTION_FILE
    if marker_path.exists():
        raise RuntimeError("A prior trainer adoption record requires reconciliation")
    pidfd = open_pidfd(old_pid)
    supervisor_killed = False
    supervisor_frozen = False
    successor = None
    marker = None
    ready_path = root / f".queue_aliyun_ready_{uuid.uuid4().hex}.json"
    try:
        argv, old_cwd = verified_stock_process(old_pid, root, shared, host, data_root)
        initial_stat = process_stat(old_pid)
        if initial_stat is None or initial_stat[0] in {"T", "t", "Z", "X"}:
            raise RuntimeError("Stock supervisor is not in a runnable state")
        signal_pidfd(pidfd, signal.SIGSTOP)
        supervisor_frozen = True
        until = time.monotonic() + 8
        while True:
            stat = process_stat(old_pid)
            if stat is None or stat[2] != initial_stat[2]:
                raise RuntimeError("Stock supervisor identity changed")
            if stat[0] in {"T", "t"}:
                break
            if time.monotonic() >= until:
                raise TimeoutError("Stock supervisor did not stop")
            time.sleep(0.05)

        frozen_state = read(state_path, {})
        if frozen_state.get("pid") != old_pid:
            raise RuntimeError("Old supervisor state changed ownership")
        if verified_stock_process(old_pid, root, shared, host, data_root) != (argv, old_cwd):
            raise RuntimeError("Old supervisor invocation changed")
        environment = supervisor_environment(old_pid)
        assignments = read_dispatch(shared)
        confirm_unstarted_assignments(root, shared, host, frozen_state, assignments)
        marker = capture_adoption(old_pid, root, data_root, frozen_state)
        command = [
            argv[0], "-B", "-u", str(root / "queue_aliyun.py"),
            "--root", str(root), "--shared", str(shared), "--host", host, "--data-root", str(data_root),
            "--ready-file", str(ready_path),
        ]
        if marker:
            save(marker_path, marker)
            command.extend([
                "--adopt-pid", str(marker["pid"]), "--adopt-start-ticks", str(marker["start_ticks"]),
                "--adopt-job", marker["job_id"],
            ])
        with (root / "queue_aliyun.log").open("ab") as log:
            successor = subprocess.Popen(
                command, env=environment, start_new_session=True, cwd=old_cwd, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT,
            )
        ready_or_progress(successor, ready_path, time.monotonic() + 15, lambda state: state["adoption"] == marker)
        if read_dispatch(shared) != assignments:
            raise RuntimeError("Dispatch ledger changed during handoff")
        stat = process_stat(old_pid)
        if stat is None or stat[2] != initial_stat[2] or stat[0] not in {"T", "t"}:
            raise RuntimeError("Stock supervisor is no longer frozen")
        # Only the frozen supervisor receives a fatal signal. The independent trainer has no
        # parent-death signal and remains alive. The ready successor already waits on queue.lock.
        signal_pidfd(pidfd, signal.SIGKILL)
        supervisor_killed = True
        watcher = select.poll()
        watcher.register(pidfd, select.POLLIN)
        if not watcher.poll(5000):
            raise TimeoutError("Stock supervisor did not exit")
        running = ready_or_progress(
            successor, state_path, time.monotonic() + 30,
            lambda state: state.get("status") in {"running", "queued", "complete"},
        )
        receipt = {
            "host": host, "old_pid": old_pid, "new_pid": successor.pid,
            "adopted_trainer": marker, "current_job": (running.get("current") or {}).get("id"),
            "delegated": [job["id"] for job in running["jobs"] if job["status"] == "delegated"],
        }
        save(root / ".queue_aliyun_rollout.json", receipt)
        return receipt
    finally:
        if not supervisor_killed:
            if successor is not None and successor.poll() is None:
                successor.kill()
                successor.wait(timeout=5)
            if marker is not None:
                marker_path.unlink(missing_ok=True)
            if supervisor_frozen:
                try:
                    signal_pidfd(pidfd, signal.SIGCONT)
                except ProcessLookupError:
                    pass
        os.close(pidfd)
        ready_path.unlink(missing_ok=True)


def interrupt(signum, _frame):
    raise InterruptedError(f"Queue rollout interrupted by signal {signum}")


def main():
    for signum in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, interrupt)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--host", choices=["west_e", "west_b"], required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    root, shared, data_root = (path.resolve(strict=True) for path in (args.root, args.shared, args.data_root))
    with (root / ".queue_aliyun_rollout.lock").open("a", encoding="ascii") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = rollout(root, shared, args.host, data_root)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()

