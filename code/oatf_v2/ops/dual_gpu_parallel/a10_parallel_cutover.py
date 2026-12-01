"""Replace the A10 supervisor after confirming the next completed epoch is durable."""

import fcntl
import os
from pathlib import Path
import subprocess
import time

from aliyun_runner import read, timestamp, write


ROOT = Path("/home/ecs-user/oatf_v2_a10_20261201")
UNIT = "oatf-v2-a10-queue.service"
FOLD = ROOT / "runs" / "utae_segmask" / "fold_3"
MAIN = ROOT / "aliyun_parallel_runner.py"
DROP_IN = Path("/etc/systemd/system") / f"{UNIT}.d" / "95-oatf-parallel.conf"


def system(*args, timeout=175):
    return subprocess.check_output(["sudo", "-n", "systemctl", *args], timeout=timeout, text=True).strip()


def file_epoch():
    history = read(FOLD / "history.json", [])
    checkpoint = FOLD / "last.pt"
    if not history or not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise RuntimeError("Missing durable epoch history or checkpoint")
    return int(history[-1]["epoch"]), checkpoint.stat()


def started_as(path, pid):
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except FileNotFoundError:
        return False
    return bytes(path) in args


def ensure_old(expected):
    fresh = read(ROOT / "queue_state.json", {})
    current = fresh.get("current") or {}
    if current.get("id") != "utae_segmask-f3" or fresh.get("pid") != expected:
        raise RuntimeError("The verified prior supervisor no longer owns fold 3")
    return current


def wait_gpu_lock():
    # Every formal trainer inherits this flock. It must become free before a new supervisor.
    deadline = time.monotonic() + 25
    with (ROOT / "a10_gpu.lock").open("a", encoding="ascii") as lock:
        while time.monotonic() < deadline:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(1)
                continue
            return
    raise TimeoutError("Prior supervisor or trainer still owns the GPU lock")


def run():
    state_path = ROOT / "parallel_cutover.json"
    info = {}
    interrupted = False
    installed = False

    def publish(status, **extra):
        info.update(status=status, updated_at_utc=timestamp(), **extra)
        write(state_path, info)

    try:
        if DROP_IN.exists():
            raise RuntimeError("Parallel service drop-in already exists")
        original = int(system("show", UNIT, "-p", "MainPID", "--value", timeout=12))
        current = ensure_old(original)
        if not original or not started_as(ROOT / "aliyun_runner.py", original):
            raise RuntimeError("Prior service is not the expected single-slot supervisor")
        if read(ROOT / "parallel_trial.json", {}).get("status") != "complete":
            raise RuntimeError("A10 parallel smoke benchmark is not settled")
        before, prev = file_epoch()
        target = before + 1
        override = ROOT / "95-oatf-parallel.staged"
        override.write_text(
            f"[Service]\nExecStart=\nExecStart={ROOT}/.venv/bin/python -B -u {MAIN} --root {ROOT}\n",
            encoding="ascii",
        )
        publish("waiting_for_checkpoint", previous_epoch=before, target_epoch=target,
                old_supervisor_pid=original, old_worker_pid=current["worker_pid"])
        deadline = time.monotonic() + 810
        while time.monotonic() < deadline:
            ensure_old(original)
            committed, content = file_epoch()
            if committed >= target and content.st_mtime_ns > prev.st_mtime_ns:
                break
            time.sleep(0.4)
        else:
            raise TimeoutError("The next durable epoch did not arrive")

        publish("restarting", durable_epoch=committed, boundary_at_utc=timestamp())
        interrupted = True
        system("stop", UNIT)
        wait_gpu_lock()
        unchanged, _ = file_epoch()
        if unchanged < committed:
            raise RuntimeError("Checkpoint regressed during the stop")
        subprocess.run(["sudo", "-n", "install", "-m", "0644", str(override), str(DROP_IN)],
                       check=True, timeout=12)
        installed = True
        system("daemon-reload")
        system("start", UNIT)
        deadline = time.monotonic() + 80
        while time.monotonic() < deadline:
            queue = read(ROOT / "queue_state.json", {})
            active = queue.get("active_jobs", [])
            primary = next((item for item in active if item["id"] == "utae_segmask-f3"), None)
            if primary and started_as(MAIN, queue.get("pid")):
                publish("active", durable_epoch=unchanged, new_supervisor_pid=queue["pid"],
                        new_primary_worker_pid=primary["worker_pid"])
                return
            time.sleep(2)
        raise TimeoutError("New parallel supervisor did not report a primary worker")
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        publish("failed", reason=str(exc))
        if interrupted:
            try:
                if installed:
                    system("stop", UNIT)
                    wait_gpu_lock()
                    subprocess.run(["sudo", "-n", "rm", "--", str(DROP_IN)], check=True, timeout=12)
                    system("daemon-reload")
                system("start", UNIT)
                publish("restored_serial", reason=str(exc))
            except (RuntimeError, OSError, subprocess.SubprocessError) as fallback:
                publish("recovery_failed", reason=str(exc), rollback_reason=str(fallback))
        raise


if __name__ == "__main__":
    with (ROOT / "a10_parallel_cutover.lock").open("a", encoding="ascii") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
