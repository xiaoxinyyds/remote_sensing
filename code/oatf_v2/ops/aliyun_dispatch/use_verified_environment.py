"""Switch to the validated wheelhouse installation if the first download is still waiting."""

import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time


ROOT = Path(__file__).resolve().parent


def invocation(pid):
    data = Path(f"/proc/{pid}/cmdline").read_bytes()
    return [os.fsdecode(arg) for arg in data.split(b"\0") if arg]


def children(pid):
    return [int(value) for value in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]


def stop_original_download():
    launcher = int((ROOT / "setup_runtime.pid").read_text())
    try:
        process = invocation(launcher)
        if process[-2:] != ["bash", "setup_runtime.sh"]:
            return
        installer, = children(launcher)
        if invocation(installer) != ["bash", "setup_runtime.sh"]:
            return
        pip_pid, = children(installer)
        fd = os.pidfd_open(pip_pid)
    except (FileNotFoundError, ProcessLookupError, ValueError):
        return
    try:
        args = invocation(pip_pid)
        same_download = (
            args[:4] == [".venv/bin/python", "-m", "pip", "install"]
            and "torch==2.12.1+cu130" in args
            and "torchvision==0.27.1+cu130" in args
        )
        if same_download:
            signal.pidfd_send_signal(fd, signal.SIGTERM)
    finally:
        os.close(fd)


def preflight_running():
    try:
        pid = int((ROOT / "preflight.pid").read_text())
        stat = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
        argv = invocation(pid)
        return stat[0] not in {"X", "Z"} and any(
            "aliyun_runner.py" in part and ("--preflight" in part or "--preflight" in argv)
            for part in argv
        )
    except (FileNotFoundError, ProcessLookupError):
        return False


def main():
    with (ROOT / "environment_switch.lock").open("a") as transition:
        fcntl.flock(transition, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ready = ROOT / "env.ready"
        mirror = ROOT / "mirror.ready"
        if not ready.is_file():
            if not mirror.is_file():
                raise RuntimeError("The wheelhouse environment is still being validated")
            stop_original_download()
            with (ROOT / "setup_runtime.lock").open("a") as lock:
                deadline = time.monotonic() + 8
                while True:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise RuntimeError("Original installer is still active")
                        time.sleep(0.25)
                if not ready.is_file():
                    environment = ROOT / ".venv"
                    partial = ROOT / ".venv_original_partial"
                    if partial.exists() or environment.is_symlink():
                        raise RuntimeError("Existing environment switch requires reconciliation")
                    environment.rename(partial)
                    environment.symlink_to(".venv_mirror", target_is_directory=True)
                    mirror.replace(ready)
        time.sleep(2)
        if not preflight_running() and not (ROOT / "preflight.json").exists():
            with (ROOT / "preflight.log").open("ab") as log:
                child = subprocess.Popen(
                    [str(ROOT / ".venv/bin/python"), "-B", "-u", "aliyun_runner.py",
                     "--root", str(ROOT), "--preflight", "3", "4", "5"],
                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            (ROOT / "preflight.pid").write_text(f"{child.pid}\n", encoding="ascii")
        print(ready.read_text().strip())


if __name__ == "__main__":
    main()
