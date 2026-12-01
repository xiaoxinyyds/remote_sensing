"""Update the West E reporter while preserving its active schedule."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys


TASK = Path(__file__).resolve().parent
PREVIOUS = TASK.parent / "oatf_v2_a10_monitor_20261201"
sys.path.insert(0, str(PREVIOUS))
from deploy_monitor import PY, WEST_E_ROOT, origin, put_atomic, python


REPORTER = "monitor_earlystop_a10_v4.py"
PREVIOUS_REPORTER = "monitor_earlystop_a10_v3.py"
NEW_REVISION = "queue_dispatch_v4"


def main():
    helpers = (TASK.parent / "oatf_maestro_lr_fix_20261130" / "linux_pidfd.py").read_text(encoding="utf-8")
    source = f"""
{helpers}

import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

root = Path({WEST_E_ROOT!r})
monitor = root / "monitor"
state_file = monitor / "state.json"
replacement = root / {REPORTER!r}
with (monitor / "a10_reporter_deploy.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    before = json.loads(state_file.read_text())
    if not before.get("active") or before.get("interval_seconds") != 1800:
        raise RuntimeError("Expected the live 30-minute reporter")
    if before["next_due_at"] - time.time() < 55:
        raise RuntimeError("Wait for the pending regular delivery before deployment")
    fd = open_pidfd(before["pid"])
    process = Path("/proc") / str(before["pid"])
    try:
        argv = [os.fsdecode(part) for part in (process / "cmdline").read_bytes().split(bytes(1)) if part]
        expected = {{{PREVIOUS_REPORTER!r}, {REPORTER!r}}}
        index = next(i for i, argument in enumerate(argv[1:5], 1) if Path(argument).name in expected)
        if argv.count("--loop") != 1 or argv[argv.index("--state-dir") + 1] != str(monitor):
            raise RuntimeError("Reporter did not match the active schedule")
        old_argv = [sys.executable, *argv[1:]]
        new_argv = list(old_argv)
        new_argv[index] = str(replacement)
        preview_argv = ["--dry-run" if arg == "--loop" else arg for arg in new_argv]
        environment = dict(os.environ, PYTHONUTF8="1")
        preview = subprocess.check_output(preview_argv, cwd=root, env=environment, text=True, encoding="utf-8", timeout=35)
        if "阿里云 A10" not in preview or "无法读取该队列" in preview or preview.count("并行测速") != 2:
            raise RuntimeError("The new preview could not reach A10")
        if Path(argv[index]).name == replacement.name:
            state = before
        else:
            terminate_pidfd(fd)
            with (monitor / "monitor.lock").open("a") as reporter_lock:
                for _ in range(80):
                    try:
                        fcntl.flock(reporter_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        time.sleep(0.25)
                    else:
                        break
                else:
                    raise RuntimeError("Previous reporter did not release its schedule lock")
            with (root / "monitor.log").open("a", encoding="utf-8") as log:
                child = subprocess.Popen(new_argv, cwd=root, env=environment, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=log, start_new_session=True)
                for _ in range(40):
                    time.sleep(0.25)
                    state = json.loads(state_file.read_text())
                    if (state.get("pid") == child.pid and state.get("active")
                            and state.get("reporter_revision") == {NEW_REVISION!r}):
                        break
                    if child.poll() is not None:
                        subprocess.Popen(old_argv, cwd=root, env=environment, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=log, start_new_session=True)
                        raise RuntimeError("New reporter exited early. Previous implementation restarted")
                else:
                    raise RuntimeError("New reporter did not publish a heartbeat")
    finally:
        os.close(fd)
    for field in ("next_due_at", "last_attempt_at_utc", "last_delivery"):
        if before.get(field) != state.get(field):
            raise RuntimeError(f"Unexpected change in the notification schedule: {{field}}")
    wanted = ("pid", "active", "interval_seconds", "reporter_revision", "next_due_at", "last_attempt_at_utc")
    result = {{key: state.get(key) for key in wanted}}
    result["previous_pid"] = before["pid"]
    result["preview"] = preview
    print(json.dumps(result, ensure_ascii=True))
"""
    with origin("west_e") as west:
        put_atomic(west, TASK / REPORTER, f"{WEST_E_ROOT}/{REPORTER}")
        receipt = json.loads(python(west, PY, source, 70))
    zone = timezone(timedelta(hours=8))
    receipt["next_due_beijing"] = datetime.fromtimestamp(receipt["next_due_at"], zone).isoformat()
    output = TASK / "outputs" / "dual_reporter_receipt.json"
    output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {k: v for k, v in receipt.items() if k != "preview"}
    summary["trial_summaries"] = receipt["preview"].count("并行测速")
    print(json.dumps(summary, ensure_ascii=True))


if __name__ == "__main__":
    main()
