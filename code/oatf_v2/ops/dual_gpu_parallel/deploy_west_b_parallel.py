"""Adopt West B's current worker after replacing only its queue supervisor."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import queue_aliyun as queue
from queue_west_b_parallel import WORKERS_FILE, free_memory_and_compute_pids


def signal_supervisor(pid, ticks):
    before = queue.process_stat(pid)
    assert before is not None and before[0] not in {"Z", "X"} and before[2] == ticks
    if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
        fd = os.pidfd_open(pid)
        try:
            assert queue.process_stat(pid)[2] == ticks
            signal.pidfd_send_signal(fd, signal.SIGTERM)
        finally:
            os.close(fd)
    else:
        os.kill(pid, signal.SIGTERM)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def launch(root, path, options, log_path):
    with log_path.open("ab") as log:
        return subprocess.Popen(
            [sys.executable, "-B", "-u", str(path), *options],
            cwd=root / "project_earlystop", start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    root, shared, data_root = (path.resolve(strict=True) for path in (args.root, args.shared, args.data_root))
    options = ["--root", str(root), "--shared", str(shared), "--data-root", str(data_root)]
    before = {name: digest(shared / name) for name in ("queue_plan.json", "aliyun_dispatch.json")}
    plan = queue.read(shared / "queue_plan.json")["west_b"]
    snapshot = queue.read(root / "queue_state.json")
    old_path = root / "queue_aliyun.py"
    new_path = root / "queue_west_b_parallel.py"
    old_pid = snapshot["pid"]
    old_stat = queue.process_stat(old_pid)
    assert old_stat is not None
    old_args, _ = queue.process_invocation(old_pid)
    marker = queue.load_adoption(root)
    assert marker is not None and marker["job_id"] == "maestro_lr1e4-f1"
    expected = ["-B", "-u", str(old_path), "--root", str(root), "--shared", str(shared),
                "--host", "west_b", "--data-root", str(data_root)]
    assert old_args[1:1 + len(expected)] == expected
    extra = old_args[1 + len(expected):]
    if extra:
        assert len(extra) == 8 and extra[0] == "--ready-file"
        old_ready = Path(extra[1])
        assert old_ready.parent == root and old_ready.name.startswith(".queue_aliyun_ready_")
        assert extra[2:] == ["--adopt-pid", str(marker["pid"]), "--adopt-start-ticks", str(marker["start_ticks"]),
                             "--adopt-job", marker["job_id"]]
    assert snapshot["current"]["id"] == marker["job_id"]
    assert (queue.result_path(root, next(row for row in plan if row["id"] == "ours-f3"))).exists() is False
    assert queue.fold_one_done(shared, "ours")
    assert "ours-f3" not in queue.read_dispatch(shared)
    primary = next(row for row in plan if row["id"] == marker["job_id"])
    assert queue.verify_adopted_process(root, data_root, primary, marker["pid"], marker["start_ticks"])
    _, gpu_pids = free_memory_and_compute_pids()
    assert gpu_pids == {marker["pid"]}
    signal_supervisor(old_pid, old_stat[2])
    for _ in range(45):
        stat = queue.process_stat(old_pid)
        if stat is None or stat[0] in {"Z", "X"} or stat[2] != old_stat[2]:
            break
        time.sleep(1)
    else:
        raise TimeoutError(f"Old West B queue manager {old_pid} is still live")
    assert queue.verify_adopted_process(root, data_root, primary, marker["pid"], marker["start_ticks"])

    ready = root / f".west_b_parallel_ready.{os.getpid()}.json"
    successor = launch(root, new_path, [*options, "--ready-file", str(ready)], root / "queue_west_b_parallel.log")
    for _ in range(30):
        if successor.poll() is not None:
            if not queue.read(root / WORKERS_FILE) and queue.load_adoption(root) == marker:
                launch(root, old_path, [*options, "--host", "west_b"], root / "queue_west_b_parallel_rollback.log")
            raise RuntimeError(f"Parallel West B manager exited during launch, code {successor.returncode}")
        state = queue.read(root / "queue_state.json", {})
        if ready.is_file() and state.get("pid") == successor.pid and len(state.get("active_jobs", [])) == 2:
            break
        time.sleep(1)
    else:
        raise TimeoutError(f"Parallel manager {successor.pid} did not publish both slots")
    assert before == {name: digest(shared / name) for name in before}
    assert [job["id"] for job in state["active_jobs"]] == ["maestro_lr1e4-f1", "ours-f3"]
    assert state["active_jobs"][0]["worker_pid"] == marker["pid"]
    assert queue.verify_adopted_process(root, data_root, primary, marker["pid"], marker["start_ticks"])
    receipt = {
        "status": "parallel_training_started", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "old_supervisor_pid": old_pid, "new_supervisor_pid": successor.pid, "preserved_worker": marker,
        "active_jobs": state["active_jobs"], "shared_plan_and_dispatch_sha256": before,
        "queue_script_sha256": digest(new_path),
    }
    queue.save(root / "west_b_parallel_deployment.json", receipt)
    print(f"West B manager {successor.pid} owns original worker {marker['pid']} and new formal worker "
          f"{state['active_jobs'][1]['worker_pid']}", flush=True)


if __name__ == "__main__":
    main()
