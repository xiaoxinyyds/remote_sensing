"""Mirror verified A10 fold completion into the AutoDL shared queue directory."""

from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path("/root/autodl-tmp/oatf_v2_pastis_r_20261129")
SHARED = Path("/autodl-fs/data/oatf_v2_pastis_r_20261129")
CREDENTIALS = ROOT / "credentials"
SNAPSHOT = [
    "ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
    "-o", "IdentitiesOnly=yes", "-o", "ConnectTimeout=12", "-o", "ClearAllForwardings=yes",
    "-o", f"UserKnownHostsFile={CREDENTIALS / 'aliyun_a10_monitor_known_hosts'}",
    "-i", str(CREDENTIALS / "aliyun_a10_monitor"), "--", "ecs-user@47.102.219.94",
]


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def sync():
    data = subprocess.check_output(
        SNAPSHOT, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", timeout=25,
    )
    snapshot = json.loads(data)
    if snapshot.get("version") != 1:
        raise ValueError("Unexpected A10 snapshot version")
    assignments = json.loads((SHARED / "aliyun_dispatch.json").read_text(encoding="utf-8"))
    plan = json.loads((SHARED / "queue_plan.json").read_text(encoding="utf-8"))
    jobs = {job["id"]: job for queue in plan.values() for job in queue}
    for job_id, result in snapshot.get("completed_results", {}).items():
        if assignments.get(job_id) != "aliyun_a10" or job_id not in jobs:
            continue
        job = jobs[job_id]
        if (
            result.get("model") == job["model"]
            and result.get("experiment_fold") == job["fold"]
            and result.get("formal_result") is True
            and result.get("scenarios", {}).get("none", {}).get("complete_coverage") is True
        ):
            receipt = SHARED / "aliyun_a10_receipts" / f"{job_id}.json"
            if not receipt.exists():
                save(receipt, result)
                print(f"{datetime.now(timezone.utc).isoformat()} verified {job_id}", flush=True)
    save(SHARED / "aliyun_a10" / "snapshot.json", snapshot)


def main():
    with (ROOT / "aliyun_results_sync.lock").open("a", encoding="ascii") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                sync()
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                print(f"{datetime.now(timezone.utc).isoformat()} {type(error).__name__}: {error}", flush=True)
            time.sleep(45)


if __name__ == "__main__":
    main()
