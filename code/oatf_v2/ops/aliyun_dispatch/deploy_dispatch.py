"""Stage and activate PASTIS-R fold assignments after both queues acknowledge them."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time


BASE = Path(__file__).resolve().parent
TRANSFER = BASE.parent / "pastis_aliyun_transfer_20261130"
sys.path.insert(0, str(TRANSFER))
from transfer_access import execute, origin


AUTODL_ROOT = "/root/autodl-tmp/oatf_v2_pastis_r_20261129"
AUTODL_PYTHON = "/root/autodl-tmp/remote_sensing/code/oatf-m2-m3/.venv/bin/python"
AUTODL_DATA = "/root/autodl-tmp/remote_sensing/datasets/PASTIS-R"
SHARED = "/autodl-fs/data/oatf_v2_pastis_r_20261129"
A10_ROOT = "/home/ecs-user/oatf_v2_a10_20261201"
HOSTS = ("west_e", "west_b")
MODEL = "utae_segmask"
OWNER = "aliyun_a10"
FOLD_ORIGIN = {3: "west_b", 4: "west_e", 5: "west_b"}


def gpu(command, data=None):
    return subprocess.check_output(
        ["ssh.exe", "-T", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
         "-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={TRANSFER / 'gpu_known_hosts'}",
         "-o", "ConnectTimeout=10", "-i", "E:/remote_sensing/_pastis-transfer-shanghai.pem",
         "ecs-user@47.102.219.94", command],
        input=data, text=True, encoding="utf-8", timeout=80,
    )


def command(client, arguments):
    result = execute(client, shlex.join(arguments), timeout=80)
    if result["rc"] != 0:
        raise RuntimeError((result["error"] or result["out"]).strip())
    return result["out"]


def get_json(sftp, path):
    with sftp.open(path) as handle:
        return json.load(handle)


def put_atomic(sftp, path, data):
    temp = path + ".dispatch.tmp"
    with sftp.open(temp, "wb") as handle:
        handle.write(data)
    sftp.chmod(temp, 0o644)
    sftp.posix_rename(temp, path)


def missing(sftp, path):
    try:
        sftp.stat(path)
    except FileNotFoundError:
        return True
    return False


def stage_host(host):
    with origin(host) as client, client.open_sftp() as sftp:
        for filename in ("queue_aliyun.py", "rollout_aliyun_queue.py") + (
            ("sync_aliyun_results.py",) if host == "west_e" else ()
        ):
            path = f"{AUTODL_ROOT}/{filename}"
            put_atomic(sftp, path, (BASE / filename).read_bytes())
            command(client, [AUTODL_PYTHON, "-c",
                             'import ast,sys; ast.parse(open(sys.argv[1],encoding="utf-8").read())', path])
    return host


def stage():
    with origin("west_e") as client, client.open_sftp() as sftp:
        ledger = f"{SHARED}/aliyun_dispatch.json"
        if missing(sftp, ledger):
            put_atomic(sftp, ledger, b"{}\n")
    with ThreadPoolExecutor() as pool:
        hosts = list(pool.map(stage_host, HOSTS))
    print(json.dumps({"staged": hosts}), flush=True)


def rollout_host(host):
    with origin(host) as client, client.open_sftp() as sftp:
        state = get_json(sftp, f"{AUTODL_ROOT}/queue_state.json")
        pid = int(state["pid"])
        proc = command(client, ["cat", f"/proc/{pid}/cmdline"])
        if f"{AUTODL_ROOT}/queue_aliyun.py" in proc.split("\0"):
            return get_json(sftp, f"{AUTODL_ROOT}/.queue_aliyun_rollout.json")
        result = command(client, [
            AUTODL_PYTHON, "-B", f"{AUTODL_ROOT}/rollout_aliyun_queue.py", "--root", AUTODL_ROOT,
            "--shared", SHARED, "--host", host, "--data-root", AUTODL_DATA,
        ])
        return json.loads(result)


def rollouts():
    with ThreadPoolExecutor() as pool:
        done = list(pool.map(rollout_host, HOSTS))
    print(json.dumps({"rollouts": done}), flush=True)
    return done


def verify_host(host, candidates, acknowledged):
    with origin(host) as client, client.open_sftp() as sftp:
        local = get_json(sftp, f"{AUTODL_ROOT}/queue_state.json")
        mirror = get_json(sftp, f"{SHARED}/{host}/queue_state.json")
        pid = int(local["pid"])
        proc = command(client, ["cat", f"/proc/{pid}/cmdline"])
        if f"{AUTODL_ROOT}/queue_aliyun.py" not in proc.split("\0") or mirror["pid"] != pid:
            raise RuntimeError(f"{host} queue successor not confirmed")
        if local.get("dispatch_conflict") or local.get("dispatch_error"):
            raise RuntimeError(f"{host} has an assignment conflict")
        status = {job["id"]: job for job in local["jobs"]}
        other_status = {job["id"]: job for job in mirror["jobs"]}
        for candidate in candidates:
            fold = candidate["fold"]
            job_id = candidate["id"]
            path = f"{AUTODL_ROOT}/runs/{MODEL}/fold_{fold}"
            if not missing(sftp, path):
                raise RuntimeError(f"{host} already contains training output for {job_id}")
            if candidate["original_queue"] == host:
                permitted = {"delegated"} if acknowledged else {"queued", "waiting"}
                if status.get(job_id, {}).get("status") not in permitted:
                    raise RuntimeError(f"{host} has not reported {permitted} for {job_id}")
                if other_status.get(job_id, {}).get("status") not in permitted:
                    raise RuntimeError(f"{host} mirror has not reported {permitted} for {job_id}")
                if acknowledged and status[job_id].get("owner") != OWNER:
                    raise RuntimeError(f"{host} has not acknowledged the owner of {job_id}")
        return {"pid": pid, "current": local.get("current"), "jobs": [job["id"] for job in local["jobs"]]}


def plan_hash(sftp):
    with sftp.open(f"{SHARED}/queue_plan.json", "rb") as file:
        raw = file.read()
    return json.loads(raw), sha256(raw).hexdigest()


def sync_start():
    with origin("west_e") as client:
        script = f"""cd {AUTODL_ROOT} || exit 1
if ! test -f aliyun_results_sync.pid || ! kill -0 "$(cat aliyun_results_sync.pid)" 2>/dev/null; then
    nohup {AUTODL_PYTHON} -B -u sync_aliyun_results.py > aliyun_results_sync.log 2>&1 < /dev/null &
    echo $! > aliyun_results_sync.pid
fi
cat aliyun_results_sync.pid
"""
        return int(command(client, ["bash", "-c", script]).strip())


def activate(folds):
    preflight = json.loads(gpu(f"cat {A10_ROOT}/preflight.json"))["folds"]
    candidates = []
    for fold in folds:
        if not preflight.get(str(fold), {}).get("passed"):
            raise RuntimeError(f"Fold {fold} must pass the 4 GiB preflight first")
        candidates.append({
            "id": f"{MODEL}-f{fold}", "model": MODEL, "fold": fold, "original_queue": FOLD_ORIGIN[fold],
        })
    existing = gpu(f"if test -f {A10_ROOT}/dispatch_authorized.json; "
                   f"then cat {A10_ROOT}/dispatch_authorized.json; fi").strip()
    if existing:
        active = json.loads(existing)
        if [job["id"] for job in active["jobs"]] != [job["id"] for job in candidates]:
            raise RuntimeError("A10 already has different assignments")
        print(existing, flush=True)
        return

    with origin("west_e") as client, client.open_sftp() as sftp:
        plan, before = plan_hash(sftp)
        for candidate in candidates:
            if not any(job["id"] == candidate["id"] and job["model"] == MODEL
                       and job["fold"] == candidate["fold"] for job in plan[candidate["original_queue"]]):
                raise RuntimeError(f"Missing original queue item {candidate['id']}")
        ledger = f"{SHARED}/aliyun_dispatch.json"
        assignments = {job["id"]: OWNER for job in candidates}
        current = get_json(sftp, ledger)
    if current not in ({}, assignments):
        raise RuntimeError("Unexpected existing A10 dispatch ownership")
    if not current:
        for host in HOSTS:
            verify_host(host, candidates, acknowledged=False)
        with origin("west_e") as client, client.open_sftp() as sftp:
            if get_json(sftp, ledger):
                raise RuntimeError("A10 dispatch ownership changed during staging")
            put_atomic(sftp, ledger, (json.dumps(assignments, indent=2) + "\n").encode("utf-8"))

    deadline = time.monotonic() + 90
    while True:
        try:
            approvals = {host: verify_host(host, candidates, acknowledged=True) for host in HOSTS}
            break
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(3)
    with origin("west_e") as client, client.open_sftp() as sftp:
        _, after = plan_hash(sftp)
        if before != after or get_json(sftp, ledger) != assignments:
            raise RuntimeError("Queue plan or ownership changed before activation")

    payload = {
        "jobs": [{**job, "acknowledged_by": job["original_queue"]} for job in candidates],
        "queue_plan_sha256_before": before, "queue_plan_sha256_after": after,
        "auto_dl_acknowledgements": approvals, "preflight": {str(fold): preflight[str(fold)] for fold in folds},
        "verified_at_utc": datetime.now(timezone.utc).isoformat(), "sync_pid": sync_start(),
    }
    encoded = json.dumps(payload, indent=2) + "\n"
    gpu(f"set -e; umask 077; cd {A10_ROOT}; cat > dispatch_authorized.tmp; "
        "mv dispatch_authorized.tmp dispatch_authorized.json; "
        "sudo -n systemctl start oatf-v2-a10-queue.service", encoded)
    (BASE / "outputs" / "dispatch_receipt.json").write_text(encoded, encoding="utf-8")
    print(encoded, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "rollout", "activate"))
    parser.add_argument("--folds", type=int, nargs="+", choices=tuple(FOLD_ORIGIN), default=list(FOLD_ORIGIN))
    args = parser.parse_args()
    if args.action == "stage":
        stage()
    elif args.action == "rollout":
        rollouts()
    else:
        activate(args.folds)


if __name__ == "__main__":
    main()
