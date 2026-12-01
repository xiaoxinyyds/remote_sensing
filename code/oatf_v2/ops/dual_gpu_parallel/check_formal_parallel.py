"""Verify the real two-worker queues, memory headroom, and combined progress preview."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shlex
import sys


TASK = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK.parent / "oatf_aliyun_dispatch_20261201"))
from deploy_dispatch import A10_ROOT, AUTODL_ROOT, AUTODL_PYTHON, SHARED, command, get_json, gpu, origin


HOST_PROBE = '''
import json,os,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path

root=Path(sys.argv[1])
state=json.loads((root/"queue_state.json").read_text())
active=state.get("active_jobs",[])
jobs=[]
for job in active:
    run=root/"runs"/job["model"]/("fold_"+str(job["fold"]))
    path=run/"progress.json"
    progress=json.loads(path.read_text()) if path.exists() else {}
    conf=run/"run_config.json"
    config=json.loads(conf.read_text())["config"]["training"] if conf.exists() else {}
    pid=job.get("worker_pid")
    argv=[os.fsdecode(x) for x in (Path("/proc",str(pid))/"cmdline").read_bytes().split(bytes(1)) if x]
    live=Path("/proc",str(pid),"stat").read_text().rpartition(")")[2].split()[0]
    assert live not in {"Z","X"} and "--run-dir" in argv and Path(argv[argv.index("--run-dir")+1])==run
    assert "--max-train-batches" not in argv and argv[argv.index("--fold")+1]==str(job["fold"])
    keys=("phase","epoch","epochs","batch","total_batches","best_epoch","best_val_score","updated_at_utc")
    jobs.append({**job,"progress":{key:progress.get(key) for key in keys},"training":config})
args=["nvidia-smi","--query-compute-apps=pid,used_gpu_memory","--format=csv,noheader,nounits"]
processes=[line for line in subprocess.check_output(args,text=True).splitlines() if "," in line]
args=["nvidia-smi","--query-gpu=memory.free,memory.used,utilization.gpu","--format=csv,noheader,nounits"]
free,used,util=map(int,subprocess.check_output(args,text=True).strip().split(", "))
print(json.dumps({"queue_pid":state["pid"],"queue_status":state["status"],"completed":state["completed"],
    "active":jobs,"free_mib":free,"used_mib":used,"gpu_util_pct":util,
    "gpu_workers":[int(line.split(", ",1)[0]) for line in processes],
    "utc":datetime.now(timezone.utc).isoformat()}))
'''

PREVIEW_PROBE = '''
import json,os,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1])
state=json.loads((root/"monitor/state.json").read_text())
process=Path("/proc",str(state["pid"]))
argv=[os.fsdecode(x) for x in (process/"cmdline").read_bytes().split(bytes(1)) if x]
assert argv.count("--loop")==1 and any("monitor_earlystop_a10_v4.py" in a for a in argv)
argv[argv.index("--loop")]="--dry-run"
preview=subprocess.check_output(argv,cwd=process/"cwd",encoding="utf-8",text=True,timeout=35)
out={key:state.get(key) for key in ("active","pid","interval_seconds","last_attempt_at_utc","next_due_at")}
out["provider_code"]=state.get("last_delivery",{}).get("provider_code")
out["preview"]=preview
print(json.dumps(out))
'''


def a10_probe():
    return json.loads(gpu(shlex.join(["python3", "-c", HOST_PROBE, A10_ROOT])))


def west_b_probe():
    with origin("west_b") as connection, connection.open_sftp() as sftp:
        raw = json.loads(command(connection, [AUTODL_PYTHON, "-c", HOST_PROBE, AUTODL_ROOT]))
        mirror = get_json(sftp, f"{SHARED}/west_b/queue_state.json")
        raw["mirrored_jobs"] = [x["id"] for x in mirror.get("active_jobs", [])]
        return raw


def reporter_probe():
    with origin("west_e") as client:
        return json.loads(command(client, [AUTODL_PYTHON, "-c", PREVIEW_PROBE, AUTODL_ROOT]))


def check_jobs(record, expected):
    assert {job["id"] for job in record["active"]} == expected
    assert record["free_mib"] >= 4096
    assert {job["worker_pid"] for job in record["active"]} == set(record["gpu_workers"])
    checked = datetime.fromisoformat(record["utc"])
    for job in record["active"]:
        progress = job["progress"]
        assert progress["epoch"] >= 1
        assert checked - datetime.fromisoformat(progress["updated_at_utc"]) < timedelta(minutes=3)
        assert job["training"]["batch_size"] == 4 and job["training"]["seed"] == 1
        assert job["training"]["early_stopping"] == {"min_epochs": 40, "patience": 15, "min_delta": 0.0}


def main():
    with ThreadPoolExecutor() as pool:
        tasks = {name: pool.submit(probe) for name, probe in (
            ("a10", a10_probe), ("west_b", west_b_probe), ("reporter", reporter_probe)
        )}
        result = {name: task.result() for name, task in tasks.items()}
    check_jobs(result["a10"], {"utae_segmask-f3", "utae_segmask-f4"})
    check_jobs(result["west_b"], {"maestro_lr1e4-f1", "ours-f3"})
    assert set(result["west_b"]["mirrored_jobs"]) == {"maestro_lr1e4-f1", "ours-f3"}
    report = result["reporter"]
    assert report["active"] and report["interval_seconds"] == 1800
    assert report["preview"].count("正式任务 2 ·") == 2
    assert report["preview"].count("并行测速") == 2
    report["next_due_beijing"] = datetime.fromtimestamp(
        report["next_due_at"], timezone(timedelta(hours=8))
    ).isoformat()
    path = TASK / "outputs" / "formal_parallel_verified.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {host: {"jobs": [job["id"] for job in result[host]["active"]],
                      "progress": [job["progress"] for job in result[host]["active"]],
                      "free_mib": result[host]["free_mib"]} for host in ("a10", "west_b")}
    summary["next_due_beijing"] = report["next_due_beijing"]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
