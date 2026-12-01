"""Collect West B trial measurements and the solo OATF cross-host reference."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys


WORKSPACE = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKSPACE.parent / "oatf_aliyun_dispatch_20261201"))
from deploy_dispatch import AUTODL_PYTHON, AUTODL_ROOT, SHARED, command, get_json, missing, origin, put_atomic


SIDECAR = f"{SHARED}/west_b/parallel_trial.json"
TRIAL = f"{AUTODL_ROOT}/dual_gpu_trials/20261201_west_b_ours_fold3/trial_measurement.json"
REFERENCE = r"""
from collections import deque
from datetime import datetime
from hashlib import sha256
import json, re, sys
from pathlib import Path
from statistics import median
r=Path(sys.argv[1])
q=json.loads((r/'queue_state.json').read_text())
assert q['current']['id']=='ours-f2'
directory=r/'runs/ours/fold_2'
regex=re.compile(r'^\[(.+)\] train epoch=(\d+)/\d+ batch=(\d+)/\d+')
with (directory/'queue_train.log').open(encoding='utf-8',errors='replace') as f:
    lines=deque(f,maxlen=600)
points=[(datetime.fromisoformat(m[1]).timestamp(),int(m[2]),int(m[3])) for t in lines if (m:=regex.match(t))]
epochs={}
for a,b in zip(points,points[1:]):
    if a[1]==b[1] and 50<=a[2]<b[2]<356 and b[0]>a[0]:
        epochs.setdefault(a[1],[]).append((b[0]-a[0],b[2]-a[2]))
samples={key:sum(n for _,n in rows)/sum(t for t,_ in rows) for key,rows in epochs.items() if sum(t for t,_ in rows)>120}
tail=dict(list(samples.items())[-6:])
config=r/'project_earlystop/configs/ours.json'
print(json.dumps({'host':'west_e','reference_job':'ours-f2','config_sha256':sha256(config.read_bytes()).hexdigest(),
    'train_rate_by_epoch':tail,'median_train_batches_per_second':median(tail.values()),
    'gpu': 'RTX 4080 SUPER (same accelerator family; distinct host and fold)'}))
"""


def reference():
    with origin("west_e") as c:
        return json.loads(command(c, [AUTODL_PYTHON, "-B", "-c", REFERENCE, AUTODL_ROOT]))


def trial():
    with origin("west_b") as c, c.open_sftp() as sftp:
        if missing(sftp, TRIAL):
            print(json.dumps(get_json(sftp, SIDECAR), ensure_ascii=True))
            raise FileNotFoundError("Companion trial still running")
        result = get_json(sftp, TRIAL)
        digest = command(c, ["sha256sum", f"{AUTODL_ROOT}/project_earlystop/configs/ours.json"]).strip().split()[0]
        return result, digest


def pair_estimate(formal, companion, overlap_formal, overlap_companion):
    formal_batches, companion_batches = 364, 363
    solo_seconds = formal_batches / formal + companion_batches / companion
    shared_seconds = min(formal_batches / overlap_formal, companion_batches / overlap_companion)
    after = max(0.0, (formal_batches - shared_seconds * overlap_formal) / formal)
    after += max(0.0, (companion_batches - shared_seconds * overlap_companion) / companion)
    return solo_seconds, shared_seconds + after


def main():
    with ThreadPoolExecutor(max_workers=2) as pool:
        ref = pool.submit(reference)
        done, digest = pool.submit(trial).result()
        west_e = ref.result()
    outdir = WORKSPACE / "outputs"
    outdir.mkdir(exist_ok=True)
    path = outdir / "west_b_trial.json"
    if done["status"] != "complete":
        path.write_text(json.dumps(done, indent=2) + "\n", encoding="utf-8")
        raise RuntimeError(f"Trial did not complete. Review {path}")
    assert west_e["config_sha256"] == digest
    assert done["formal_pid"] in done["gpu_pids_after"]
    assert done["pid"] not in done["gpu_pids_after"]
    assert done["minimum_free_mib"] >= 4096
    assert min(done["formal_overlap"]["seconds"], done["companion_overlap"]["seconds"]) >= 90
    solo_f = done["formal_solo"]["batches_per_second"]
    overlap_f = done["formal_overlap"]["batches_per_second"]
    overlap_c = done["companion_overlap"]["batches_per_second"]
    solo_c = west_e["median_train_batches_per_second"]
    t_single, t_dual = pair_estimate(solo_f, solo_c, overlap_f, overlap_c)
    metrics = {
        "solo_formal_batch_per_second": solo_f,
        "overlap_formal_batch_per_second": overlap_f,
        "approx_solo_companion_batch_per_second": solo_c,
        "overlap_companion_batch_per_second": overlap_c,
        "minimum_free_mib": done["minimum_free_mib"],
        "formal_relative_throughput": overlap_f / solo_f,
        "companion_relative_throughput_estimate": overlap_c / solo_c,
        "estimated_training_speedup": overlap_f / solo_f + overlap_c / solo_c,
        "estimated_mixed_pair_train_only_serial_seconds": t_single,
        "estimated_mixed_pair_train_only_parallel_seconds": t_dual,
        "estimated_mixed_pair_train_only_time_savings_pct": 100 * (1 - t_dual / t_single),
    }
    done["reference"] = west_e
    done["metrics"] = metrics
    done["scope"] = ("Concurrent train-phase measurements; companion validation is shortened. "
                     "The companion solo baseline uses the same config and GPU family on a different "
                     "host and fold; full round and overall experiment lift have not been measured.")
    path.write_text(json.dumps(done, indent=2) + "\n", encoding="utf-8")
    with origin("west_b") as c, c.open_sftp() as sftp:
        sidecar = get_json(sftp, SIDECAR)
        assert sidecar["status"] == "complete" and sidecar["pid"] == done["pid"]
        sidecar["metrics"] = metrics
        put_atomic(sftp, SIDECAR, (json.dumps(sidecar, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    print(json.dumps(metrics, indent=2))
    print(path)


if __name__ == "__main__":
    main()
