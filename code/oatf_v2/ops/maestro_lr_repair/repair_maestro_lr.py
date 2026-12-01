"""Retire the collapsed MAESTRO recipe and validate the isolated LR correction."""
import argparse
from datetime import datetime, timezone
import fcntl
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from linux_pidfd import open_pidfd, terminate_pidfd


METHOD = "maestro_lr1e4"
HISTORY_CEILING = "maestro_lr_repair_20261130"
HOST = "west_b"
FOLD = 2
EXPECTED_VALIDATION = 496
MIN_MIOU = 10.0
TRAIN_CAP = 80
MAX_EPOCHS = 2


def main(args):
    sys.path.insert(0, str(args.root))
    from queue_earlystop import read, save

    root, shared = args.root, args.shared
    notes = root / HISTORY_CEILING
    old_ready = shared / "adapters" / "maestro.json"
    marker = shared / "adapters" / f"{METHOD}.json"
    plan_path = shared / "queue_plan.json"
    preflight = notes / "fold_2_native_preflight"
    release = shared / "acceptance.json"

    def receipt(phase, **fields):
        payload = {"phase": phase, "updated_at_utc": datetime.now(timezone.utc).isoformat(), **fields}
        save(notes / "repair_state.json", payload)
        print(payload, flush=True)

    def queue_state():
        return read(root / "queue_state.json", {})

    def epoch(run):
        history = read(run / "history.json", [])
        return history[-1]["epoch"] if history else 0

    def queue_command():
        return [sys.executable, "-B", "-u", str(root / "queue_earlystop.py"),
                "--root", str(root), "--shared", str(shared), "--host", HOST,
                "--data-root", str(args.data_root)]

    def launch_queue():
        with (root / "queue_maestro_lr_recovery.log").open("ab") as log:
            worker = subprocess.Popen(queue_command(), cwd=root, start_new_session=True,
                                      stdout=log, stderr=log, stdin=subprocess.DEVNULL)
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline and worker.poll() is None:
            live = queue_state()
            if live.get("pid") == worker.pid and any(job["model"] == METHOD for job in live["jobs"]):
                return worker.pid
            time.sleep(0.5)
        raise RuntimeError("West B queue did not publish the corrected plan")

    def stop_old_queue():
        state = queue_state()
        current = state.get("current")
        if not current or current["model"] != "maestro" or current["id"] != "maestro-f2":
            raise RuntimeError("Expected the old west B MAESTRO fold 2 to own the GPU")
        pid = state["pid"]
        command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        if not any(Path(os.fsdecode(arg)).name == "queue_earlystop.py" for arg in command):
            raise RuntimeError("Queue PID does not identify a known supervisor")
        if os.fsencode(root) not in command or HOST.encode() not in command:
            raise RuntimeError("Queue PID has unexpected arguments")
        run = root / "runs" / "maestro" / "fold_2"
        start = epoch(run)
        progress = read(run / "progress.json", {})
        fraction = (progress.get("batch") or 0) / max(1, progress.get("total_batches") or 1)
        # Finish the current epoch when already in its latter half.
        finishing = progress.get("phase") in {"val", "validation", "validate"} or fraction >= 0.5
        receipt("retiring_old_fold", old_committed_epoch=start, waiting_for_epoch_end=finishing)
        if finishing:
            deadline = time.monotonic() + 720
            while time.monotonic() < deadline and epoch(run) <= start:
                live = queue_state()
                if live.get("pid") != pid or (live.get("current") or {}).get("id") != current["id"]:
                    raise RuntimeError("Queue changed while waiting for old MAESTRO checkpoint")
                time.sleep(2)
        if queue_state().get("pid") != pid or (queue_state().get("current") or {}).get("id") != current["id"]:
            raise RuntimeError("Current queue changed before retirement")
        handle = open_pidfd(pid)
        try:
            terminate_pidfd(handle)
            with (root / "queue.lock").open("a") as lock:
                deadline = time.monotonic() + 90
                while True:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("West B queue did not release its supervisor lock")
                        time.sleep(0.5)
        finally:
            os.close(handle)
        # Capture metadata only. Both old checkpoint files remain in their original run directories.
        backup = notes / "old_result_metadata"
        for fold in (1,2):
            source = root / "runs" / "maestro" / f"fold_{fold}"
            target = backup / f"fold_{fold}"
            target.mkdir(parents=True,exist_ok=True)
            for name in ("history.json", "run_config.json", "progress.json", "split_patch_ids.json",
                         "normalization.json", "test_results.json", "queue_train.log"):
                if (source/name).is_file():
                    shutil.copy2(source/name,target/name)
            if not all((source/name).is_file() for name in ("last.pt","best.pt")):
                raise RuntimeError(f"Expected preserved old fold {fold} checkpoints")
        save(notes / "old_west_b_queue_state.json", state)
        return epoch(run)

    def candidate_score(row):
        valid = row["validation"]["none"]
        conf = valid["confusion_matrix"]
        if len(conf) != 19 or any(len(r) != 19 for r in conf):
            raise ValueError("Expected a 19-class confusion matrix")
        gt = list(map(sum,conf))
        pred = list(map(sum,zip(*conf)))
        iou = [100*conf[i][i] / max(1, gt[i] + pred[i] - conf[i][i]) for i in range(19)]
        positive = [i for i in range(1,19) if iou[i] >= 1.0]
        score = float(valid["metrics"]["mIoU"])
        updated = row["train"]["optimizer_steps"]
        valid_ids = valid["patch_ids"]
        passed = (len(valid_ids)==EXPECTED_VALIDATION and len(set(valid_ids))==EXPECTED_VALIDATION
                  and len(positive) >= 2 and score >= MIN_MIOU and math.isfinite(valid["loss"])
                  and updated >= int(TRAIN_CAP*0.95))
        return {"smoke_epoch":row["epoch"], "mIoU":score, "optimizer_steps":updated,
                "validation_patches":len(valid_ids), "val_loss":valid["loss"],
                "class_IOU":iou, "foreground_classes_iou_at_least_1":positive,
                "background_prediction_pct":100*pred[0]/sum(pred), "preflight_passed":passed}

    def qualify():
        preflight.mkdir(exist_ok=False)
        project = root / "project_earlystop"
        cmd = [sys.executable,"-B","-u","train_v2.py","--config",f"configs/{METHOD}.json",
               "--data-root",str(args.data_root),"--run-dir",str(preflight),"--fold",str(FOLD),
               "--epochs",str(MAX_EPOCHS),"--max-train-batches",str(TRAIN_CAP),"--progress-seconds","20"]
        mirrored = shared / HOST / "runs" / METHOD / f"fold_{FOLD}" / "progress.json"
        save(release, {"status":"running","host":HOST,"current":{"id":f"{METHOD}-preflight",
              "model":METHOD,"fold":FOLD,"phase":"preflight"}})
        scores=[]
        with (preflight/"preflight.log").open("ab") as log:
            runner = subprocess.Popen(cmd,cwd=project,stdout=log,stderr=log,
                                      env={**os.environ,"OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2"})
            try:
                while True:
                    progress = read(preflight/"progress.json")
                    if progress:
                        save(mirrored,progress)
                    for row in read(preflight/"history.json",[])[len(scores):]:
                        score=candidate_score(row)
                        scores.append(score)
                        receipt("preflight_result", observations=scores)
                        if score["preflight_passed"]:
                            return scores
                    if runner.poll() is not None:
                        if runner.returncode != 0:
                            raise RuntimeError(f"Preflight runner returned {runner.returncode}")
                        return scores
                    time.sleep(2)
            finally:
                if runner.poll() is None:
                    runner.terminate()
                    runner.wait(timeout=90)
                save(release,{"status":"finished","host":HOST})

    with (notes / "repair.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if read(notes / "repair_state.json", {}).get("phase") not in {None,"retiring_old_fold"}:
            raise RuntimeError("Repair already started; inspect its receipt")
        if read(old_ready, {}).get("replacement") != METHOD:
            raise RuntimeError("Old MAESTRO readiness was not frozen")
        old_plan = read(notes/"old_queue_plan.json")
        if old_plan != read(plan_path):
            raise RuntimeError("Shared plan has changed since the Old MAESTRO hold")
        for tree in ("project","project_earlystop"):
            cfg=read(root/tree/"configs"/f"{METHOD}.json")
            if not cfg or cfg.get("adapter")!="maestro" or cfg["training"]["lr"] != .0001:
                raise RuntimeError("Corrected configs not installed")
        recent=stop_old_queue()
        new_plan={host:[({**x,"id":f"{METHOD}-f{x['fold']}","model":METHOD}
                         if x["model"]=="maestro" else x) for x in jobs] for host,jobs in old_plan.items()}
        save(marker,{"status":"pending","reason":"full_validation_smoke_pending","lr":.0001})
        save(plan_path,new_plan)
        receipt("preflight_running", old_fold2_saved_epoch=recent, smoke_fold=FOLD,
                max_training_batches_per_epoch=TRAIN_CAP, max_smoke_epochs=MAX_EPOCHS,
                expected_validation_patches=EXPECTED_VALIDATION)
        observations=[]
        issue=None
        try:
            observations=qualify()
        except Exception as exc:
            issue=f"{type(exc).__name__}: {exc}"
        passed=any(x["preflight_passed"] for x in observations)
        save(marker,{"status":"ready" if passed else "blocked","lr":.0001,
                     "verification":"native128_batch4_full_clean_validation",
                     "diagnostic_fold":FOLD,"observations":observations,"issue":issue})
        # Both branches resume B's queue; pending non-MAESTRO jobs stay eligible if repair fails its gate.
        pid=launch_queue()
        receipt("queue_restarted",old_fold2_saved_epoch=recent,corrected_gpu_gate=passed,
                observations=observations,issue=issue,new_queue_pid=pid)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--shared",type=Path,required=True)
    parser.add_argument("--data-root",type=Path,required=True)
    main(parser.parse_args())
