#!/usr/bin/env python3
"""Report one host's OATF-Net V2.1 folds to WeChat via ServerChan."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import threading
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dual_gpu_parallel"))
from monitor_earlystop_a10_v4 import BEIJING, INTERVAL, number, progress_timestamp, send, write_json


EXPERIMENT = "v21_pastis_final"
MODEL = "ours_v21"
TEST_COUNTS = (496, 487, 494, 474, 482)
ALL_FOLDS = (1, 2, 3, 4, 5)
POLL_SECONDS = 12
REVISION = "oatf_v21_bc_1"
FAILURE_STATES = {"error", "failed", "stopped", "cancelled", "canceled", "oom"}
PHASE_NAMES = {
    "starting": "正在部署", "preflight": "原图短测", "benchmark": "速度与显存检查",
    "queued": "待训练", "running": "训练中", "train": "训练", "val": "验证", "test": "测试",
    "initializing": "初始化", "epoch_complete": "完成本轮", "training_complete": "训练完成",
    "resume": "正在续跑", "retrying": "等待重试", "attention": "有任务需要检查", "stopping": "正在停止",
    "detached": "正在交接训练控制器", "waiting": "等待训练",
}


def object_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def short_message(value):
    if not isinstance(value, str):
        return ""
    clean = re.sub(r"https?://[^\s]+", "[链接]", " ".join(value.split()))
    clean = re.sub(r"SCT[A-Za-z0-9_-]{8,256}", "[凭据]", clean)
    return clean[:240]


def status_value(value):
    return value if isinstance(value, str) else None


def result_metrics(root, fold):
    report = object_json(root / "runs" / MODEL / f"fold_{fold}" / "test_results.json")
    if (report.get("formal_result") is not True or report.get("training_completion_verified") is not True
            or report.get("experiment_fold") != fold or report.get("experiment") != EXPERIMENT):
        return None
    scenarios = report.get("scenarios")
    clean = scenarios.get("none") if isinstance(scenarios, dict) else None
    if not isinstance(clean, dict) or clean.get("complete_coverage") is not True:
        return None
    expected_ids = clean.get("expected_test_ids")
    observed_ids = clean.get("patch_ids")
    expected_count = TEST_COUNTS[fold - 1]
    if (clean.get("sample_count") != expected_count or not isinstance(expected_ids, list)
            or not isinstance(observed_ids, list) or len(expected_ids) != expected_count
            or len(observed_ids) != expected_count or any(type(i) is not int for i in expected_ids + observed_ids)
            or len(set(expected_ids)) != expected_count or sorted(expected_ids) != sorted(observed_ids)):
        return None
    metrics = clean.get("metrics")
    if not isinstance(metrics, dict) or number(metrics.get("mIoU")) is None:
        return None
    return metrics


def scope_matches_queue(queue, folds):
    assigned = queue.get("assigned_folds")
    if not isinstance(assigned, list):
        jobs = queue.get("jobs")
        if isinstance(jobs, list):
            assigned = [job.get("fold") for job in jobs if isinstance(job, dict)]
    if not isinstance(assigned, list):
        return False
    return all(type(fold) is int for fold in assigned) and sorted(assigned) == list(folds)


def active_jobs(queue, folds):
    jobs = queue.get("active_jobs")
    if not isinstance(jobs, list):
        current = queue.get("current")
        jobs = [current] if isinstance(current, dict) else []
    if not jobs and isinstance(queue.get("jobs"), list):
        jobs = [job for job in queue["jobs"] if isinstance(job, dict) and job.get("status") == "running"]
    return [job for job in jobs if isinstance(job, dict) and type(job.get("fold")) is int and job["fold"] in folds]


def observe(root, folds):
    phase = object_json(root / "phase.json")
    queue = object_json(root / "queue_state.json")
    queue_current = scope_matches_queue(queue, folds)
    complete = {}
    for fold in folds:
        metrics = result_metrics(root, fold)
        if metrics is not None:
            complete[fold] = metrics
    if queue and not queue_current:
        return "detached", None, complete, queue, "等待本机折次分配写入。"
    status = status_value(queue.get("status")) or status_value(phase.get("status")) or "starting"
    message = (queue.get("message") or queue.get("reason")) if queue else phase.get("message")
    if queue_current and status in {"complete", "completed", "done"}:
        if len(complete) == len(folds):
            return status, "success", complete, queue, message
        return "error", "failure", complete, queue, "队列已结束，需核对缺少的正式测试结果。"
    return status, "failure" if status in FAILURE_STATES else None, complete, queue, message


def progress_lines(progress, now, label):
    phase = PHASE_NAMES.get(status_value(progress.get("phase")), "准备中")
    parts = [label, phase]
    epoch, epochs = number(progress.get("epoch")), number(progress.get("epochs"))
    batch, total = number(progress.get("batch")), number(progress.get("total_batches"))
    if epoch and epochs:
        parts.append(f"第 {int(epoch)}/{int(epochs)} 轮")
    if batch and total:
        parts.append(f"第 {int(batch)}/{int(total)} 批")
    lines = ["**" + " · ".join(parts) + "**"]
    best, score = number(progress.get("best_epoch")), number(progress.get("best_val_score"))
    if best and score is not None:
        lines.append(f"最佳验证 mIoU {score:.2f}%（第 {int(best)} 轮）")
    lr = number(progress.get("lr"))
    if lr is not None:
        lines.append(f"学习率 {lr:.2e}")
    stamp = progress_timestamp(progress)
    if stamp:
        lines.append(f"更新于北京时间 {stamp.astimezone(BEIJING):%m-%d %H:%M:%S}")
        if now - stamp >= timedelta(minutes=10):
            lines.append("此折进度已超过 10 分钟未刷新。")
    return lines


def gpu_summary():
    try:
        info = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            timeout=5, text=True, stderr=subprocess.DEVNULL,
        )
        free, usage = (int(value.strip()) for value in info.splitlines()[0].split(","))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return ""
    return f"空闲显存 {free / 1024:.2f} GiB · GPU 利用率 {usage}%"


def render(root, now, snapshot, host_label, folds):
    status, terminal, complete, queue, message = snapshot
    headline = {"success": "本机各折已完成", "failure": "需要检查"}.get(terminal)
    headline = headline or PHASE_NAMES.get(status, "训练进度")
    local = now.astimezone(BEIJING)
    title = f"OATF-Net V2.1 · {host_label} · {headline} · {local:%m-%d %H:%M}"
    lines = [f"**{headline} · 正式测试 {len(complete)}/{len(folds)} 折**",
             "本机负责 " + "、".join(f"第 {fold} 折" for fold in folds)]
    message = short_message(message)
    if message:
        lines.append(message)
    if terminal == "failure" and isinstance(queue.get("jobs"), list):
        failed = [job["fold"] for job in queue["jobs"] if isinstance(job, dict)
                  and job.get("status") == "failed" and type(job.get("fold")) is int and job["fold"] in folds]
        if failed:
            lines.append("需检查 " + "、".join(f"第 {fold} 折" for fold in failed))
    for job in active_jobs(queue, folds):
        fold = job["fold"]
        progress = object_json(root / "runs" / MODEL / f"fold_{fold}" / "progress.json")
        lines.extend(["", *progress_lines(progress, now, f"第 {fold} 折")])
    if not queue and status == "preflight":
        progress = object_json(root / "preflight" / f"fold_{folds[0]}" / "progress.json")
        if progress:
            lines.extend(["", *progress_lines(progress, now, "第 1 折短测")])
    if complete:
        lines.extend(["", "测试 mIoU · " + "，".join(f"第 {fold} 折 {m['mIoU']:.2f}%" for fold, m in complete.items())])
    if terminal is None:
        stamp = progress_timestamp(queue)
        if stamp and now - stamp >= timedelta(minutes=10):
            lines.append("队列状态已超过 10 分钟未刷新。")
        gpu = gpu_summary()
        if gpu:
            lines.extend(["", gpu])
    lines.append(f"北京时间 {local:%Y-%m-%d %H:%M:%S}")
    return title, "  \n".join(lines)


def retry_seconds(delivery, consecutive_errors):
    if delivery.get("http_status") == 429 or number(delivery.get("provider_code")) is not None:
        return INTERVAL
    if delivery.get("result") in {"credential_invalid", "credential_unreadable"}:
        return INTERVAL
    return min(INTERVAL, 120 * 2 ** min(consecutive_errors - 1, 4))


def run_loop(root, directory, key_file, host_label, folds):
    import fcntl

    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    state_path = directory / "state.json"
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    with (directory / "monitor.lock").open("a", encoding="ascii") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 2
        state = object_json(state_path)
        if state.get("assigned_folds", list(ALL_FOLDS)) != list(folds):
            state.pop("last_observed_terminal", None)
            state.pop("accepted_terminal_status", None)
        state.update(pid=os.getpid(), active=True, reporter_revision=REVISION, interval_seconds=INTERVAL,
                     host_label=host_label, assigned_folds=list(folds))
        try:
            while not stop.is_set():
                now = datetime.now(timezone.utc)
                stamp = now.timestamp()
                state["heartbeat_at_utc"] = now.isoformat()
                snapshot = observe(root, folds)
                terminal = snapshot[1]
                state["queue_terminal"] = terminal is not None
                state["terminal_status"] = terminal
                if terminal is not None and state.get("accepted_terminal_status") == terminal:
                    break
                if terminal != state.get("last_observed_terminal"):
                    state["last_observed_terminal"] = terminal
                    state.pop("accepted_terminal_status", None)
                    # Completion gets its own delivery, even between progress ticks.
                    if terminal is not None and not state.get("delivery_errors"):
                        state["next_due_at"] = stamp
                if stamp >= (number(state.get("next_due_at")) or 0):
                    title, body = render(root, now, snapshot, host_label, folds)
                    state.update(last_attempt_at_utc=now.isoformat(), next_due_at=stamp + INTERVAL)
                    write_json(state_path, state)
                    delivery = send(key_file, title, body)
                    state["last_delivery"] = delivery
                    if delivery["accepted"]:
                        state.update(last_accepted_at_utc=now.isoformat(), delivery_errors=0)
                        if terminal is not None:
                            state["accepted_terminal_status"] = terminal
                    else:
                        errors = (number(state.get("delivery_errors")) or 0) + 1
                        state.update(delivery_errors=errors, next_due_at=stamp + retry_seconds(delivery, errors))
                    write_json(state_path, state)
                    print(json.dumps(delivery, ensure_ascii=False), flush=True)
                    if terminal is not None and delivery["accepted"]:
                        break
                else:
                    write_json(state_path, state)
                stop.wait(POLL_SECONDS)
        finally:
            state.update(active=False, heartbeat_at_utc=datetime.now(timezone.utc).isoformat())
            write_json(state_path, state)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("--sendkey-file", type=Path)
    parser.add_argument("--host-label", required=True)
    parser.add_argument("--folds", type=int, choices=ALL_FOLDS, nargs="+", required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--loop", action="store_true")
    args = parser.parse_args()
    host_label = short_message(args.host_label)
    if not host_label or len(host_label) > 20:
        parser.error("--host-label must contain 1 to 20 characters")
    folds = tuple(sorted(set(args.folds)))
    if len(folds) != len(args.folds):
        parser.error("--folds cannot repeat a fold")
    root = args.root.resolve(strict=True)
    if args.dry_run:
        title, body = render(root, datetime.now(timezone.utc), observe(root, folds), host_label, folds)
        print(f"{title}\n\n{body}")
        return 0
    if args.sendkey_file is None or not args.sendkey_file.is_absolute():
        parser.error("--sendkey-file requires an absolute path for --loop")
    try:
        mode = args.sendkey_file.stat().st_mode
    except OSError:
        parser.error("The protected credential file is unavailable")
    if not stat.S_ISREG(mode) or stat.S_IMODE(mode) & 0o077:
        parser.error("The credential must be a regular file readable only by its owner")
    return run_loop(root, args.state_dir or root / "monitor", args.sendkey_file, host_label, folds)


if __name__ == "__main__":
    raise SystemExit(main())
