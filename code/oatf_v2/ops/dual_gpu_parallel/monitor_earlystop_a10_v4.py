#!/usr/bin/env python3
"""Report progress for the V2 PASTIS-R queues via ServerChan Turbo."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import threading
import time
from urllib import error, parse, request


INTERVAL = 1800
A10_STALE_AFTER = timedelta(minutes=10)
BEIJING = timezone(timedelta(hours=8))
FINISHED = {"complete", "completed", "finished", "done", "stopped", "failed", "error", "cancelled", "canceled"}
PROGRESS_KEYS = (
    "status", "phase", "epoch", "epochs", "batch", "total_batches", "eta_seconds", "eta_seconds_phase",
    "elapsed_seconds_run", "best_epoch", "best_val_score", "best_val_miou", "loss",
    "updated_at_utc", "progress_fraction", "epoch_seconds",
)
STATUS_ZH = {
    "starting": "启动中", "running": "运行中", "training": "训练中", "pending": "待运行", "queued": "已排队",
    "preparing": "准备中", "retrying": "等待重试", "attention": "有任务需要检查", "waiting": "等待", "blocked": "有待解决的前置条件", "failed": "训练失败", "error": "出现错误",
    "stopped": "已停止", "complete": "完成", "completed": "完成", "finished": "完成", "done": "完成",
    "cancelled": "已取消", "canceled": "已取消", "paused": "暂停", "uninitialized": "等待队列写入",
    "stalled": "进度停滞", "recovering": "恢复中", "restarting": "恢复中", "stopping": "正在停止",
}
PHASE_ZH = {
    "train": "训练", "training": "训练", "validate": "验证", "validation": "验证", "val": "验证",
    "test": "测试", "test_complete": "测试完成", "smoke": "短试跑", "preflight": "运行检查",
    "initializing": "初始化", "setup": "准备", "complete": "完成", "failed_attempt": "等待重试",
    "recovering": "恢复中", "restarting": "恢复中", "stopping": "正在停止", "stopped": "已停止",
}
TRIAL_METRICS = (
    "solo_formal_batch_per_second", "overlap_formal_batch_per_second",
    "overlap_companion_batch_per_second", "minimum_free_mib", "estimated_training_speedup",
)


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path, payload):
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return value
    return None


def count(value):
    if isinstance(value, (list, dict)):
        return len(value)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return 0


def symbol(value, fallback=None):
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,69}", value):
        if not re.search(r"SCT[A-Za-z0-9_-]{8,}", value):
            return value
    return fallback


def public_progress(progress):
    if not isinstance(progress, dict):
        return {}
    public = {key: number(progress[key]) for key in PROGRESS_KEYS if key in progress}
    for key in ("phase", "status"):
        if key in progress:
            public[key] = symbol(progress[key])
    stamp = progress_timestamp(progress)
    if stamp is not None:
        public["updated_at_utc"] = stamp.isoformat()
    return public


def formal_job(root, job):
    model = symbol(job.get("model"))
    fold = job.get("fold")
    if isinstance(fold, str) and re.fullmatch(r"[1-5]", fold):
        fold = int(fold)
    fold = fold if type(fold) is int and 1 <= fold <= 5 else None
    current = {
        "id": symbol(job.get("id")), "model": model, "fold": fold, "phase": symbol(job.get("phase")),
        "minimum_free_mib": number(job.get("minimum_free_mib")), "attempt": number(job.get("attempt")),
    }
    if model is not None and fold is not None:
        path = root / "runs" / model / f"fold_{fold}" / "progress.json"
        current["progress"] = public_progress(read_json(path, {}))
    return current


def parallel_trial(root):
    trial = read_json(root / "parallel_trial.json", {})
    if not isinstance(trial, dict):
        return None
    status = trial.get("status")
    model, fold = symbol(trial.get("model")), trial.get("fold")
    if status not in {"starting", "running", "complete", "failed", "stopped"} or not model:
        return None
    if type(fold) is not int or not 1 <= fold <= 5:
        return None
    progress = trial.get("progress")
    candidate = trial.get("progress_path")
    if not isinstance(progress, dict) and isinstance(candidate, str):
        path = Path(candidate).resolve()
        if path.name == "progress.json" and path.is_relative_to(root.resolve()):
            relpath = path.relative_to(root.resolve())
            if "runs" not in relpath.parts:
                progress = read_json(path, {})
    metrics = trial.get("metrics")
    metrics = {key: number(metrics.get(key)) for key in TRIAL_METRICS} if isinstance(metrics, dict) else {}
    if metrics.get("minimum_free_mib") is None:
        metrics["minimum_free_mib"] = number(trial.get("minimum_free_mib"))
    return {
        "model": model, "fold": fold, "status": status, "progress": public_progress(progress),
        "metrics": metrics,
    }


def local_snapshot(root):
    state = read_json(root / "queue_state.json")
    if not isinstance(state, dict):
        return {"version": 1, "status": "uninitialized", "total": 0, "completed": 0}
    status = symbol(state.get("status"), "unknown")
    jobs = state.get("jobs")
    if isinstance(jobs, dict):
        jobs = list(jobs.values())
    plan = read_json(root.parent / "queue_plan.json", {})
    active_plan = plan.get(root.name) if isinstance(plan, dict) else None
    if isinstance(active_plan, list):
        by_id = {job["id"]: job for job in (jobs or []) if isinstance(job, dict) and "id" in job}
        jobs = [by_id.get(job["id"], job) for job in active_plan
                if not job.get("conditional") or
                read_json(root.parent / "adapters" / f"{job['model']}.json", {}).get("status") == "ready"]
    total = len(jobs) if isinstance(jobs, list) else count(state.get("total"))
    completed = (sum(job.get("status") == "complete" for job in jobs if isinstance(job, dict))
                 if isinstance(jobs, list) else min(count(state.get("completed")), total))
    if isinstance(active_plan, list) and total and completed == total:
        status = "complete"
    snapshot = {"version": 1, "status": status, "total": total, "completed": completed}
    trial = parallel_trial(root)
    if trial is not None:
        snapshot["parallel_trial"] = trial
    switch = read_json(root / "early_stop_switch.json", {})
    if isinstance(switch, dict) and switch.get("phase"):
        snapshot["early_stop_switch"] = switch["phase"]
    if isinstance(jobs, list):
        snapshot["failed"] = sum(isinstance(job, dict) and job.get("status") in {"error", "failed"} for job in jobs)
        snapshot["delegated"] = sum(isinstance(job, dict) and job.get("status") == "delegated"
                                    and job.get("owner") == "aliyun_a10" for job in jobs)
        snapshot["external_completed"] = sum(isinstance(job, dict) and job.get("status") == "complete"
                                              and job.get("phase") == "external_complete" for job in jobs)
        snapshot["low_memory_failures"] = sum(isinstance(job, dict) and job.get("status") == "failed"
                                              and job.get("reason") == "low_gpu_memory" for job in jobs)
        outstanding = Counter(job["model"] for job in jobs if isinstance(job, dict)
                              and symbol(job.get("model")) and job.get("status") not in {"complete", "delegated"})
        snapshot["remaining_by_model"] = dict(outstanding)
        if isinstance(active_plan, list):
            snapshot["waiting_for"] = [
                model for model in outstanding
                if read_json(root.parent / "adapters" / f"{model}.json", {}).get("status")
                not in {"ready", "hold_after_fold_one"}
            ]
    current = state.get("current")
    if isinstance(active_plan, list) and isinstance(current, dict) and not any(
            job["id"] == current.get("id") for job in active_plan):
        current = None
    if not isinstance(current, dict):
        acceptance = read_json(root.parent / "acceptance.json", {})
        host = acceptance.get("host", "west_e")
        if host == root.name and acceptance.get("status") == "running":
            current = acceptance.get("current")
            snapshot["status"] = "running"
        elif host == root.name and acceptance.get("status") == "waiting_for_idle_gpu":
            snapshot["status"] = "waiting"
    if not isinstance(current, dict):
        return snapshot
    current = formal_job(root, current)
    snapshot["current"] = current
    active = state.get("active_jobs")
    if isinstance(active, list):
        additional = [formal_job(root, item) for item in active if isinstance(item, dict)
                      and item.get("id") != current.get("id")
                      and item.get("status") in {"running", "training", "starting"}]
        if additional:
            snapshot["secondary"] = additional[0]
    return snapshot


def completed_results(root):
    state = read_json(root / "queue_state.json", {})
    jobs = state.get("jobs", []) if isinstance(state, dict) else []
    if isinstance(jobs, dict):
        jobs = jobs.values()
    elif not isinstance(jobs, list):
        return {}
    results = {}
    for job in jobs:
        if not isinstance(job, dict):
            continue
        identifier = symbol(job.get("id"))
        model = symbol(job.get("model"))
        fold = job.get("fold")
        if identifier is None or model is None or type(fold) is not int or not 1 <= fold <= 5:
            continue
        result = read_json(root / "runs" / model / f"fold_{fold}" / "test_results.json", {})
        if not isinstance(result, dict) or result.get("formal_result") is not True:
            continue
        if result.get("experiment_fold") != fold:
            continue
        scenarios = result.get("scenarios")
        none = scenarios.get("none") if isinstance(scenarios, dict) else None
        if not isinstance(none, dict) or none.get("complete_coverage") is not True:
            continue
        experiment = symbol(result.get("experiment"))
        if experiment is None:
            continue
        metrics = none.get("metrics")
        projected = {"complete_coverage": True}
        if isinstance(metrics, dict):
            projected["metrics"] = {
                key: metrics[key] for key in ("mIoU", "OA", "macro_F1") if number(metrics.get(key)) is not None
            }
        results[identifier] = {
            "formal_result": True, "experiment_fold": fold, "model": model, "experiment": experiment,
            "scenarios": {"none": projected},
        }
        for key in ("best_epoch", "best_val_score", "last_epoch_completed"):
            if number(result.get(key)) is not None:
                results[identifier][key] = result[key]
    return results


def peer_snapshot(args):
    try:
        result = subprocess.run(
            ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "IdentitiesOnly=yes",
             "-o", "ConnectTimeout=12", "-o", "ClearAllForwardings=yes", "-o", f"UserKnownHostsFile={args.known_hosts}",
             "-i", str(args.peer_identity), "-p", str(args.peer_port), "--", args.peer_host],
            stdin=subprocess.DEVNULL, capture_output=True, check=True, text=True, encoding="utf-8", timeout=30,
        )
        snapshot = json.loads(result.stdout)
        if not isinstance(snapshot, dict) or snapshot.get("version") != 1:
            return {"error": "状态格式不符"}
        return snapshot
    except subprocess.TimeoutExpired:
        return {"error": "状态读取超时"}
    except (OSError, UnicodeError, ValueError, subprocess.CalledProcessError):
        return {"error": "无法读取该队列"}


def progress_timestamp(progress):
    value = progress.get("updated_at_utc")
    if isinstance(value, str):
        try:
            observed = datetime.fromisoformat(value)
            if observed.tzinfo is not None:
                return observed
        except ValueError:
            pass
    return None


def assess_aliyun(row, now):
    job = row.get("current")
    progress = job.get("progress") if isinstance(job, dict) else None
    if row.get("status") in {"running", "training"} and isinstance(progress, dict):
        observed = progress_timestamp(progress)
        if observed is not None and now - observed >= A10_STALE_AFTER:
            return {**row, "status": "stalled"}
    return row


def collect(args):
    rows = [(args.label, local_snapshot(args.root))]
    if args.peer_root:
        rows.append((args.peer_label, local_snapshot(args.peer_root)))
    elif args.peer_host:
        with ThreadPoolExecutor(max_workers=1) as pool:
            rows.append((args.peer_label, pool.submit(peer_snapshot, args).result()))
    if args.aliyun_host:
        aliyun = argparse.Namespace(
            peer_host=args.aliyun_host,
            peer_port=22,
            peer_identity=args.aliyun_identity,
            known_hosts=args.aliyun_known_hosts,
        )
        rows.append(("阿里云 A10", assess_aliyun(peer_snapshot(aliyun), datetime.now(timezone.utc))))
    return rows


def remaining_training(progress):
    status = progress.get("status")
    phase = progress.get("phase")
    if status in FINISHED or phase in ("test", "test_complete"):
        return None
    epoch = number(progress.get("epoch"))
    epochs = number(progress.get("epochs"))
    if epoch is None or epochs is None or not 1 <= epoch < epochs:
        return None
    if phase in ("validation", "val"):
        fraction = 0.9
    else:
        batch = number(progress.get("batch"))
        batches = number(progress.get("total_batches"))
        fraction = min(1.0, max(0.0, batch / batches)) if batch is not None and batches and batches > 0 else 0.0
    worked = epoch - 1 + fraction
    per_epoch = number(progress.get("epoch_seconds"))
    total_elapsed = number(progress.get("elapsed_seconds_run"))
    if (per_epoch is None or per_epoch <= 0) and epoch >= 2 and worked and total_elapsed and total_elapsed >= 60:
        per_epoch = total_elapsed / worked
    if per_epoch and per_epoch >= 30:
        return max(0, epochs - worked) * per_epoch
    return None


def format_duration(seconds):
    return f"{seconds / 3600:.1f} 小时" if seconds >= 3600 else f"{max(1, math.ceil(seconds / 60))} 分钟"


def secondary_details(job, prefix):
    model = symbol(job.get("model"))
    fold = number(job.get("fold"))
    progress = job.get("progress")
    progress = progress if isinstance(progress, dict) else {}
    rows = [prefix, model, f"第 {int(fold)} 折" if fold else None]
    phase = symbol(progress.get("phase") or job.get("phase"))
    if phase in PHASE_ZH:
        rows.append(PHASE_ZH[phase])
    epoch, epochs = number(progress.get("epoch")), number(progress.get("epochs"))
    batch, batches = number(progress.get("batch")), number(progress.get("total_batches"))
    if epoch and epochs:
        rows.append(f"第 {int(epoch)}/{int(epochs)} 轮")
    if batch and batches:
        rows.append(f"第 {int(batch)}/{int(batches)} 批")
    lines = [" · ".join(item for item in rows if item)]
    best_epoch = number(progress.get("best_epoch"))
    best_score = number(progress.get("best_val_score"))
    if best_score is None:
        best_score = number(progress.get("best_val_miou"))
    if best_epoch and best_score is not None:
        lines.append(f"{prefix}最佳验证 mIoU {best_score:.2f}% · 第 {int(best_epoch)} 轮")
    observed = progress_timestamp(progress)
    if observed is not None and datetime.now(timezone.utc) - observed >= A10_STALE_AFTER and job.get("status") not in FINISHED:
        lines.append(f"{prefix}进度停滞 · 最后更新 {observed.astimezone(BEIJING):%m-%d %H:%M:%S}")
    return lines


def trial_details(trial):
    status = symbol(trial.get("status"), "unknown")
    if status not in FINISHED:
        return secondary_details(trial, "并行测速")
    suffix = "已完成" if status == "complete" else STATUS_ZH.get(status, status)
    lines = [f"并行测速 · {symbol(trial.get('model'), '试跑')}"
             f" · 第 {count(trial.get('fold'))} 折 · {suffix}"]
    metrics = trial.get("metrics")
    if not isinstance(metrics, dict):
        return lines
    solo = number(metrics.get("solo_formal_batch_per_second"))
    active = number(metrics.get("overlap_formal_batch_per_second"))
    peer = number(metrics.get("overlap_companion_batch_per_second"))
    speedup = number(metrics.get("estimated_training_speedup"))
    free_mib = number(metrics.get("minimum_free_mib"))
    if solo is not None and active is not None and peer is not None:
        lines.append(f"原任务 {solo * 60:.1f} → {active * 60:.1f} 批/分 · 同跑任务 {peer * 60:.1f} 批/分")
    if speedup is not None and speedup > 0:
        lines.append(f"训练阶段合计吞吐为单跑折算的 {speedup:.2f} 倍")
    if free_mib is not None and free_mib >= 0:
        lines.append(f"双跑测速最低空闲显存 {free_mib / 1024:.2f} GiB")
    return lines


def describe(label, row, low, high, timing):
    heading = f"**{label}**"
    if row.get("error"):
        return [f"{heading} · {row['error']}"], None
    status = symbol(row.get("status"), "unknown")
    total = count(row.get("total"))
    complete = min(count(row.get("completed")), total)
    lines = [f"{heading} · {STATUS_ZH.get(status, status)} · 已完成 {complete}/{total} 项"]
    delegated = count(row.get("delegated"))
    external_completed = count(row.get("external_completed"))
    if delegated or external_completed:
        lines.append(f"交由阿里云运行 {delegated} 项待回传 · 已回传核验 {external_completed} 项")
    if status == "preparing":
        lines.append("等待环境检查和分流队列就绪")
        observed = row.get("snapshot_at_utc")
        if isinstance(observed, str):
            try:
                checked = datetime.fromisoformat(observed).astimezone(BEIJING)
                lines.append(f"状态读取于北京时间 {checked:%H:%M:%S}")
            except ValueError:
                pass
    switch = row.get("early_stop_switch")
    if switch == "active":
        lines.append("早停已生效：至少 40 轮，验证 mIoU 连续 15 轮无提升即停，最多 100 轮")
    elif switch == "waiting_for_checkpoint":
        lines.append("当前轮存档后自动切换早停")
    elif switch in {"stopping_legacy_queue", "starting_new_queue"}:
        lines.append("正在从最新完整轮次切换早停")
    elif switch == "error":
        lines.append("早停切换遇到异常，请查看运行日志")
    if row.get("failed"):
        lines.append(f"失败任务 {count(row['failed'])} 项")
    if row.get("low_memory_failures"):
        lines.append(f"因显存余量不足停止 {count(row['low_memory_failures'])} 项")
    if row.get("waiting_for"):
        lines.append("待适配或待验收 " + "、".join(row["waiting_for"]))
    job = row.get("current")
    estimate = None
    if isinstance(job, dict):
        model = symbol(job.get("model")) or symbol(job.get("id"), "当前任务")
        fold = number(job.get("fold"))
        phase = symbol(job.get("phase"), "running")
        progress = job.get("progress") if isinstance(job.get("progress"), dict) else {}
        display_phase = phase if phase == "preflight" else (symbol(progress.get("phase")) or phase)
        render_phase = PHASE_ZH.get(display_phase, STATUS_ZH.get(phase, phase))
        details = [model, f"第 {int(fold)} 折" if fold else None, render_phase]
        epoch, epochs = number(progress.get("epoch")), number(progress.get("epochs"))
        if epoch and epochs:
            details.append(f"第 {int(epoch)}/{int(epochs)} 轮")
        batch, batches = number(progress.get("batch")), number(progress.get("total_batches"))
        if batch and batches:
            details.append(f"第 {int(batch)}/{int(batches)} 批")
        prefix = "最后记录 " if status in {"stalled", "recovering", "restarting", "retrying", "stopping", "stopped"} else ""
        formal = "正式任务 1 · " if isinstance(row.get("secondary"), dict) else ""
        lines.append(prefix + formal + " · ".join(item for item in details if item))
        if label == "阿里云 A10":
            attempt = number(job.get("attempt"))
            if attempt is not None and attempt >= 1:
                lines.append(f"本折第 {int(attempt)} 次执行")
            min_free = number(job.get("minimum_free_mib"))
            if min_free is not None and min_free >= 0:
                lines.append(f"本折监测到的最小空闲显存 {min_free / 1024:.2f} GiB")
        best_epoch = number(progress.get("best_epoch"))
        best_score = number(progress.get("best_val_score"))
        if best_score is None:
            best_score = number(progress.get("best_val_miou"))
        if best_epoch is not None and best_epoch >= 1 and best_score is not None:
            lines.append(f"最佳验证 mIoU {best_score:.2f}% · 第 {int(best_epoch)} 轮")
        loss = number(progress.get("loss"))
        if loss is not None and phase != "preflight" and not prefix:
            lines.append(f"当前阶段 loss {loss:.4f}")
        phase_eta = number(progress.get("eta_seconds_phase"))
        if phase_eta is None:
            phase_eta = number(progress.get("eta_seconds"))
        if phase_eta is not None and phase_eta > 0 and not prefix:
            lines.append(f"当前阶段预计剩余 {format_duration(phase_eta)}")
        estimate = None if phase == "preflight" or prefix else remaining_training(progress)
        if estimate is not None and estimate > 0:
            lines.append(f"当前折预计剩余约 {format_duration(estimate)}，尚未计最终测试")
        observed_at = progress_timestamp(progress)
        if observed_at is not None:
            age = datetime.now(timezone.utc) - observed_at
            if prefix or age >= timedelta(hours=1):
                lines.append(f"训练进度最近更新于北京时间 {observed_at.astimezone(BEIJING):%m-%d %H:%M:%S}")
    other = row.get("secondary")
    if isinstance(other, dict):
        lines.extend(secondary_details(other, "正式任务 2"))
    trial = row.get("parallel_trial")
    if isinstance(trial, dict):
        lines.extend(trial_details(trial))
    local_pending = max(0, total - complete - delegated)
    if (label != "阿里云 A10" and local_pending
            and status in {"queued", "pending", "starting", "running", "training"}):
        remaining = row.get("remaining_by_model", {})
        if timing and remaining:
            rated = {model: n for model, n in remaining.items() if model in timing}
            unknown = sum(remaining.values()) - sum(rated.values())
            bounds = tuple(sum(n * timing[model][i] for model, n in rated.items()) for i in (0, 1))
            if rated:
                lines.append(f"本机已有测速的待跑任务参考 {bounds[0]:.0f}–{bounds[1]:.0f} 小时")
            if unknown:
                lines.append(f"另有 {unknown} 项尚无单折耗时实测")
            return lines, bounds if rated else None
        queued = max(0, local_pending - int(estimate is not None))
        base = (estimate or 0) / 3600
        bounds = base + queued * low, base + queued * high
        lines.append(f"本机剩余队列参考 {bounds[0]:.0f}–{bounds[1]:.0f} 小时")
        return lines, bounds
    return lines, None


def message(rows, args):
    now = datetime.now(BEIJING)
    finished = bool(rows) and all(row.get("status") in FINISHED for _, row in rows)
    all_completed = finished and all(count(row.get("total")) == count(row.get("completed")) for _, row in rows)
    suffix = "全部完成" if all_completed else "队列结束" if finished else "训练进度"
    title = f"OATF-Net V2 · {suffix} · {now:%m-%d %H:%M}"
    blocks, bounds = [], []
    timing = read_json(args.timing_file, {}) if args.timing_file else {}
    for label, row in rows:
        lines, estimate = describe(label, row, args.min_hours_per_fold, args.max_hours_per_fold, timing)
        blocks.append("  \n".join(lines))
        if estimate:
            bounds.append(estimate)
    if bounds:
        low, high = max(pair[0] for pair in bounds), max(pair[1] for pair in bounds)
        qualifier = "已有测速的待跑任务" if timing else "并行队列"
        blocks.append(f"{qualifier}按每折最多 100 轮估算 {low / 24:.1f}–{high / 24:.1f} 天，实际耗时取决于早停轮次。")
    blocks.append(f"北京时间 {now:%Y-%m-%d %H:%M:%S}")
    return title, "\n\n".join(blocks), finished


def send(key_file, title, body):
    try:
        key = key_file.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError):
        return {"accepted": False, "result": "credential_unreadable"}
    if not re.fullmatch(r"SCT[A-Za-z0-9_-]{8,256}", key):
        return {"accepted": False, "result": "credential_invalid"}
    payload = parse.urlencode({"title": title, "desp": body}).encode("utf-8")
    endpoint = request.Request(f"https://sctapi.ftqq.com/{key}.send", data=payload, method="POST")
    try:
        with request.urlopen(endpoint, timeout=20) as response:
            raw = response.read(65537)
        if len(raw) > 65536:
            return {"accepted": False, "result": "invalid_response"}
        decoded = json.loads(raw)
        if not isinstance(decoded, dict) or type(decoded.get("code")) is not int:
            return {"accepted": False, "result": "invalid_response"}
        nested = decoded.get("data")
        accepted = decoded["code"] == 0 and (not isinstance(nested, dict) or nested.get("error") in (None, "", "SUCCESS"))
        return {"accepted": accepted, "provider_code": decoded["code"]}
    except error.HTTPError as exc:
        return {"accepted": False, "result": "http_error", "http_status": exc.code}
    except (OSError, ValueError):
        return {"accepted": False, "result": "connection_or_response_error"}


def run(args):
    import fcntl

    directory = args.state_dir or args.root / "monitor"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    state_file = directory / "state.json"
    stopped = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stopped.set())
    with (directory / "monitor.lock").open("a", encoding="ascii") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("monitor_already_running", flush=True)
            return 2
        state = read_json(state_file, {})
        if not isinstance(state, dict):
            state = {}
        state.update(pid=os.getpid(), interval_seconds=INTERVAL, active=True,
                     reporter_hosts=3 if args.aliyun_host else 2, reporter_revision="queue_dispatch_v4")
        try:
            while not stopped.is_set():
                now = time.time()
                due = number(state.get("next_due_at")) or now
                state["heartbeat_at_utc"] = datetime.now(timezone.utc).isoformat()
                if now < due:
                    write_json(state_file, state)
                    if args.once:
                        print("already_attempted_this_interval", flush=True)
                        return 0
                    stopped.wait(min(30, due - now))
                    continue
                rows = collect(args)
                title, body, terminal = message(rows, args)
                state["last_snapshot_hosts"] = {
                    label: "unreachable" if row.get("error") else row.get("status", "unknown")
                    for label, row in rows
                }
                # Reserve the interval before delivery so a crash cannot double-send it.
                state.update(last_attempt_at_utc=datetime.now(timezone.utc).isoformat(), next_due_at=now + INTERVAL)
                write_json(state_file, state)
                result = send(args.sendkey_file, title, body)
                state["last_delivery"] = result
                state["queue_terminal"] = terminal
                write_json(state_file, state)
                print(json.dumps(result, ensure_ascii=False), flush=True)
                if args.once or (terminal and result["accepted"]):
                    return 0 if result["accepted"] else 1
        finally:
            state["active"] = False
            state["heartbeat_at_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(state_file, state)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--snapshot", action="store_true")
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--once", action="store_true")
    modes.add_argument("--loop", action="store_true")
    parser.add_argument("--label", default="服务器 A")
    parser.add_argument("--peer-label", default="服务器 B")
    parser.add_argument("--peer-root", type=Path, help="Read a second queue mirror on shared storage")
    parser.add_argument("--peer-host")
    parser.add_argument("--peer-port", type=int, default=22)
    parser.add_argument("--peer-identity", type=Path)
    parser.add_argument("--known-hosts", type=Path)
    parser.add_argument("--aliyun-host")
    parser.add_argument("--aliyun-identity", type=Path)
    parser.add_argument("--aliyun-known-hosts", type=Path)
    parser.add_argument("--prepare-if-missing", action="store_true")
    parser.add_argument("--include-completed-results", action="store_true")
    parser.add_argument("--sendkey-file", type=Path)
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("--timing-file", type=Path)
    parser.add_argument("--min-hours-per-fold", type=float, default=22)
    parser.add_argument("--max-hours-per-fold", type=float, default=36)
    args = parser.parse_args()
    if args.peer_root and args.peer_host:
        parser.error("Choose a single peer source")
    if args.peer_host and (not args.peer_identity or not args.known_hosts or not 1 <= args.peer_port <= 65535):
        parser.error("--peer-host requires --peer-identity, --known-hosts and a valid port")
    if not math.isfinite(args.min_hours_per_fold) or not math.isfinite(args.max_hours_per_fold) or not 0 < args.min_hours_per_fold <= args.max_hours_per_fold:
        parser.error("invalid hours per fold range")
    if args.aliyun_host and (not args.aliyun_identity or not args.aliyun_known_hosts):
        parser.error("--aliyun-host requires --aliyun-identity and --aliyun-known-hosts")
    if args.snapshot:
        snapshot = local_snapshot(args.root)
        if args.prepare_if_missing and snapshot["status"] == "uninitialized":
            snapshot.update(status="preparing", snapshot_at_utc=datetime.now(timezone.utc).isoformat())
        if args.include_completed_results:
            snapshot["completed_results"] = completed_results(args.root)
        print(json.dumps(snapshot, ensure_ascii=False))
        return 0
    if args.dry_run:
        title, body, _ = message(collect(args), args)
        print(f"{title}\n\n{body}")
        return 0
    if not args.sendkey_file:
        parser.error("--sendkey-file is required for delivery")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
