from pathlib import Path

task = Path(__file__).resolve().parent
source = task.parent / "oatf_v2_tile_batch_20261130" / "monitor_earlystop.py"
text = source.read_text(encoding="utf-8")

def replace(old, new):
    global text
    if text.count(old) != 1:
        raise ValueError(f"Unexpected source layout at {old!r}")
    text = text.replace(old, new, 1)

replace("Report progress for the two V2 PASTIS-R queues via ServerChan Turbo.",
        "Report progress for the V2 PASTIS-R queues via ServerChan Turbo.")
replace('    "waiting": "等待",', '''    "preparing": "准备中", "retrying": "等待重试", "attention": "有任务需要检查", "waiting": "等待",''')
replace('    "initializing": "初始化", "setup": "准备", "complete": "完成",',
        '    "initializing": "初始化", "setup": "准备", "complete": "完成", "failed_attempt": "等待重试",')
replace('''        outstanding = Counter(job["model"] for job in jobs if isinstance(job, dict)
                              and symbol(job.get("model")) and job.get("status") != "complete")
        snapshot["remaining_by_model"] = dict(outstanding)
        snapshot["waiting_for"] = [model for model in outstanding
                                   if read_json(root.parent / "adapters" / f"{model}.json", {}).get("status")
                                   not in {"ready", "hold_after_fold_one"}]''',
        '''        snapshot["delegated"] = sum(isinstance(job, dict) and job.get("status") == "delegated"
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
            ]''')
replace('    current = {"id": symbol(current.get("id")), "model": model, "fold": fold, "phase": symbol(current.get("phase"))}',
        '''    current = {
        "id": symbol(current.get("id")), "model": model, "fold": fold, "phase": symbol(current.get("phase")),
        "minimum_free_mib": number(current.get("minimum_free_mib")), "attempt": number(current.get("attempt")),
    }''')
replace('def peer_snapshot(args):',
        '''def completed_results(root):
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


def peer_snapshot(args):''')
replace('            rows.append((args.peer_label, pool.submit(peer_snapshot, args).result()))\n    return rows',
        '''            rows.append((args.peer_label, pool.submit(peer_snapshot, args).result()))
    if args.aliyun_host:
        aliyun = argparse.Namespace(
            peer_host=args.aliyun_host,
            peer_port=22,
            peer_identity=args.aliyun_identity,
            known_hosts=args.aliyun_known_hosts,
        )
        rows.append(("阿里云 A10", peer_snapshot(aliyun)))
    return rows''')
replace('    switch = row.get("early_stop_switch")',
        '''    delegated = count(row.get("delegated"))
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
    switch = row.get("early_stop_switch")''')
replace('    if row.get("waiting_for"):', '''    if row.get("low_memory_failures"):
        lines.append(f"因显存余量不足停止 {count(row['low_memory_failures'])} 项")
    if row.get("waiting_for"):''')
replace('        best_epoch = number(progress.get("best_epoch"))',
        '''        if label == "阿里云 A10":
            attempt = number(job.get("attempt"))
            if attempt is not None and attempt >= 1:
                lines.append(f"本折第 {int(attempt)} 次执行")
            min_free = number(job.get("minimum_free_mib"))
            if min_free is not None and min_free >= 0:
                lines.append(f"本折监测到的最小空闲显存 {min_free / 1024:.2f} GiB")
        best_epoch = number(progress.get("best_epoch"))''')
replace('    if total > complete and status in {"queued", "pending", "starting", "running", "training"}:',
        '''    local_pending = max(0, total - complete - delegated)
    if (label != "阿里云 A10" and local_pending
            and status in {"queued", "pending", "starting", "running", "training"}):''')
replace('        queued = total - complete - int(estimate is not None)',
        '        queued = max(0, local_pending - int(estimate is not None))')
replace('        state.update(pid=os.getpid(), interval_seconds=INTERVAL, active=True)',
        '''        state.update(pid=os.getpid(), interval_seconds=INTERVAL, active=True,
                     reporter_hosts=3 if args.aliyun_host else 2, reporter_revision="queue_dispatch_v2")''')
replace('                title, body, terminal = message(collect(args), args)',
        '''                rows = collect(args)
                title, body, terminal = message(rows, args)
                state["last_snapshot_hosts"] = {
                    label: "unreachable" if row.get("error") else row.get("status", "unknown")
                    for label, row in rows
                }''')
replace('    parser.add_argument("--sendkey-file", type=Path)',
        '''    parser.add_argument("--aliyun-host")
    parser.add_argument("--aliyun-identity", type=Path)
    parser.add_argument("--aliyun-known-hosts", type=Path)
    parser.add_argument("--prepare-if-missing", action="store_true")
    parser.add_argument("--include-completed-results", action="store_true")
    parser.add_argument("--sendkey-file", type=Path)''')
replace('    if args.snapshot:\n        print(json.dumps(local_snapshot(args.root), ensure_ascii=False))',
        '''    if args.aliyun_host and (not args.aliyun_identity or not args.aliyun_known_hosts):
        parser.error("--aliyun-host requires --aliyun-identity and --aliyun-known-hosts")
    if args.snapshot:
        snapshot = local_snapshot(args.root)
        if args.prepare_if_missing and snapshot["status"] == "uninitialized":
            snapshot.update(status="preparing", snapshot_at_utc=datetime.now(timezone.utc).isoformat())
        if args.include_completed_results:
            snapshot["completed_results"] = completed_results(args.root)
        print(json.dumps(snapshot, ensure_ascii=False))''')

path = task / "monitor_earlystop_a10.py"
compile(text, str(path), "exec")
path.write_text(text, encoding="utf-8", newline="\n")
