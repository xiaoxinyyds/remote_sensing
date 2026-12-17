"""Read-only ETA from committed training and validation epochs."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_bytes())


def runs(root):
    methods = ("v21", "utae_segmask", "maestro", "rsff", "anysat")
    for dataset, models, unit, indices in (
        ("pastis", ("rsff", "anysat"), "fold", range(1, 6)),
        ("ghana", methods, "seed", [1]),
        ("sickle", methods, "seed", range(5)),
    ):
        for model in models:
            for i in indices:
                path = root / dataset / model / f"{unit}_{i}"
                if path.is_dir():
                    yield path


def estimate(path):
    pastis = path.parent.parent.name == "pastis"
    cfg = read(path / ("run_config.json" if pastis else "config.json"))
    if cfg["smoke_run" if pastis else "smoke"] or (path / "smoke.json").exists():
        return None
    training = cfg["config"]["training"] if pastis else cfg
    policy = training.get("early_stopping") if pastis else training
    limit = training["epochs"]
    data = read(path / "history.json")
    rows = data if pastis else data["history"]
    times = []
    best, winner = -math.inf, 0
    for row in rows:
        if row["epoch"] != len(times) + 1 or row.get("smoke_run") or row.get("smoke"):
            break
        if pastis:
            phases = [row["train"], *row["validation"].values()]
            if len(phases) < 2 or any(
                p["partial_dataset"] or p["interrupted"] or not p["batch_count"]
                or p["batch_count"] != p["total_batches"] for p in phases
            ):
                break
            seconds, score = row["elapsed_seconds"], row["validation_score"]
        else:
            if row["updates"] <= 0 or row["validation"]["samples"] != cfg["protocol"]["counts"]["val"]:
                break
            seconds, score = row["seconds"], row["score"]
        if not (seconds > 0 and math.isfinite(seconds) and math.isfinite(score)):
            break
        times.append(seconds)
        if score > best + (policy.get("min_delta", 0) if policy else 0):
            best, winner = score, row["epoch"]
    done = len(times)
    if done == 0:
        raise ValueError("尚无完整轮次")
    if done > limit:
        raise ValueError("轮次超出配置上限")
    earliest = min(limit, max(policy["min_epochs"], winner + policy["patience"])) if policy else limit
    duration = median(times)
    lower = max(0, earliest - done)
    upper = limit - done if lower else 0
    status = "已到停止条件" if not lower else "估计中"
    if len(rows) > done:
        status += "，忽略不完整记录及后续轮次"
    if done == 1:
        status += "，只有一轮"
    return done, limit, duration / 60, lower * duration / 3600, upper * duration / 3600, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="Root containing pastis, ghana or sickle")
    root = parser.parse_args().runs
    if not root.is_dir():
        parser.error("找不到运行目录")
    count, low, high = 0, 0.0, 0.0
    print("实验目录 | 已完成/上限 | 中位分钟/轮 | 剩余小时（最早停止至跑满上限） | 状态")
    for path in runs(root):
        label = path.relative_to(root).as_posix()
        try:
            result = estimate(path)
        except FileNotFoundError:
            print(f"{label} | 尚无完整轮次或缺少配置")
            continue
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            print(f"{label} | 无法估计（{exc}）")
            continue
        if result is None:
            continue
        done, cap, minutes, a, b, status = result
        print(f"{label} | {done}/{cap} | {minutes:.2f} | {a:.2f}–{b:.2f} | {status}")
        low, high, count = low + a, high + b, count + 1
    if count:
        print(f"有完整记录的 {count} 次训练合计剩余约 {low:.2f}–{high:.2f} 单卡串行小时。")
        print("下限假设验证分数不再提升。按完整轮次计时，未扣除当前轮已用时间。")
        print("不含未开始或缺少完整轮次的任务、短测、最终测试和部署时间。并行任务可能重叠。")
    else:
        print("未找到有效的正式训练轮次，请等至少一轮训练和验证完成后重试。")


if __name__ == "__main__":
    main()
