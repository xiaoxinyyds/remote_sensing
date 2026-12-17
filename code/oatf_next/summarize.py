"""汇总正式对比实验，保留未完成的空格，隔离验证集与测试集。仅依赖 Python 标准库。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics


ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / "protocol" / "frozen"
# SHA-256 of the canonical train/val/test ID arrays, in official CSV order.
GHANA_IDS = "5622b04e7cf5f749ce35941c79d8247ef36ff2ebdc90021dc65cd1cebeeacc3a"
GHANA_STATS = "3956e0f68f00cfb87ffae3af7e5216aab19b79f408a5f3882c78e88208229f9b"
METHODS = {"maestro": "MAESTRO", "utae_segmask": "UTAE-SegMask", "rsff": "RSFF",
           "anysat": "AnySat Base", "v21": "OATF-Net V2.1"}
# Canonical JSON digests keep the frozen scores portable across LF/CRLF.
FROZEN_DIGESTS = {
    "v21": "90c1bebe771df27f123e83156982e16ca6cdbc26d408038a7a1a8a167b7a36d9",
    "maestro": "0330723d5f62ca169c9b12a71f5524432831b8b0a1e909a33d31c252b5d25bd6",
    "utae_segmask": "0786708eb7815ed471ee4e1a356abd704190177eb3f474ebece86368c0cc28a2",
    "late_fusion": "18342496679fc65f86bb9ec687dfddc83cbe5f708993ea7da7d94c450c0809f5",
}
INVALID = (ValueError, KeyError, TypeError, OSError, IndexError, OverflowError, AttributeError)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def digest(obj):
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def check_best(path, expected):
    require(valid_sha(expected), "最佳权重摘要无效")
    if not path.exists():
        return "仅核对报告"
    require(sha(path) == expected, "best.pt 与报告摘要不符")
    return "已核对 best.pt"


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def same_score(value, computed):
    require(finite(value) and abs(value - computed) < 1e-8, "报告分数与混淆矩阵不符")


def score(matrix, n, positive=False):
    """Return a fraction. Rows are GT. Exclude classes with an empty union."""
    require(len(matrix) == n and all(len(row) == n for row in matrix)
            and all(type(v) is int and v >= 0 for row in matrix for v in row), "混淆矩阵格式错误")
    parts = []
    for i in ([1] if positive else range(n)):
        union = sum(matrix[i]) + sum(r[i] for r in matrix) - matrix[i][i]
        if union:
            parts.append(matrix[i][i] / union)
    require(parts, "所需类别的并集为空")
    return statistics.mean(parts)


def frozen(method):
    ghana = method == "late_fusion"
    obj = load(FROZEN / (("ghana_" if ghana else "pastis_") + method + ".json"))
    require(digest(obj) == FROZEN_DIGESTS[method], "冻结结果内容变动")
    if ghana:
        metric = obj["test_metrics"]
        same_score(metric["miou"], score(metric["confusion_matrix"], 4))
    else:
        require(obj["scenario"] == "none" and obj["patches"] == 2433 and len(obj["folds"]) == 5,
                "历史报告并非完整五折")
        same_score(obj["metrics"]["mIoU"], score(obj["confusion_matrix"], 19) * 100)
    return obj


def pastis_fold(directory, method, fold):
    report = load(directory / "test_results.json")
    base = ROOT / "pastis"
    cfg = load(base / "configs" / f"{method}.json")
    identity = report["trained_run_identity"]
    require(report["formal_result"] is True and report["smoke_run"] is False
            and report["training_completion_verified"] is True
            and report["phase"] == "test" and report["status"] == "complete"
            and report["evaluation_device"] == "cuda" and report["effective_amp"] is True
            and report["selection_scenarios"] == ["none"] and set(report["scenarios"]) == {"none"},
            "未通过正式训练及完整测试检查")
    require(identity["smoke_run"] is False and identity["config_sha256"] == digest(cfg)
            and report["experiment"] == identity["experiment"] == cfg["experiment"]
            and report["experiment_fold"] == identity["experiment_fold"] == fold
            and identity["model"] == cfg["model"] and valid_sha(identity["implementation_fingerprint"]),
            "模型、折号或配置不符")
    end, best = report["last_epoch_completed"], report["best_epoch"]
    policy = cfg["training"]["early_stopping"]
    budget = cfg["training"]["epochs"]
    proof = report["early_stopping"]
    require(type(end) is int and type(best) is int and 1 <= best <= end <= budget
            and identity["effective_epochs"] == budget and report["checkpoint_epoch"] == best
            and proof["policy"] == policy and end >= policy["min_epochs"], "预算或最佳轮次不符")
    if end == budget:
        require(report["completion_reason"] == "max_epochs", "终止原因不符")
    else:
        trigger = proof["trigger"]
        require(report["completion_reason"] == "early_stopping" and trigger["epoch"] == end
                and trigger["reference_epoch"] == best
                and end == max(policy["min_epochs"], best + policy["patience"]), "早停证明不符")
    scenario = report["scenarios"]["none"]
    manifest = load(base / "assets" / "missing_v1" / "manifests" /
                    f"fold_{fold}" / "test" / "none_seed_1.json")
    val_manifest = load(base / "assets" / "missing_v1" / "manifests" /
                        f"fold_{fold}" / "val" / "none_seed_1.json")
    norm = base / "assets" / "normalization" / f"fold_{fold}.json"
    require(identity["split_ids_sha256"]["train"] == digest(load(norm)["training_patch_ids"])
            and identity["split_ids_sha256"]["val"] == digest(val_manifest["patch_ids"]),
            "训练或验证集图块与冻结协议不符")
    expected = manifest["patch_ids"]
    require(scenario["complete_coverage"] is True and scenario["partial_dataset"] is False
            and scenario["interrupted"] is False and scenario["scenario"] == "none"
            and scenario["sample_count"] == scenario["expected_sample_count"] == len(expected)
            and scenario["expected_test_ids"] == expected and sorted(scenario["patch_ids"]) == sorted(expected)
            and scenario["manifest_fingerprint"] == manifest["manifest_fingerprint"]
            and identity["metadata_sha256"] == manifest["metadata_sha256"]
            and identity["base_protocol_fingerprint"] == manifest["protocol_fingerprint"]
            and identity["split_ids_sha256"]["test"] == digest(expected), "测试图块覆盖或清单不符")
    cm = scenario["confusion_matrix"]
    metrics = scenario["metrics"]
    same_score(metrics["mIoU"], 100 * score(cm, 19))
    fold_ref = frozen("v21")["folds"][fold - 1]
    require(metrics["units"] == "percent_0_to_100" and fold_ref["fold"] == fold
            and fold_ref["valid_pixels"] == metrics["valid_pixels"] == scenario["valid_pixels"] == sum(map(sum, cm)),
            "PASTIS-R 单位或有效像素不符")
    require(scenario["checkpoint_sha256"] == report["checkpoint_sha256"]
            and scenario["checkpoint_epoch"] == best, "测试权重不符")
    checked = check_best(directory / "best.pt", report["checkpoint_sha256"])
    return dict(matrix=cm, ids=expected, protocol=identity["implementation_fingerprint"],
                split="test", checked=checked, percent=metrics["mIoU"])


def pooled(folds):
    ids = [pid for item in folds for pid in item["ids"]]
    require(len(folds) == 5 and len(ids) == len(set(ids)) == 2433, "五折测试图块缺失或重复")
    cm = [[sum(item["matrix"][i][j] for item in folds) for j in range(19)] for i in range(19)]
    require(list(map(sum, cm)) == list(map(sum, frozen("v21")["confusion_matrix"])),
            "五折真值类别总数与冻结协议不符")
    return 100 * score(cm, 19), cm


def single_run(directory, task, method, seed, split):
    report = load(directory / ("test_results.json" if split == "test" else "validation_results.json"))
    cfg = report["config"]
    require(report["complete"] is True and report["formal"] is True and cfg["smoke"] is False
            and report["evaluation_split"] == split and cfg["dataset"] == task
            and cfg["method"] == method and cfg["seed"] == seed and valid_sha(cfg["code_sha256"])
            and load(directory / "config.json") == cfg, "未完成、短测、配置或数据划分不符")
    spec = cfg["protocol"]
    require((cfg["epochs"], cfg["min_epochs"], cfg["patience"]) == (60, 25, 12),
            "论文汇总要求 60 轮上限、至少 25 轮和 12 轮耐心值")
    ids = load(directory / "split_ids.json")
    stats = load(directory / "train_stats.json")
    flat = [uid for part in ids.values() for uid in part]
    expected_parts = {"train", "val", "test"} if split == "test" else {"train", "val"}
    require(set(ids) == expected_parts and all(ids.values()) and len(flat) == len(set(flat))
            and spec["counts"] == {k: len(v) for k,v in ids.items()} and spec["source_kind"] == "official"
            and valid_sha(spec["split_sha256"]) and valid_sha(spec["stats_sha256"]), "划分、重复样本或数据来源异常")
    ghana = task == "ghana"
    n, target = (4, "miou") if ghana else (2, "paddy_iou")
    require(spec["classes"] == n and spec["target"] == target, "评价协议不符")
    require(spec["channels"] == {"s1": 3 if ghana else 2, "s2": 10}
            and spec["side"] == (64 if ghana else 32)
            and spec["window"] == ([0, 365] if ghana else [1, 183]), "模态、尺度或日期范围不符")
    if ghana:
        frozen_stats = ROOT / "protocol" / "ghana"
        meta = load(frozen_stats / "data_check.json")
        raw = (frozen_stats / "train_stats.json").read_bytes().replace(b"\r\n", b"\n")
        hashes = {hashlib.sha256(x).hexdigest() for x in (raw, raw.replace(b"\n", b"\r\n"))}
        require(split == "test" and spec["split_sha256"] == meta["split_sha256"]
                and digest(ids) == GHANA_IDS and digest(stats) == GHANA_STATS
                and spec["stats_sha256"] in hashes and spec["class_counts"] == [76787,254040,74721,53804]
                and load(frozen_stats / "train_stats.json") == stats
                and [len(ids[k]) for k in ("train","val","test")] == meta["grids"], "Ghana 官方划分不符")
    else:
        require(stats["source_kind"] == "official" and stats["synthetic"] is False
                and stats["time_window"] == spec["window"] and stats["format"] == "sickle-paddy-s1s2-v1"
                and stats["pixel_counts"]["train"] == spec["class_counts"]
                and stats["split_sha256"] == spec["split_sha256"] and stats["split_counts"] == spec["counts"]
                and stats["class_counts"] == spec["class_counts"] and stats["classes"] == ["non_paddy","paddy"],
                "SICKLE 必须使用已核对的正式标签与划分")

    def verify(metrics, part):
        cm = metrics["confusion_matrix"]
        same_score(metrics[target], score(cm, n, positive=not ghana))
        require(metrics["samples"] == len(ids[part]) and metrics["valid_pixels"] == sum(map(sum, cm)),
                "评估样本或像素覆盖不符")
        if ghana:
            require(metrics["valid_pixels"] == (59256 if part == "test" else 56671), "Ghana 像素数不符")
            if part == "test":
                reference = frozen("late_fusion")["test_metrics"]["confusion_matrix"]
                require(list(map(sum, cm)) == list(map(sum, reference)), "Ghana 测试真值类别总数不符")
        else:
            require(list(map(sum, cm)) == stats["pixel_counts"][part], "SICKLE 有效像素类别总数不符")
        return metrics[target]

    log = load(directory / "history.json")
    history = log["history"]
    end = len(history)
    require(0 < end == report["epochs"] <= cfg["epochs"] and log["monitor"] == target
            and log["stop"] == report["stop"] and 0 < cfg["min_epochs"] <= end
            and cfg["patience"] > 0, "轮数、监测指标或停止原因异常")
    champion, reason = {"score": -1, "epoch": 0}, None
    for epoch, row in enumerate(history, 1):
        require(reason is None and row["epoch"] == epoch and row["updates"] > 0
                and finite(row["train_loss"]), "训练记录无效或超过早停边界")
        value = verify(row["validation"], "val")
        same_score(row["score"], value)
        if value > champion["score"]:
            champion = dict(score=value, epoch=epoch)
        if epoch >= cfg["min_epochs"] and epoch - champion["epoch"] >= cfg["patience"]:
            reason = "early_stopping"
        elif epoch == cfg["epochs"]:
            reason = "max_epochs"
    require(reason and reason == report["stop"] and log["best"] == report["best"] == champion,
            "最佳验证轮次或早停记录不符")
    if split == "val":
        require(report["metrics"] == history[champion["epoch"] - 1]["validation"], "验证结果未取最佳轮次")
    checked = check_best(directory / "best.pt", report["best_sha256"])
    return dict(percent=100 * verify(report["metrics"], split), split=split, checked=checked,
                protocol=digest([ids, stats, {k:v for k,v in cfg.items() if k != "seed"}]),
                data=digest([ids, stats, spec]))


def collect(runs, seeds):
    require(tuple(sorted(seeds)) in ((1,), (0,1,2,3,4)), "请选择种子 1 或完整的 0 1 2 3 4")
    audit = {"sickle_seeds": sorted(seeds), "groups": {}, "errors": [], "frozen": FROZEN_DIGESTS}
    rows = {key: {} for key in METHODS}
    grouped = {}
    for task in ("pastis", "ghana", "sickle"):
        for method in METHODS:
            key = f"{task}/{method}"
            if task == "pastis" and method in FROZEN_DIGESTS:
                rows[method]["pastis"] = frozen(method)["metrics"]["mIoU"]
                continue
            wanted = list(range(1, 6)) if task == "pastis" else sorted(seeds) if task == "sickle" else [1]
            record = audit["groups"][key] = dict(required=wanted, verified=[], missing=[], detail={})
            results = []
            for number in wanted:
                part = ("fold_" if task == "pastis" else "seed_") + str(number)
                directory = runs / task / method / part
                try:
                    outputs = [s for s in ("test", "validation") if (directory / (s+"_results.json")).is_file()]
                    require(not (directory / "smoke.json").exists(), "正式目录包含短测结果")
                    if not outputs:
                        record["missing"].append(number)
                        continue
                    require(len(outputs) == 1 and (task == "sickle" or outputs == ["test"]), "混入验证和测试结果")
                    if task == "pastis":
                        item = pastis_fold(directory, method, number)
                    else:
                        split = "val" if outputs == ["validation"] else "test"
                        item = single_run(directory, task, method, number, split)
                    record["verified"].append(number)
                    record["detail"][part] = {k:item[k] for k in ("split", "checked", "percent")}
                    results.append(item)
                except INVALID as err:
                    audit["errors"].append(f"{key}/{part}  {err}")
            if len(results) == len(wanted):
                if len({r["split"] for r in results}) != 1:
                    audit["errors"].append(f"{key}  不同种子不可混用验证集和测试集")
                elif len({r["protocol"] for r in results}) != 1:
                    audit["errors"].append(f"{key}  不同折或种子混用代码版本、配置或数据")
                else:
                    grouped[task,method] = results

    # A dataset column must use the same split and truth across methods.
    sources = {}
    for (task, method), results in grouped.items():
        if task != "pastis":
            for item in results:
                sources.setdefault((task, item["split"]), set()).add(item["data"])
    for (task, method), results in grouped.items():
        try:
            split = results[0]["split"]
            if task == "pastis":
                value, cm = pooled(results)
                rows[method]["pastis"] = value
                audit["groups"][f"{task}/{method}"]["pooled_confusion"] = cm
            else:
                require(len(sources[task, split]) == 1, "同一结果列包含不同数据或划分，已隔离")
                column = "ghana" if task == "ghana" else "sickle_" + split
                values = [r["percent"] for r in results]
                rows[method][column] = statistics.mean(values)
                if len(values) > 1:
                    rows[method][column + "_sd"] = statistics.stdev(values)
        except INVALID as err:
            audit["errors"].append(f"{task}/{method}  {err}")
    audit["ghana_late_fusion_percent"] = 100 * frozen("late_fusion")["test_metrics"]["miou"]
    audit["scores_percent"] = rows
    return audit


def render(audit, out):
    out.mkdir(exist_ok=True, parents=True)
    rows = audit["scores_percent"]
    keys = ("pastis", "ghana", "sickle_test", "sickle_test_sd", "sickle_val", "sickle_val_sd")
    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        csv_out = csv.writer(f)
        csv_out.writerow(["方法", "PASTIS-R 测试 mIoU (%)", "Ghana 测试 mIoU (%)",
                          "SICKLE 测试水稻 IoU (%)", "测试样本标准差 (百分点)",
                          "SICKLE 验证水稻 IoU (%)", "验证样本标准差 (百分点)"])
        for method, name in METHODS.items():
            csv_out.writerow([name] + [rows[method].get(k) for k in keys])
    def fmt(row, key):
        if key not in row:
            return "—"
        suffix = f" ± {row[key + '_sd']:.2f}" if key + "_sd" in row else ""
        return f"{row[key]:.2f}" + suffix

    lines = ["# 项目适配版结果汇总", "", "单位为百分数。横线表示缺少完整、可核对的结果。", "",
             "| 方法 | PASTIS-R 测试 mIoU | Ghana 测试 mIoU | SICKLE 测试水稻 IoU | SICKLE 验证水稻 IoU（仅供参考） |",
             "|---|---:|---:|---:|---:|"]
    for method, name in METHODS.items():
        values = [fmt(rows[method], k) for k in ("pastis", "ghana", "sickle_test", "sickle_val")]
        lines.append("| " + " | ".join([name, *values]) + " |")
    lines.extend(["", "PASTIS-R 合并五折互斥测试集的混淆矩阵后计算 mIoU。MAESTRO、UTAE-SegMask 和 OATF-Net V2.1 沿用冻结结果。",
                  f"Ghana 按官方单次划分统计。历史 Late Fusion 测试 mIoU 为 {audit['ghana_late_fusion_percent']:.2f}%，仅作背景参考。",
                  "SICKLE 验证集不能充当测试集。" + ("单次报告使用种子 1。" if len(audit["sickle_seeds"]) == 1 else
                  "固定划分下种子 0 至 4 全部齐备才报告均值 ± 样本标准差，标准差单位为百分点。"),
                  "", "## 新实验核对进度", "", "| 方法 | PASTIS-R | Ghana | SICKLE |", "|---|---:|---:|---:|"])
    for method, name in METHODS.items():
        counts = []
        for task in ("pastis","ghana","sickle"):
            group = audit["groups"].get(f"{task}/{method}")
            counts.append(f"{len(group['verified'])}/{len(group['required'])}" if group else "已冻结")
        lines.append("| " + " | ".join([name, *counts]) + " |")
    lines.extend(["", "进度按单次报告计数。跨折、跨种子或跨方法核对失败时，结果表保留空格。详见 audit.json。"])
    if audit["errors"]:
        lines.extend(["", "## 已排除的异常结果", ""] + ["- " + e for e in audit["errors"]])
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                    encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sickle-seeds", nargs="+", type=int, default=[1])
    args = parser.parse_args(argv)
    if sorted(args.sickle_seeds) not in ([1], [0,1,2,3,4]):
        parser.error("--sickle-seeds accepts 1 or 0 1 2 3 4")
    audit = collect(args.runs, args.sickle_seeds)
    render(audit, args.out)
    print(args.out / "summary.md", f"excluded={len(audit['errors'])}")
    return 2 if audit["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
