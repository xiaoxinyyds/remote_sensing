"""Check the optical PASTIS data on CPU before the Fold 3 experiment.

This checks every required filename and selected array contents. It does not
replace a full archive CRC check, and it never imports torch or changes data.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_SEARCH_ROOT = Path("/home/featurize/data")
EXPECTED_FOLDS = {1: 487, 2: 494, 3: 474, 4: 482, 5: 496}
ESSENTIAL = ("metadata.geojson", "NORM_S2_patch.json", "DATA_S2", "ANNOTATIONS")


class DatasetCheckError(RuntimeError):
    """A readable validation failure; no data have been modified."""


def _is_dataset_root(path):
    return ((path / ESSENTIAL[0]).is_file()
            and (path / ESSENTIAL[1]).is_file()
            and (path / ESSENTIAL[2]).is_dir()
            and (path / ESSENTIAL[3]).is_dir())


def discover_dataset(dataset_folder=None, search_root=DEFAULT_SEARCH_ROOT):
    """Return one data root, or fail rather than choose an ambiguous dataset."""
    if dataset_folder is not None:
        chosen = Path(dataset_folder).expanduser().resolve()
        if not _is_dataset_root(chosen):
            raise DatasetCheckError(
                f"指定目录不是完整的数据根目录：{chosen}\n"
                "metadata.geojson、NORM_S2_patch.json、DATA_S2/、ANNOTATIONS/"
                "必须在同一层；请用 --dataset_folder 指定该层。"
            )
        return chosen

    root = Path(search_root).expanduser().resolve()
    if not root.is_dir():
        raise DatasetCheckError(
            f"数据搜索目录不存在：{root}。请先检查平台已添加的数据，"
            "或通过 --dataset_folder 指定已有数据根目录，无需重复下载。"
        )
    candidates = {}
    scan_errors = []
    # Data directories contain many arrays but no further valid data roots.
    prune = {"DATA_S2", "DATA_S1A", "DATA_S1D", "ANNOTATIONS",
             "INSTANCE_ANNOTATIONS", ".git", ".venv", "__pycache__"}
    for current, directories, files in os.walk(
            root, followlinks=False, onerror=scan_errors.append):
        directories[:] = [name for name in directories if name not in prune]
        if "metadata.geojson" in files:
            candidate = Path(current)
            if _is_dataset_root(candidate):
                candidates[str(candidate.resolve())] = candidate.resolve()
    if scan_errors:
        raise DatasetCheckError(
            "无法完整搜索数据目录，请使用 --dataset_folder 明确指定数据根目录：\n"
            + "\n".join(str(error) for error in scan_errors[:5])
        )
    paths = sorted(candidates.values(), key=str)
    if not paths:
        raise DatasetCheckError(
            f"在 {root} 内没有找到同时含 {', '.join(ESSENTIAL)} 的目录。"
            "请确认平台数据已添加并解压，或显式指定现有数据路径。"
        )
    if len(paths) != 1:
        raise DatasetCheckError(
            "找到多个数据根目录，不能自动选择；请用 --dataset_folder 指定一个：\n"
            + "\n".join(str(path) for path in paths)
        )
    return paths[0]


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_manifest(dataset, manifest_path=None):
    if manifest_path is not None:
        manifests = [Path(manifest_path).expanduser().resolve()]
        if not manifests[0].is_file():
            raise DatasetCheckError(f"指定的传输清单不存在：{manifests[0]}")
    else:
        manifests = list(dict.fromkeys(
            path.resolve() for path in
            [dataset / "transfer_manifest.json", PROJECT / "transfer_manifest.json"]
            if path.is_file()
        ))
    if not manifests:
        return {"status": "not_present", "checked_files": [],
                "note": "未发现 transfer_manifest.json；本次不作哈希一致性声明。"}

    actual = {name: _sha256(dataset / name)
              for name in ["metadata.geojson", "NORM_S2_patch.json"]}
    checked = []
    for path in manifests:
        manifest = json.loads(path.read_text(encoding="utf-8-sig"))
        expected = {
            "metadata.geojson": manifest.get("metadata_sha256"),
            "NORM_S2_patch.json": manifest.get("normalization_sha256"),
        }
        # Also accept filename-indexed manifests, useful for a manual transfer.
        for field in ["data_files", "files"]:
            entries = manifest.get(field)
            if isinstance(entries, dict):
                for name in expected:
                    value = entries.get(name)
                    if isinstance(value, dict):
                        expected[name] = value.get("sha256", expected[name])
                    elif isinstance(value, str):
                        expected[name] = value
        for name, wanted in expected.items():
            if not isinstance(wanted, str) or len(wanted) != 64:
                raise DatasetCheckError(f"传输清单 {path} 缺少 {name} 的有效 SHA-256。")
            if actual[name].lower() != wanted.lower():
                raise DatasetCheckError(
                    f"SHA-256 不一致：{dataset / name}\n清单：{wanted}\n实际：{actual[name]}"
                )
        checked.append({"manifest": str(path), "sha256": actual.copy()})
    return {"status": "passed", "checked_files": checked}


def check_dataset(dataset_folder=None, *, manifest_path=None, verbose=True,
                  search_root=DEFAULT_SEARCH_ROOT):
    """Validate the existing data and return a JSON-serializable state dict.

    Importing this module never writes files. Only the CLI, without
    --inspect_only, saves PROJECT/cloud_data_state.json after all checks pass.
    """
    dataset = discover_dataset(dataset_folder, search_root=search_root)
    if verbose:
        print(f"数据根目录：{dataset}", flush=True)
        print("CPU 检查：元数据、全部必要文件、抽样数组与标准化配置……", flush=True)

    metadata = json.loads((dataset / "metadata.geojson").read_text(encoding="utf-8-sig"))
    features = metadata.get("features")
    if metadata.get("type") != "FeatureCollection" or not isinstance(features, list):
        raise DatasetCheckError("metadata.geojson 不是预期的 GeoJSON FeatureCollection。")
    if len(features) != 2433:
        raise DatasetCheckError(f"metadata 样本数为 {len(features)}，预期为 2433。")
    records = []
    ids = set()
    fold_counts = {fold: 0 for fold in EXPECTED_FOLDS}
    for feature in features:
        props = feature.get("properties", {})
        patch = props.get("ID_PATCH")
        fold = props.get("Fold")
        if isinstance(patch, bool) or not isinstance(patch, int) or patch in ids:
            raise DatasetCheckError(f"ID_PATCH 必须是唯一整数，发现异常：{patch!r}")
        if isinstance(fold, bool) or fold not in fold_counts:
            raise DatasetCheckError(f"patch {patch} 的 Fold 无效：{fold!r}")
        ids.add(patch)
        fold_counts[fold] += 1
        dates = props.get("dates-S2")
        if isinstance(dates, str):
            dates = json.loads(dates)
        if not isinstance(dates, dict) or not dates:
            raise DatasetCheckError(f"patch {patch} 缺少非空 dates-S2 字典。")
        records.append({"patch_id": patch, "fold": int(fold), "dates_count": len(dates)})
    if fold_counts != EXPECTED_FOLDS:
        raise DatasetCheckError(f"五折数量不符：{fold_counts}；预期 {EXPECTED_FOLDS}。")
    fold3_counts = {"train": sum(fold_counts[f] for f in [3, 4, 5]),
                    "val": fold_counts[1], "test": fold_counts[2]}
    if fold3_counts != {"train": 1452, "val": 487, "test": 494}:
        raise DatasetCheckError(f"Fold 3 划分样本数不符：{fold3_counts}")

    missing = []
    for patch in sorted(ids):
        for path in [dataset / "DATA_S2" / f"S2_{patch}.npy",
                     dataset / "ANNOTATIONS" / f"TARGET_{patch}.npy"]:
            if not path.is_file() or path.stat().st_size == 0:
                missing.append(str(path))
    if missing:
        raise DatasetCheckError(
            f"发现 {len(missing)} 个缺失或空文件，前 10 个为：\n" + "\n".join(missing[:10])
        )

    normalization = json.loads((dataset / "NORM_S2_patch.json").read_text(encoding="utf-8-sig"))
    expected_keys = {f"Fold_{fold}" for fold in EXPECTED_FOLDS}
    if set(normalization) != expected_keys:
        raise DatasetCheckError("NORM_S2_patch.json 必须包含且仅包含 Fold_1 到 Fold_5。")
    for name, values in normalization.items():
        mean = np.asarray(values.get("mean", []), dtype=np.float64)
        std = np.asarray(values.get("std", []), dtype=np.float64)
        if (mean.shape != (10,) or std.shape != (10,)
                or not np.isfinite(mean).all() or not np.isfinite(std).all()
                or not (std > 0).all()):
            raise DatasetCheckError(f"{name} 标准化统计异常：必须为 10 维有限均值、有限正标准差。")

    # Deterministically sample the first, middle and longest series from each fold.
    selected = {}
    for fold in EXPECTED_FOLDS:
        subset = sorted((r for r in records if r["fold"] == fold), key=lambda r: r["patch_id"])
        for record in [subset[0], subset[len(subset) // 2], max(subset, key=lambda r: r["dates_count"])]:
            selected[record["patch_id"]] = record
    samples = []
    for patch, record in sorted(selected.items()):
        try:
            image = np.load(dataset / "DATA_S2" / f"S2_{patch}.npy", mmap_mode="r", allow_pickle=False)
            target = np.load(dataset / "ANNOTATIONS" / f"TARGET_{patch}.npy", mmap_mode="r", allow_pickle=False)
        except (ValueError, OSError, EOFError) as error:
            raise DatasetCheckError(f"patch {patch} 的 NPY 无法读取：{error}") from error
        if (image.ndim != 4 or image.shape[1:] != (10, 128, 128)
                or image.shape[0] != record["dates_count"]):
            raise DatasetCheckError(
                f"patch {patch} S2 形状 {image.shape} 与预期 "
                f"({record['dates_count']}, 10, 128, 128) 不一致。"
            )
        if target.ndim != 3 or target.shape[0] < 1 or target.shape[1:] != (128, 128):
            raise DatasetCheckError(f"patch {patch} TARGET 形状异常：{target.shape}；首层应为 128×128。")
        semantic = target[0]
        if (not np.isfinite(semantic).all() or semantic.min() < 0
                or semantic.max() > 19 or not np.equal(semantic, np.floor(semantic)).all()):
            raise DatasetCheckError(f"patch {patch} 语义标签应为 0 到 19 的有限整数。")
        samples.append({**record, "image_shape": list(image.shape),
                        "image_dtype": str(image.dtype), "target_shape": list(target.shape),
                        "label_range": [int(semantic.min()), int(semantic.max())]})
        del image, target, semantic

    manifest_check = _check_manifest(dataset, manifest_path=manifest_path)
    state = {
        "passed": True,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "dataset_folder": str(dataset),
        "metadata_samples": len(records),
        "unique_patch_ids": len(ids),
        "fold_counts": {str(fold): count for fold, count in fold_counts.items()},
        "fold3_split": {"train_folds": [3, 4, 5], "val_folds": [1], "test_folds": [2]},
        "fold3_counts": fold3_counts,
        "required_files_present_nonempty": {"S2": len(ids), "TARGET": len(ids)},
        "normalization": {"passed": True, "folds": 5, "channels": 10},
        "array_samples_checked": len(samples),
        "array_samples": samples,
        "manifest_check": manifest_check,
        "scope": "All required filenames checked; array structures and labels sampled; no full array checksum scan.",
    }
    if verbose:
        print("PASS：2433 个唯一 ID；全部必要 S2/TARGET 文件存在且非空。", flush=True)
        print(f"Fold 3：训练 {fold3_counts['train']}、验证 {fold3_counts['val']}、测试 {fold3_counts['test']}。", flush=True)
        print(f"抽样 {len(samples)} 组数组结构、标签及五折标准化统计通过；"
              f"传输清单：{manifest_check['status']}。", flush=True)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_folder", type=Path, default=None,
                        help="已有数据根目录；省略时仅搜索 /home/featurize/data。")
    parser.add_argument("--inspect_only", action="store_true", help="只打印检查结果，不写状态文件。")
    parser.add_argument("--manifest_path", type=Path, default=None, help="可选的传输清单路径。")
    args = parser.parse_args()
    try:
        state = check_dataset(args.dataset_folder, manifest_path=args.manifest_path)
        print(json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False))
        if not args.inspect_only:
            destination = PROJECT / "cloud_data_state.json"
            destination.write_text(json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                   encoding="utf-8")
            print(f"检查状态已保存：{destination}")
    except (DatasetCheckError, OSError, ValueError, TypeError, KeyError) as error:
        print(f"数据检查失败：{error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
