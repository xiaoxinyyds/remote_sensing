"""Stage the published V2 recipe into a fresh Linux deployment workspace."""

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile


LEGACY_FILES = (
    "train_v2.py",
    "src/oatf/nextstage/runner.py",
    "configs/ours.json",
    "configs/maestro.json",
    "configs/maestro_lr1e4.json",
    "configs/utae_segmask.json",
    "configs/rsff.json",
)
UTAE_FILES = (
    "mask2former/dist_helper.py",
    "mask2former/mask_criterion.py",
    "mask2former/mask2decoder.py",
    "mask2former/mask2former_loss.py",
    "mask2former/matcher.py",
    "mask2former/misc.py",
    "mask2former/point_ops.py",
    "models/ltae.py",
    "models/positional_encoding.py",
    "models/utae_segmask.py",
)
CONTROLS = ("queue_earlystop.py", "monitor_earlystop.py")
HOSTS = ("west_e", "west_b")
MODELS = ("ours", "maestro_lr1e4", "utae_segmask")


def overlaps(first, second):
    return first.is_relative_to(second) or second.is_relative_to(first)


def validate_sources(ops, active, legacy):
    for path in (
        *(ops / name for name in (*CONTROLS, "queue_plan.json")),
        *(active / name for name in LEGACY_FILES),
        *(legacy / name for name in LEGACY_FILES),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Required source is missing: {path}")
    vendor = active / "vendor" / "utae_segmask"
    missing = [name for name in UTAE_FILES if not (vendor / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Restore the pinned UTAE-SegMask sources under {vendor}: "
            + ", ".join(missing)
        )


def read_plan(path, data):
    try:
        return json.loads(data)
    except (UnicodeError, ValueError) as exc:
        raise ValueError(f"Invalid JSON queue plan: {path}") from exc


def validate_template(plan):
    if not isinstance(plan, dict) or set(plan) != set(HOSTS):
        raise ValueError("Queue template must define west_e and west_b")
    expected = {
        f"{model}-f{fold}": (model, fold)
        for model in MODELS
        for fold in range(1, 6)
    }
    seen = set()
    for host in HOSTS:
        if not isinstance(plan[host], list):
            raise ValueError(f"Queue template jobs for {host} must be a list")
        for job in plan[host]:
            if not isinstance(job, dict):
                raise ValueError(f"Invalid queue job on {host}")
            job_id = job.get("id")
            if (
                not isinstance(job_id, str)
                or job_id not in expected
                or job_id in seen
                or job.get("conditional")
                or type(job.get("fold")) is not int
                or expected[job_id] != (job.get("model"), job["fold"])
            ):
                raise ValueError(f"Invalid or duplicate official queue job on {host}: {job_id}")
            seen.add(job_id)
    if seen != set(expected):
        raise ValueError("Queue template must assign all 15 official jobs")


def validate_existing_plan(path, plan):
    if not os.path.lexists(path):
        return False
    if path.is_symlink() or not path.is_file() or read_plan(path, path.read_bytes()) != plan:
        raise ValueError(f"Existing shared queue plan differs from the template: {path}")
    return True


def install_plan(source, destination, plan):
    if validate_existing_plan(destination, plan):
        return
    with tempfile.TemporaryDirectory(prefix=".queue-plan-", dir=destination.parent) as directory:
        pending = Path(directory) / destination.name
        with pending.open("wb") as stream:
            stream.write(source)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            # Linking publishes a complete file without replacing a second host's plan.
            os.link(pending, destination)
        except FileExistsError:
            if not validate_existing_plan(destination, plan):
                raise


def prepare(ops, root, shared):
    ops = ops.resolve()
    bundle = ops.parent
    if os.path.lexists(root):
        raise FileExistsError(f"Run root already exists: {root}")
    root, shared = root.resolve(), shared.resolve()
    if overlaps(root, shared) or overlaps(root, bundle) or overlaps(shared, bundle):
        raise ValueError("Run root, shared root and source bundle must be disjoint")

    active = bundle / "project_earlystop"
    legacy = bundle / "legacy_project_files"
    validate_sources(ops, active, legacy)
    template = ops / "queue_plan.json"
    plan_bytes = template.read_bytes()
    plan = read_plan(template, plan_bytes)
    validate_template(plan)
    target_plan = shared / template.name
    validate_existing_plan(target_plan, plan)

    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{root.name}-", dir=root.parent) as directory:
        staged = Path(directory) / "workspace"
        staged.mkdir()
        ignored = shutil.ignore_patterns("__pycache__", "*.pyc")
        shutil.copytree(active, staged / "project_earlystop", ignore=ignored)
        shutil.copytree(active, staged / "project", ignore=ignored)
        for name in LEGACY_FILES:
            shutil.copyfile(legacy / name, staged / "project" / name)
        for name in CONTROLS:
            shutil.copyfile(ops / name, staged / name)

        if os.path.lexists(root):
            raise FileExistsError(f"Run root already exists: {root}")
        shared.mkdir(parents=True, exist_ok=True)
        install_plan(plan_bytes, target_plan, plan)
        staged.rename(root)
    return root, target_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="New host-specific run root")
    parser.add_argument("--shared", type=Path, required=True, help="Common mounted queue directory")
    args = parser.parse_args()
    try:
        root, plan = prepare(Path(__file__).parent, args.root.expanduser(), args.shared.expanduser())
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"Prepared run root {root}")
    print(f"Shared queue plan {plan}")


if __name__ == "__main__":
    main()
