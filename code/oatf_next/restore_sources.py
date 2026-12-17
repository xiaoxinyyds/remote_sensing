"""Reconstruct the Ghana and SICKLE sources recorded in the seed-1 reports."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
import runpy
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import sleep
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
V2 = ROOT.parent / "oatf_v2/ops/fetch_utae_segmask.py"
UTAE = Path("vendor/utae_segmask")
MODEL_DIRS = ("adapters", "core", "ghana_baseline", "vendor", "sickle")
EXPECTED = {
    "ghana": "ebf4d6fa45abfa29a05e20dea8a9ce446814656b548ecd3806ae48686b68868f",
    "ghana-rsff": "a89b52b033ce90ab830dfd355ce85a3b78584bb8e34be81510c8ca59584531ac",
    "sickle": "da2f14a1abbd7fa73e4f6a02442e7cadadb6a299ab044a2935157509b36dec4c",
}


def fingerprint(root):
    # The original Ghana run sorted paths on Linux, including on a case-sensitive FS.
    files = [root / "train.py", root / "protocol.py"]
    for name in MODEL_DIRS:
        files.extend(sorted((root / name).rglob("*.py"), key=lambda p: p.relative_to(root).parts))
    payload = "".join(f"{p.relative_to(root).as_posix()}:{sha256(p.read_bytes()).hexdigest()}" for p in files)
    return sha256(payload.encode()).hexdigest()


def verify(root, version):
    actual = fingerprint(root)
    if actual != EXPECTED[version]:
        raise RuntimeError(f"{version} source mismatch in {root}: {actual}, expected {EXPECTED[version]}")


def patch(where, name):
    path = ROOT / "source_versions" / (name + ".patch")
    subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--unidiff-zero", "--whitespace=nowarn", str(path)],
                   check=True, cwd=where)


def copy_package(work, restore):
    # Keep run directories, training caches, weights and other local output out of exports.
    roots = (*MODEL_DIRS, "protocol", "licenses", "third_party_licenses", "pastis", "evidence", "zip_tools")
    entrypoints = (
        "README.md", "requirements.txt", "plan.py", "train.py", "protocol.py", "prepare_ghana.py",
        "calibrate.py", "estimate.py", "summarize.py", "test_pipeline.py", "test_summary.py",
        "PASTIS-R-SOURCES.md", "PASTIS-R.parts.json", "server-requirements.txt", "run.py", "start.sh",
        "unpack.py", "validate_data.py", "PASTIS_ANY_SAT.md", "bench.py",
    )
    candidates = [ROOT / name for name in entrypoints if (ROOT / name).is_file()]
    for folder in roots:
        for path in (ROOT / folder).rglob("*"):
            rel = path.relative_to(ROOT)
            if not path.is_file() or path.name.endswith(".private.json"):
                continue
            if any(part.startswith(".") or part in ("__pycache__", "runs", "outputs", "secrets") for part in rel.parts):
                continue
            if restore and rel.is_relative_to(UTAE) and path.name not in ("point_ops.py", "SOURCE.md"):
                continue
            if path.suffix in (".py", ".txt", ".md", ".csv", ".json", ".typed") or path.name in (
                    "LICENSE", "METADATA", "RECORD", "WHEEL"):
                candidates.append(path)
    for source in candidates:
        if not source.resolve().is_relative_to(ROOT) or source.is_symlink():
            raise ValueError(f"Unexpected source link: {source}")
        target = work / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def fetch_utae(dest, helper):
    """Fetch only the nine needed files. Check the patched V2 bytes before further edits."""
    commit = helper["COMMIT"]
    helper["verify"](dest / helper["POINT_OPS"], helper["POINT_OPS_SHA256"])

    def fetch(name):
        rel = helper["UPSTREAM_DIR"] + "/" + name
        urls = (
            f"https://raw.githubusercontent.com/was-xy/extended-pastis-r/{commit}/{rel}",
            f"https://api.github.com/repos/was-xy/extended-pastis-r/contents/{rel}?ref={commit}",
        )
        for attempt in range(4):
            request = Request(urls[attempt % 2], headers={
                "User-Agent": "OATF-Net-reproduction", "Accept": "application/vnd.github.raw+json"})
            try:
                with urlopen(request, timeout=12) as response:
                    raw = response.read(131073)
                if not 0 < len(raw) <= 131072:
                    raise ValueError(f"Unexpected source length for {name}")
                return name, raw
            except (OSError, HTTPException) as exc:
                if attempt == 3:
                    raise RuntimeError(f"Cannot download {name}. Try --upstream or --v2-vendor.") from exc
                sleep(attempt + 1)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, raw in pool.map(fetch, helper["UPSTREAM_FILES"]):
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            (dest / name).write_bytes(raw)
    subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--whitespace=nowarn",
                    str(V2.with_name("utae_segmask.patch"))], cwd=dest, check=True)
    for name, digest in helper["UPSTREAM_FILES"].items():
        source = dest / name
        source.write_bytes(source.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
        helper["verify"](source, digest)


def restore_utae(work, helper, args):
    dest = work / UTAE
    if args.v2_vendor:
        for name, digest in helper["UPSTREAM_FILES"].items():
            path = args.v2_vendor / name
            helper["verify"](path, digest)
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest / name)
    elif args.upstream:
        helper["restore"](dest, args.upstream)
    else:
        fetch_utae(dest, helper)
    for name in helper["UPSTREAM_FILES"]:
        source = dest / name
        source.write_bytes(source.read_bytes().replace(b"\r\n", b"\n"))
    patch(dest, "v2-to-sickle")


def convert(work, version):
    verify(work, "sickle")
    if version == "sickle":
        return
    # Only the disposable copy is patched. The historical Ghana tree lacks this module.
    (work / "adapters/sparse_masks.py").unlink()
    patch(work, "sickle-to-ghana-rsff")
    verify(work, "ghana-rsff")
    if version == "ghana":
        # The FP32 edit used mixed line endings. The original RSFF file was entirely CRLF.
        block = work / "vendor/rsff/networks/myblocks_finalnew.py"
        block.write_bytes(block.read_bytes().replace(b"\r\n", b"\n"))
        patch(work, "ghana-rsff-to-ghana")
        block.write_bytes(block.read_bytes().replace(b"\n", b"\r\n"))
        verify(work, "ghana")


def install_missing(work, names):
    for name in names:
        path = ROOT / UTAE / name
        if (path.exists() or path.is_symlink()) and (
                path.is_symlink() or not path.is_file() or path.read_bytes() != (work / UTAE / name).read_bytes()):
            raise FileExistsError(f"Refusing to replace local changes in {path}")
    for name in names:
        path = ROOT / UTAE / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write((work / UTAE / name).read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=EXPECTED, default="sickle")
    parser.add_argument("--output", type=Path, help="New or empty directory for a standalone training tree")
    parser.add_argument("--check", action="store_true", help="Only compare the specified tree with the run fingerprint")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--upstream", type=Path, help="Local Git clone of was-xy/extended-pastis-r")
    source.add_argument("--v2-vendor", type=Path, help="Verified project_earlystop/vendor/utae_segmask from OATF V2")
    args = parser.parse_args()
    target = args.output.resolve() if args.output else ROOT
    if not args.check:
        if not args.output and args.version != "sickle":
            parser.error("Historical Ghana snapshots require --output")
        if args.output and target.exists() and (not target.is_dir() or any(target.iterdir())):
            parser.error("Use a new or empty --output directory")
        if args.output and target.is_relative_to(ROOT):
            parser.error("Keep exports outside the source tree")
        helper = runpy.run_path(str(V2))
        restore = args.upstream or args.v2_vendor or fingerprint(ROOT) != EXPECTED["sickle"]
        with TemporaryDirectory(prefix="oatf-next-") as temp:
            work = Path(temp)
            copy_package(work, restore)
            if restore:
                restore_utae(work, helper, args)
            convert(work, args.version)
            if args.output:
                shutil.copytree(work, target, dirs_exist_ok=True)
            elif restore:
                install_missing(work, helper["UPSTREAM_FILES"])
    verify(target, args.version)
    print(args.version, EXPECTED[args.version], target)


if __name__ == "__main__":
    main()
