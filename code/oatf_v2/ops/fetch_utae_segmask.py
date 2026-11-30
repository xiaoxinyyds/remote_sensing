"""Restore the exact UTAE-SegMask dependency used for the PASTIS-R V2 runs."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile


COMMIT = "15c38c9ae5b9433423f4de53f9b358378b01f36c"
UPSTREAM_DIR = "utae-segmask-semantic"
ARCHIVE_URL = f"https://codeload.github.com/was-xy/extended-pastis-r/zip/{COMMIT}"
OPS = Path(__file__).resolve().parent
DEFAULT_DESTINATION = OPS.parent / "project_earlystop" / "vendor" / "utae_segmask"
POINT_OPS = "mask2former/point_ops.py"
UPSTREAM_FILES = {
    "models/ltae.py": "f95b51658eacfaf676618f8f79557af282c64eddae40734f478e8465cfb35a95",
    "models/positional_encoding.py": "6557f757cb045689d1729ca2deaf741d9866a6e3f03e47eafdbc49241c2dc71e",
    "models/utae_segmask.py": "f4ba3894d53de4159616fec34e0c28e4a814ed0bec17bccc9ed603adec727863",
    "mask2former/dist_helper.py": "c30cadbfe06e856a5cb08287ebd72da7eaad0c79b9e08956bd3ad67a11460ce2",
    "mask2former/mask_criterion.py": "31192c1ee9cde8652762a5fd314df37fb1fe6fdb806ae36dd9fb9448700ee61b",
    "mask2former/mask2decoder.py": "b5f7fd0a59a4720a41be55161e55c05ebb72dac5a94ee16c31be525bc986e807",
    "mask2former/mask2former_loss.py": "b36cfa19439ceaf82620d17bd6dd9029afbc39ffda72dda722d8e1cacdecee54",
    "mask2former/matcher.py": "dfcaded728890baac26926d2d85a010e62e378659e8ad7ec54d5afac0be8278b",
    "mask2former/misc.py": "8516e35e8198ddfbff2d9911135c84b0738611d9a3cdff27498f16c54c421c6c",
}
POINT_OPS_SHA256 = "b6740cf44459cd556f799d774473bd0c3d4df9c20d3f01cc171ef6cda7715a04"


def verify(path, expected):
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {actual}"
        )


def write_upstream(staging, upstream):
    for relative in UPSTREAM_FILES:
        (staging / relative).parent.mkdir(parents=True, exist_ok=True)
    if upstream is not None:
        subprocess.run(
            ["git", "-C", str(upstream), "cat-file", "-e", f"{COMMIT}^{{commit}}"],
            check=True,
        )
        for relative in UPSTREAM_FILES:
            original = subprocess.check_output(
                ["git", "-C", str(upstream), "show", f"{COMMIT}:{UPSTREAM_DIR}/{relative}"]
            )
            (staging / relative).write_bytes(original)
        return

    request = Request(ARCHIVE_URL, headers={"User-Agent": "OATF-Net-V2-reproduction"})
    with urlopen(request, timeout=60) as response:
        package = BytesIO(response.read())
    with ZipFile(package) as archive:
        for relative in UPSTREAM_FILES:
            member = f"extended-pastis-r-{COMMIT}/{UPSTREAM_DIR}/{relative}"
            (staging / relative).write_bytes(archive.read(member))


def restore(destination, upstream):
    point_ops = destination / POINT_OPS
    point_ops_source = point_ops if point_ops.exists() else DEFAULT_DESTINATION / POINT_OPS
    if not point_ops_source.is_file():
        raise FileNotFoundError(f"Missing the repository PointRend adapter: {point_ops_source}")
    verify(point_ops_source, POINT_OPS_SHA256)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".utae-segmask-", dir=destination.parent) as work:
        staging = Path(work)
        write_upstream(staging, upstream)
        subprocess.run(
            ["git", "apply", "--whitespace=nowarn", str(OPS / "utae_segmask.patch")],
            cwd=staging,
            check=True,
        )
        for relative, expected in UPSTREAM_FILES.items():
            source = staging / relative
            # The deployment recorded these vendored files with Windows line endings.
            deployed_bytes = source.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            source.write_bytes(deployed_bytes)
            verify(source, expected)
        if not point_ops.exists():
            source_copy = staging / POINT_OPS
            source_copy.write_bytes(point_ops_source.read_bytes())
            verify(source_copy, POINT_OPS_SHA256)
            point_ops.parent.mkdir(parents=True, exist_ok=True)
            source_copy.replace(point_ops)
        for relative in UPSTREAM_FILES:
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            (staging / relative).replace(target)
    print(f"Verified {len(UPSTREAM_FILES) + 1} UTAE-SegMask source files in {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upstream",
        type=Path,
        help=f"Read upstream files from a local Git checkout containing {COMMIT}",
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=DEFAULT_DESTINATION,
        help="Override the project_earlystop/vendor/utae_segmask destination",
    )
    args = parser.parse_args()
    restore(args.destination.resolve(), args.upstream)


if __name__ == "__main__":
    main()
