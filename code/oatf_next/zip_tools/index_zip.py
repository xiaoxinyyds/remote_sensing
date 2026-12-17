"""Index only the S1/S2 and mask entries of the archived official SICKLE ZIP64."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import struct
import zipfile
import zlib

CSV = "sickle_dataset_tabular.csv"
ZIP_SHA = "49b640eb2d271d4f393422c26984b235ac3a47e760f7e5718c5b8fd177dd69a7"
CSV_SHA = "6f414d88aa53b13845ef4b44a9da651a13705b2335435275ad41b659a524913c"
INDEX_SHA = "ccec6437ff6c8c0f089ac22f149a100499616a1ae84b5469f2b59b5ea0b75a03"
LOCAL = struct.Struct(zipfile.structFileHeader)
CENTRAL = struct.Struct(zipfile.structCentralDir)


def verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {path.name}. Check the input version.")


def read_at(f, entry):
    name, offset, method, compressed, size, crc = entry
    f.seek(offset)
    h = LOCAL.unpack(f.read(LOCAL.size))
    if h[0] != b"PK\x03\x04" or h[3] & 1 or h[4] != method or f.read(h[10]) != name.encode():
        raise ValueError("Unexpected ZIP local header")
    f.read(h[11])
    data = f.read(compressed)
    if len(data) != compressed:
        raise EOFError("Incomplete ZIP member")
    if method == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    elif method != zipfile.ZIP_STORED:
        raise ValueError("Unsupported compression method")
    if len(data) != size or zlib.crc32(data) != crc:
        raise ValueError("Member size or CRC mismatch")
    return data


def scan(archive):
    # The full ZIP contains >3 million entries. Stream the central directory
    # instead of allocating a ZipInfo object for every unused product.
    members = defaultdict(list)
    counts = Counter()
    seen = set()
    table = None
    with archive.open("rb", buffering=8 << 20) as f, archive.open("rb") as raw:
        entries, length, start = zipfile._EndRecData(f)[4:7]
        f.seek(start)
        for _ in range(entries):
            c = CENTRAL.unpack(f.read(CENTRAL.size))
            name = f.read(c[12])
            extra = f.read(c[13])
            f.read(c[14])
            if c[0] != b"PK\x01\x02":
                raise ValueError("Bad central directory")
            if not name.startswith((b"images/S1/npy/", b"images/S2/npy/", b"masks/10m/", CSV.encode())):
                continue
            if name.endswith(b"/"):
                continue
            crc, compressed, size = c[9:12]
            offset = c[18]
            if 0xFFFFFFFF in (compressed, size, offset):
                info = zipfile.ZipInfo()
                info.compress_size, info.file_size, info.header_offset = compressed, size, offset
                info.extra = extra
                info._decodeExtra()
                compressed, size, offset = info.compress_size, info.file_size, info.header_offset
            if c[5] & 1 or size >= 32 << 20 or offset + compressed >= start or name in seen:
                raise ValueError("Unexpected or duplicate ZIP member")
            seen.add(name)
            name = name.decode()
            entry = (name, offset, c[6], compressed, size, crc)
            if name == CSV:
                table = read_at(raw, entry)
                continue
            if name.endswith(".npz"):
                key, uid = name.split("/")[1].lower(), int(name.split("/")[3])
            elif name.endswith(".tif"):
                key, uid = "mask", int(Path(name).stem)
            else:
                continue
            counts[key] += 1
            members[uid].append(entry)
        if f.tell() != start + length or counts != dict(mask=2164, s1=37657, s2=126503):
            raise ValueError("Archive coverage mismatch")
    index = json.dumps(members, separators=(",", ":")).encode()
    if not table or hashlib.sha256(table).hexdigest() != CSV_SHA or hashlib.sha256(index).hexdigest() != INDEX_SHA:
        raise ValueError("Unexpected table or index digest")
    return table, index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True, type=Path, dest="archive")
    parser.add_argument("--work", required=True, type=Path, help="New or empty private index directory")
    args = parser.parse_args()
    if args.work.exists() and any(args.work.iterdir()):
        parser.error("Use an empty directory. Reuse a verified index with convert.py.")
    verify(args.archive, ZIP_SHA)
    print("ZIP SHA-256 OK. Indexing...", flush=True)
    table, index = scan(args.archive)
    args.work.mkdir(parents=True, exist_ok=True)
    for name, data in [(CSV, table), ("index.json", index)]:
        with (args.work / name).open("xb") as f:
            f.write(data)
    print("CSV and index SHA-256 OK. 2164 masks, 37657 S1 files, 126503 S2 files.")


if __name__ == "__main__":
    main()
