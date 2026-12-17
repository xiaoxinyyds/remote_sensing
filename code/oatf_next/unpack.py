"""Stream a verified local tar.zst or the numbered ModelScope parts into one directory."""
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
from pathlib import Path

NAME = 'PASTIS-R_AnySat.tar.zst'
SIZE = 52442481956
DIGEST = '50d19d38c95d43d0af930782ac6cab675a9cc78e770f3b39e04a8f1e85d8ae09'
INDEX = Path(__file__).with_name('PASTIS-R.parts.json')


def parts(root):
    p = root / NAME
    if p.is_file():
        return [(p, SIZE, DIGEST)]
    listing = json.loads(INDEX.read_bytes())
    if listing['sha256'] != DIGEST or listing['bytes'] != SIZE:
        raise ValueError("Unexpected volume manifest")
    entries = []
    for i, (name, n, sha) in enumerate(listing['parts'],1):
        if name != f'{NAME}.part{i:03d}':
            raise ValueError("Unexpected volume name")
        entries.append((root/name, n, sha))
    return entries


class Joined:
    def __init__(self, entries):
        self.entries = iter(entries)
        self.file = None
        self.total = hashlib.sha256()
        self.count = 0

    def read(self, n):
        while True:
            if self.file is None:
                p, _, sha = next(self.entries, (None, None, None))
                if p is None:
                    return b''
                self.file = p.open('rb')
                self.digest = hashlib.sha256()
                self.expected = sha
            b = self.file.read(n)
            if b:
                self.total.update(b)
                self.digest.update(b)
                self.count += len(b)
                return b
            self.file.close()
            if self.digest.hexdigest() != self.expected:
                raise ValueError(f"Bad SHA256: {self.file.name}")
            self.file = None


def extract(src, dest):
    import zstandard
    src, dest = Path(src).resolve(), Path(dest).resolve()
    if dest.exists():
        raise FileExistsError(f"{dest} exists. Use --data to validate the existing dataset.")
    entries=parts(src)
    for p, n, _ in entries:
        if not p.is_file() or p.stat().st_size != n:
            raise FileNotFoundError(f"Missing or wrong length: {p} ({n} bytes expected)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest.parent).free < 68*2**30:
        raise OSError("Allow 68 GiB of free disk for PASTIS-R extraction")
    tmp=dest.with_name(dest.name+f".extracting-{os.getpid()}")
    tmp.mkdir()
    read=Joined(entries)
    actual={}
    allowed=re.compile(r"PASTIS-R/(metadata[.]geojson|SHA256SUMS|NORM_(?:S2|S1A|S1D)_patch[.]json|DATA_(S2|S1A|S1D)/\2_[0-9]+[.]npy|ANNOTATIONS/TARGET_[0-9]+[.]npy)")
    try:
        with zstandard.ZstdDecompressor().stream_reader(read, read_across_frames=True, closefd=False) as stream:
            with tarfile.open(mode='r|', fileobj=stream, bufsize=2**20) as arc:
                for m in arc:
                    matched=allowed.fullmatch(m.name)
                    if not (matched and m.isfile() and 0<m.size<512*2**20):
                        raise ValueError(f"Unexpected member: {m.name}")
                    name=matched[1]
                    p=tmp/name
                    p.parent.mkdir(parents=True,exist_ok=True)
                    h=hashlib.sha256()
                    with arc.extractfile(m) as f, p.open('xb') as g:
                        while block:=f.read(2**20):
                            h.update(block)
                            g.write(block)
                    if name!='SHA256SUMS':
                        actual[name]=h.hexdigest()
                    if len(actual)%500==0:
                        print(f"Extracted and hashed {len(actual)}/9736",flush=True)
            while stream.read(2**20):
                pass
        while read.read(2**20):
            pass
        if read.total.hexdigest()!=DIGEST or read.count!=SIZE:
            raise ValueError("Bad complete archive hash")
        expected={name:d for d,name in (line.split('  ',1) for line in (tmp/'SHA256SUMS').read_text().splitlines())}
        if len(actual)!=9736 or expected!=actual:
            raise ValueError("Extracted data do not match the file manifest")
        tmp.rename(dest)
        print("Verified complete archive and 9,736 files", dest, flush=True)
    finally:
        if read.file:
            read.file.close()
        if tmp.exists():
            shutil.rmtree(tmp)


if __name__ == '__main__':
    if len(sys.argv)!=3:
        sys.exit("python unpack.py DIRECTORY_WITH_ARCHIVE_OR_PARTS DESTINATION")
    extract(*sys.argv[1:])
