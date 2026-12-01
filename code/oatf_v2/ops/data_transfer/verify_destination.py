"""Verify the transferred PASTIS-R payload on the mounted data disk."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from datetime import datetime,timezone

base=Path(__file__).resolve().parent
root=Path('/data/PASTIS-R')
manifest=json.loads((base/'source_manifest.json').read_text(encoding='utf-8'))
expected_uuid=(base/'disk_uuid').read_text(encoding='ascii').strip()
uuid=subprocess.check_output(['findmnt','-n','-M','/data','-o','UUID'],text=True).strip()
assert uuid==expected_uuid, 'Expected PASTIS-R data disk is absent'
checks=manifest['file_sizes']
actual={}
for directory in manifest['dirs']:
    for file in (root/directory).rglob('*'):
        if file.is_symlink():
            raise ValueError(f'Unexpected symbolic link {file.relative_to(root)}')
        if file.is_file():
            actual[file.relative_to(root).as_posix()]=file.stat().st_size
actual['metadata.geojson']=(root/'metadata.geojson').stat().st_size
differences=[k for k in actual.keys()|checks.keys() if actual.get(k)!=checks.get(k)]
if differences:
    raise ValueError(f'{len(differences)} file-size/name mismatches, first: {differences[:5]}')
for name, digest in manifest['sample_sha256'].items():
    h=sha256()
    with (root/name).open('rb') as stream:
        for piece in iter(lambda: stream.read(1024**2),b''):
            h.update(piece)
    if h.hexdigest()!=digest:
        raise ValueError(f'Hash mismatch: {name}')
features=json.loads((root/'metadata.geojson').read_text(encoding='utf-8'))['features']
ids={item['properties']['ID_PATCH'] for item in features}
assert len(features)==len(ids)==2433
for patch in ids:
    for series in ('S2','S1A','S1D'):
        if f'DATA_{series}/{series}_{patch}.npy' not in actual:
            raise ValueError(f'Missing {series} patch {patch}')
    if f'ANNOTATIONS/TARGET_{patch}.npy' not in actual:
        raise ValueError(f'Missing label for patch {patch}')
# End-to-end read of NPY headers for one representative patch of every fold.
from ast import literal_eval
import struct
def npy_shape(path):
    with path.open('rb') as stream:
        prefix=stream.read(8)
        assert prefix[:6]==b'\x93NUMPY'
        version=prefix[6]
        length=struct.unpack('<H' if version==1 else '<I',stream.read(2 if version==1 else 4))[0]
        return tuple(literal_eval(stream.read(length).decode('latin1'))['shape'])
samples={}
for feat in features:
    attr=feat['properties']
    fold=str(attr['Fold'])
    if fold in samples:
        continue
    patch=attr['ID_PATCH']
    target=npy_shape(root/f'ANNOTATIONS/TARGET_{patch}.npy')
    assert target[-2:]==(128,128)
    for modality,channels in (('S2',10),('S1A',3),('S1D',3)):
        shape=npy_shape(root/f'DATA_{modality}/{modality}_{patch}.npy')
        assert len(shape)==4 and shape[1:]==(channels,128,128)
    samples[fold]=patch
assert set(samples)=={'1','2','3','4','5'}
report={'status':'verified','completed_at_utc':datetime.now(timezone.utc).isoformat(),
        'destination':str(root),'disk_uuid':uuid,'file_count':len(actual),'bytes':sum(actual.values()),
        'sample_sha256_checked':len(manifest['sample_sha256']),'verified_patch_ids':len(ids),
        'npy_header_samples_by_fold':samples,'metadata_sha256':manifest['sample_sha256']['metadata.geojson']}
pending=base/'verified.tmp'
pending.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
pending.replace(base/'verified.json')
# Remove just the one forced-command transfer authorization after the verified upload.
keys=Path.home()/'.ssh/authorized_keys'
lines=keys.read_text(encoding='utf-8').splitlines()
tag=(base/'transfer_key.pub').read_text(encoding='utf-8').strip()
new_lines=[line for line in lines if not line.endswith(' '+tag)]
if len(new_lines)!=len(lines):
    with tempfile.NamedTemporaryFile('w',encoding='utf-8',dir=keys.parent,delete=False) as temp:
        temp.write('\n'.join(new_lines)+'\n')
        pending=Path(temp.name)
    pending.chmod(0o600)
    pending.replace(keys)
print(json.dumps({**report,'temporary_receiver_key_removed':len(new_lines)==len(lines)-1}))
