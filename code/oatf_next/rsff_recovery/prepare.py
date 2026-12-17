"""Fork only the frozen Ghana RSFF run. Check source digests before unpickling.
The original directory, fingerprints, checkpoints and log are never edited.
"""
import json, os, shutil, sys, tempfile
from pathlib import Path
import numpy as np
import torch
root=Path(__file__).resolve().parent
if len(sys.argv) != 4:
    raise SystemExit("Expected two input/output paths and the ghana-rsff source directory")
sys.path.insert(0, str(Path(sys.argv[3]).resolve()))
import train
from ghana_baseline.state import write_json
def check(ok,why):
    if not ok: raise RuntimeError(why)
def load_state(path):
    # The historical run stores the NumPy MT19937 uint32 RNG state.
    reconstruct = np.core.multiarray._reconstruct
    allowed = [np.ndarray, np.dtype, type(np.dtype(np.uint32)), reconstruct]
    if reconstruct.__module__ != 'numpy.core.multiarray':
        allowed.append((reconstruct, "numpy.core.multiarray._reconstruct"))
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location='cpu', weights_only=True)


def same(x,y,path='state'):
    check(type(x) is type(y),path)
    if isinstance(x,dict):
        check(x.keys()==y.keys(),path)
        for key in x:same(x[key],y[key],f'{path}/{key}')
    elif isinstance(x,(list,tuple)):
        check(len(x)==len(y),path)
        for a,b in zip(x,y):same(a,b,path)
    elif torch.is_tensor(x):
        check(x.dtype==y.dtype and torch.equal(x,y) and bool(torch.isfinite(x).all()),path)
    elif isinstance(x,np.ndarray):check(x.dtype==y.dtype and np.array_equal(x,y),path)
    else:check(x==y,path)
def prepare(source,dest):
    lineage=json.loads((root/'lineage.json').read_bytes())
    check(train.model_fingerprint()==lineage['fixed'],'Unrecognized code')
    check(not dest.exists() and source.is_dir(),'Missing original or destination already exists')
    for name,digest in lineage['source'].items():
        check(train.sha(source/name)==digest,'Mismatched original '+name)
    old=json.loads((source/'config.json').read_bytes())
    check(old['code_sha256']==lineage['parent'] and old['method']=='rsff' and old['dataset']=='ghana' and not old['smoke'],'Invalid parent config')
    new=dict(old,code_sha256=lineage['fixed'],precision_policy='fp32_qk_topk_softmax_v1')
    dest.parent.mkdir(parents=True,exist_ok=True)
    audit=dict(lineage,new_sha256={},note='Through epoch 4 step 500 the parent implementation was used. Only config metadata was migrated. All non-config fields were compared after reloading.')
    tmp=Path(tempfile.mkdtemp(dir=dest.parent,prefix='.preparing_'))
    for name in lineage['source']:
        f=tmp/name
        if name.endswith('.pt'):
            c=load_state(source/name)
            check(c.pop('config')==old,'Unexpected config '+name)
            if name=='last.pt':
                t=c['cursor']
                check((c['epochs_done'],t['step'],t['samples'],t['updates'],c['best']['epoch'],c['stop'])==(3,500,2000,500,3,None),'Unexpected cursor')
                audit.update(cursor=t,best=c['best'],scale=c['scaler']['scale'])
            torch.save(dict(c,config=new),f)
            readback=load_state(f)
            check(readback.pop('config')==new,'Migration failed')
            same(c,readback)
        elif name=='config.json':write_json(f,new)
        else:shutil.copyfile(source/name,f)
        audit['new_sha256'][name]=train.sha(f)
    write_json(tmp/'migration.json',audit)
    os.rename(tmp,dest)
    print('Verified fork',dest,audit['cursor'],audit['best'],audit['scale'])
if __name__=='__main__':
    prepare(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
