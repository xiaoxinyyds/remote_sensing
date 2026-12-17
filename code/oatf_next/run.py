"""One server, one visible GPU, one or more PASTIS-R folds."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
P=ROOT/'pastis'
BASE=ROOT.parent
CFG=P/'configs/anysat.json'
PY=sys.executable
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
os.environ['PYTHONDONTWRITEBYTECODE']='1'


def obj(f):
    return json.loads(f.read_bytes())


def execute(script,*args):
    cmd=[PY,'-B','-u',str(script),*map(str,args)]
    print('Running',*cmd,flush=True)
    child=subprocess.Popen(cmd,cwd=ROOT)
    def forward(sig, frame):
        if child.poll() is None:
            child.send_signal(sig)
    sigs={sig:signal.signal(sig,forward) for sig in (signal.SIGTERM,signal.SIGINT)}
    try:
        code=child.wait()
    finally:
        for sig,old in sigs.items():
            signal.signal(sig,old)
    if code:
        raise SystemExit(code)


def check_result(run, fold):
    r=obj(run/'test_results.json')
    s=r['scenarios']['none']
    identity=r['trained_run_identity']
    manifest=obj(P/f'assets/missing_v1/manifests/fold_{fold}/test/none_seed_1.json')
    if not (r['formal_result'] and r['training_completion_verified'] and r['experiment_fold']==fold
            and r['status']=='complete' and not r['smoke_run'] and r['phase']=='test'
            and r['experiment']==obj(CFG)['experiment'] and identity['model']==obj(CFG)['model']
            and r['checkpoint_epoch']==r['best_epoch'] and r['evaluation_device']=='cuda'
            and s['complete_coverage'] and sorted(s['patch_ids'])==sorted(manifest['patch_ids'])
            and s['manifest_fingerprint']==manifest['manifest_fingerprint']
            and s['valid_pixels']==sum(map(sum,s['confusion_matrix']))):
        raise RuntimeError(f"Invalid or partial report for fold {fold}")
    if (run/'best.pt').exists():
        with (run/'best.pt').open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=r['checkpoint_sha256']:
                raise ValueError("best.pt SHA256 mismatch")
    return r


def summary(parent):
    import numpy as np
    results=[]
    seen=set()
    matrix=np.zeros((19,19),dtype=np.int64)
    signatures=set()
    for i in range(1,6):
        r=check_result(parent/f'fold_{i}',i)
        ident=r['trained_run_identity']
        signatures.add((ident['implementation_fingerprint'],ident['config_sha256'],ident['metadata_sha256']))
        s=r['scenarios']['none']
        if seen.intersection(s['patch_ids']):
            raise ValueError("Overlapping test sets")
        seen.update(s['patch_ids'])
        matrix+=np.asarray(s['confusion_matrix'],dtype=np.int64)
        results.append(dict(fold=i,epoch=r['best_epoch'],mIoU=s['metrics']['mIoU']))
    if len(seen)!=2433 or len(signatures)!=1:
        raise ValueError("Missing patches or incompatible training versions")
    union=matrix.sum(0)+matrix.sum(1)-matrix.diagonal()
    miou=float((matrix.diagonal()[union>0]/union[union>0]).mean()*100)
    report=dict(method='AnySat Base',dataset='PASTIS-R',folds=results,patches=len(seen),
                pooled_mIoU_percent=miou,confusion_matrix=matrix.tolist())
    tmp=parent/'fivefold.json.tmp'
    tmp.write_text(json.dumps(report,indent=2)+'\n')
    tmp.replace(parent/'fivefold.json')
    print("Pooled test mIoU %.4f%%"%miou)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','smoke','train','status','summary'])
    parser.add_argument('--data',type=Path,default=BASE/'PASTIS-R')
    parser.add_argument('--archive-dir',type=Path,default=BASE)
    parser.add_argument('--runs',type=Path,default=BASE/'runs')
    parser.add_argument('--folds',nargs='+',type=int,choices=range(1,6),default=[1,2,3,4,5])
    parser.add_argument('--workers',type=int,default=0 if not Path('/dev/shm').is_dir() or shutil.disk_usage('/dev/shm').free<2*2**30 else 2)
    parser.add_argument('--step-save',type=int,default=20)
    parser.add_argument('--keep-steps',type=int,default=2)
    parser.add_argument('--keep-epochs',type=int,default=5)
    parser.add_argument('--skip-smoke',action='store_true')
    a=parser.parse_args()
    if len(set(a.folds))!=len(a.folds) or min(a.step_save,a.keep_steps,a.keep_epochs)<=0 or a.workers<0:
        parser.error('Check fold list, workers and checkpoint settings')
    runs=a.runs.resolve()
    base=runs/'pastis/anysat'
    if a.action=='status':
        for i in a.folds:
            f=base/f'fold_{i}'/'progress.json'
            s=obj(f) if f.exists() else {}
            print(i,{key:s.get(key) for key in ('status','phase','epoch','batch','total_batches','best_epoch','updated_at_utc')})
        return
    if a.action=='summary':
        return summary(base)
    data=a.data.resolve()
    if not data.is_dir():
        from unpack import extract
        extract(a.archive_dir,data)
    execute(ROOT/'validate_data.py','pastis',data)
    if a.action=='prepare':
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Use a server with CUDA-enabled PyTorch and an NVIDIA GPU")
    runs.mkdir(parents=True,exist_ok=True)
    print('Device',torch.cuda.get_device_name(0),'torch',torch.__version__,'workers',a.workers,flush=True)
    def train(i,run,smoke):
        options=['--config',CFG,'--data-root',data,'--fold',i,'--run-dir',run,'--device','cuda',
                 '--num-workers',a.workers,'--resume','auto','--step-save',a.step_save,
                 '--keep-epochs',a.keep_epochs,'--keep-steps',a.keep_steps]
        if smoke:
            options+=['--epochs',1,'--max-train-batches',2,'--max-val-batches',1]
        else:
            options+=['--test-after-training']
        execute(P/'train_v2.py',*options)
    todo=[]
    for i in a.folds:
        d=base/f'fold_{i}'
        if a.action=='train' and (d/'test_results.json').is_file():
            check_result(d,i)
            print('Already complete, skipping fold',i)
        else:
            todo.append(i)
    if not todo:
        return
    if a.action=='smoke' or not a.skip_smoke:
        import tempfile
        with tempfile.TemporaryDirectory(prefix='smoke_',dir=runs) as tmp:
            train(todo[0],Path(tmp),True)
            logs=runs/'_smoke'/f'fold_{todo[0]}'
            logs.mkdir(parents=True,exist_ok=True)
            for name in ('progress.json','console.log','history.json','run_config.json'):
                shutil.copyfile(Path(tmp)/name,logs/name)
            print('Smoke passed. No test labels evaluated.',flush=True)
        if a.action=='smoke':
            return
    for i in todo:
        d=base/f'fold_{i}'
        free=shutil.disk_usage(runs).free/2**30
        suggested=(a.keep_steps+a.keep_epochs+3)*1.6
        if free<suggested:
            print(f'Warning: disk free {free:.1f} GiB. Budget up to {suggested:.1f} GiB per new fold.',flush=True)
        train(i,d,False)
        check_result(d,i)
        print("Verified",d/'test_results.json',flush=True)
    if all((base/f'fold_{i}'/'test_results.json').is_file() for i in range(1,6)):
        summary(base)


if __name__=='__main__':
    main()
