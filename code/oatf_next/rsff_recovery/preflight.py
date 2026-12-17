"""Read-only CPU preflight for the existing Ghana data and the migrated state."""
import json,sys,os
from pathlib import Path
from prepare import root,check,train,torch,load_state
from ghana_baseline.state import EpochSampler
p=Path(sys.argv[1]); data=Path(sys.argv[2])
receipt=json.loads((p/'migration.json').read_bytes())
check(train.sha(p/'last.pt')==receipt['new_sha256']['last.pt'],'Migrated state has changed')
s=load_state(p/'last.pt')
cfg=s['config']
check(cfg==json.loads((p/'config.json').read_bytes()),'Config mismatch')
check(cfg['code_sha256']==train.model_fingerprint()==json.loads((root/'lineage.json').read_bytes())['fixed'],'Code mismatch')
check(cfg['precision_policy']=='fp32_qk_topk_softmax_v1','Precision policy mismatch')
sets,spec,collate,ids,stats=train.get_data('ghana',data)
check(spec==cfg['protocol'] and ids==json.loads((p/'split_ids.json').read_bytes()) and stats==json.loads((p/'train_stats.json').read_bytes()),'Protocol mismatch')
m=train.build('rsff',spec['channels'],spec['classes'],spec['window'],spec['side'],chunk=cfg['chunk'])
m.load_state_dict(s['model'],strict=True)
opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
opt.load_state_dict(s['optimizer'])
sched.load_state_dict(s['scheduler'])
check(s['rng']['cuda'] is not None and 'scale' in s['scaler'],'Missing GPU state')
sampler=EpochSampler(sets['train'],cfg['seed'])
sampler.set_epoch(s['epochs_done']+1,s['cursor'].get('samples',0))
next_ids=[ids['train'][i] for i in list(sampler)[:4]]
print('CPU preflight OK',cfg['code_sha256'],s['epochs_done'],s['cursor'],len(opt.state),sched.last_epoch,'next',next_ids,flush=True)
