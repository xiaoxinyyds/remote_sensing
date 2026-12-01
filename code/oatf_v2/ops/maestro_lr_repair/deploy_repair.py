from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shlex
import sys

import paramiko

WORK = Path('D:/Codex/workspaces/oatf_maestro_lr_fix_20261130')
DEPLOY = Path('D:/Codex/workspaces/oatf_v2_deploy_20261129')
ROOT = '/root/autodl-tmp/oatf_v2_pastis_r_20261129'
SHARED = '/autodl-fs/data/oatf_v2_pastis_r_20261129'
DATA = '/root/autodl-tmp/remote_sensing/datasets/PASTIS-R'
PY = '/root/autodl-tmp/remote_sensing/code/oatf-m2-m3/.venv/bin/python'
REMOTE = ROOT+'/maestro_lr_repair_20261130'
HOSTS = {'west_e': ('connect.weste.seetacloud.com',29970),'west_b': ('connect.westb.seetacloud.com',10477)}


def connect(name):
    doc=(DEPLOY/'outputs/HANDOFF.md').read_text(encoding='utf-8')
    secret=re.search(r'\|\s*\x60'+name+r'\x60\s*\|\s*\x60ssh [^\x60]+\x60\s*\|\s*\x60([^\x60]+)\x60',doc).group(1)
    client=paramiko.SSHClient()
    client.load_host_keys(str(DEPLOY/'known_hosts'))
    host,port=HOSTS[name]
    client.connect(host,port=port,username='root',password=secret,allow_agent=False,look_for_keys=False,timeout=12,auth_timeout=12,banner_timeout=12)
    return client


def run(client,code,timeout=14):
    _,out,err=client.exec_command(PY+' -B -u -c '+shlex.quote(code),timeout=timeout)
    content=out.read().decode('utf-8')
    rc=out.channel.recv_exit_status()
    if rc:
        raise RuntimeError(err.read().decode('utf-8')[-900:])
    return json.loads(content)


def stage(name):
    with connect(name) as client:
        with client.open_sftp() as sftp:
            try:
                sftp.mkdir(REMOTE,mode=0o700)
            except OSError:
                sftp.stat(REMOTE)
            for local,remote in [('current/maestro_lr1e4.json','current.next'),
                                 ('legacy/maestro_lr1e4.json','legacy.next'),
                                 ('repair_maestro_lr.py','repair_maestro_lr.py'),('reload_queue_at_epoch.py','reload_queue_at_epoch.py'),('linux_pidfd.py','linux_pidfd.py')]:
                sftp.put(str(WORK/local),REMOTE+'/'+remote)
        info=run(client,f"""
from pathlib import Path
import copy,json,os
r=Path({ROOT!r})
s=Path({REMOTE!r})
for tree,key in [("project","legacy"),("project_earlystop","current")]:
    p=r/tree/"configs"
    current=json.loads((p/"maestro.json").read_text())
    updated=copy.deepcopy(current)
    assert updated["training"]["lr"] == .001
    updated["experiment"]="v2_pastis_maestro_lr1e4"
    updated["training"]["lr"] = .0001
    candidate=s/f"{{key}}.next"
    assert json.loads(candidate.read_text()) == updated, 'Candidate changed more than approved'
    target=p/"maestro_lr1e4.json"
    if target.exists():
        assert target.read_bytes() == candidate.read_bytes(), 'Candidate target already differs'
    else:
        os.replace(candidate,target)
print(json.dumps({{"configs_verified": True}}))
""")
    print(json.dumps({'host':name,**info}),flush=True)


def start(name, script, logfile):
    with connect(name) as client:
        result=run(client,f"""
from pathlib import Path
import json,subprocess,sys
r=Path({ROOT!r})
s=Path({REMOTE!r})
logfile=s/{logfile!r}
with logfile.open('xb') as log:
    child=subprocess.Popen([sys.executable,'-B','-u',str(s/{script!r}),'--root',str(r),
                              '--shared',{SHARED!r},'--data-root',{DATA!r}],
                             cwd=r,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
print(json.dumps({{"started_pid":child.pid,"log":logfile.name}}))
""")
    print(json.dumps({'host':name,**result}),flush=True)


def observe(name):
    with connect(name) as client:
        result=run(client,f"""
import datetime,json
from pathlib import Path
root=Path({ROOT!r})
shared=Path({SHARED!r})
notes=Path({REMOTE!r})
def read(path,default=None): return json.loads(path.read_text()) if path.is_file() else default
q=read(root/'queue_state.json',{{}})
r=read(notes/'repair_state.json',{{}})
cue=q.get('current') or {{}}
p=read(root/'runs'/cue['model']/f"fold_{{cue['fold']}}"/'progress.json',{{}}) if cue else {{}}
sm=read(notes/'fold_2_native_preflight'/'progress.json',{{}})
state={{"time":datetime.datetime.now(datetime.timezone.utc).isoformat(),"queue_status":q.get("status"),
       "queue_pid":q.get("pid"),'job':cue.get("id"),"new_plan_loaded":any(x['model']=='maestro_lr1e4' for x in q.get('jobs',[])),
       'repair':r, 'readiness':read(shared/'adapters/maestro_lr1e4.json',{{}}).get('status'),
       'progress':{{k:p.get(k) for k in ('phase','epoch','batch','total_batches','best_val_score','best_epoch')}},
       'preflight':{{k:sm.get(k) for k in ('phase','epoch','batch','total_batches','best_val_score','best_epoch')}},
       'completion_receipts':sorted(x.name for x in (shared/'completed_fold_1').glob('*'))}}
for n in ('repair.log','repair_retry.log','repair_recovery.log','west_e_reload.log'):
    f=notes/n
    if f.is_file():
        state[n]=f.read_text().splitlines()[-4:]
print(json.dumps(state))
""")
        (WORK/'outputs'/(name+'_repair_status.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps({'host':name,**result}),flush=True)


if __name__=='__main__':
    command=sys.argv[1]
    if command=='deploy':
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(stage,HOSTS))
        start('west_b','repair_maestro_lr.py','repair_recovery.log')
    elif command=='reload_e':
        start('west_e','reload_queue_at_epoch.py','west_e_reload.log')
    elif command=='status':
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(observe,HOSTS))
    else:
        raise SystemExit('Use deploy, reload_e or status')
