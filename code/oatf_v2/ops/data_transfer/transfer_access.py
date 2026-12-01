"""Read the destination and authorized AutoDL source nodes for a data transfer."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shlex

import paramiko

WORK=Path('D:/Codex/workspaces/pastis_aliyun_transfer_20261130')
DEPLOY=Path('D:/Codex/workspaces/oatf_v2_deploy_20261129')
DEST_IP='47.117.0.107'
DEST_KEY=Path('E:/remote_sensing/_pastis-transfer-shanghai.pem')
KNOWN=WORK/'known_hosts'
HOSTS={'west_e':('connect.weste.seetacloud.com',29970),'west_b':('connect.westb.seetacloud.com',10477)}
DATA='/root/autodl-tmp/remote_sensing/datasets/PASTIS-R'
R='/root/autodl-tmp/oatf_v2_pastis_r_20261129'
PY='/root/autodl-tmp/remote_sensing/code/oatf-m2-m3/.venv/bin/python'


def destination():
    KNOWN.touch(exist_ok=True)
    key=paramiko.RSAKey.from_private_key_file(str(DEST_KEY))
    for name in ('ecs-user','root'):
        with_client=paramiko.SSHClient()
        with_client.load_host_keys(str(KNOWN))
        with_client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            with_client.connect(DEST_IP,username=name,pkey=key,look_for_keys=False,allow_agent=False,
                                timeout=8,banner_timeout=10,auth_timeout=10)
            return with_client,name
        except paramiko.AuthenticationException:
            with_client.close()
        except Exception:
            with_client.close()
            raise
    raise RuntimeError('The local PEM did not authenticate as ecs-user or root.')


def origin(name):
    note=(DEPLOY/'outputs'/'HANDOFF.md').read_text(encoding='utf-8')
    secret=re.search(r'\|\s*\x60'+name+r'\x60\s*\|\s*\x60ssh [^\x60]+\x60\s*\|\s*\x60([^\x60]+)\x60',note).group(1)
    host,port=HOSTS[name]
    client=paramiko.SSHClient()
    client.load_host_keys(str(DEPLOY/'known_hosts'))
    client.connect(host,port=port,username='root',password=secret,look_for_keys=False,allow_agent=False,
                   timeout=8,banner_timeout=12,auth_timeout=12)
    return client


def execute(client,cmd,timeout=20):
    _,stdout,stderr=client.exec_command(cmd,timeout=timeout)
    out=stdout.read().decode('utf-8')
    error=stderr.read().decode('utf-8')
    return {'out':out,'error':error,'rc':stdout.channel.recv_exit_status()}


def pyexec(client,python,code,timeout=20):
    result=execute(client,python+' -B -u -c '+shlex.quote(code),timeout)
    if result['rc']:
        raise RuntimeError(result['error'][-1200:] or result['out'][-1200:])
    return json.loads(result['out'])


def check_destination():
    client,name=destination()
    with client:
        result=execute(client,"id; uname -m; command -v rsync; command -v sudo; sudo -n true; echo sudo-status=$?; lsblk -bJ -e7 -o NAME,PATH,MODEL,SERIAL,PKNAME,TYPE,SIZE,FSTYPE,PTTYPE,UUID,MOUNTPOINTS; findmnt -n -o SOURCE,FSTYPE /; df -hT; swapon --show")
        result.update(login=name,host_key_type=client.get_transport().get_remote_server_key().get_name())
    return {'role':'destination',**result}


def check_origin(name):
    with origin(name) as client:
        result=pyexec(client,PY,f"""
from pathlib import Path
import hashlib,json,shutil,socket,time
d=Path({DATA!r})
r=Path({R!r})
meta=d/'metadata.geojson'
queue=json.loads((r/'queue_state.json').read_text())
job=queue.get('current') or {{}}
prog=json.loads((r/'runs'/job['model']/f"fold_{{job['fold']}}"/'progress.json').read_text()) if job else {{}}
dirs={{key:{{"count":len(list((d/key).glob('*.npy'))), "bytes":sum(f.stat().st_size for f in (d/key).glob('*.npy'))}}
      for key in ('DATA_S2','DATA_S1A','DATA_S1D','ANNOTATIONS')}}
try:
    with socket.create_connection(({DEST_IP!r},22),timeout=5) as s:
        route={{"reachable":True,"local_ip":s.getsockname()[0],"banner":s.recv(100).decode(errors='replace').strip()}}
except OSError as exc:
    route={{"reachable":False,"reason":type(exc).__name__}}
print(json.dumps({{"source":{name!r},"metadata":hashlib.sha256(meta.read_bytes()).hexdigest(),"directories":dirs,
 "tools":{{x:shutil.which(x) for x in ('rsync','ssh','ssh-keygen','ionice','nice')}},'route':route,
 "job":job.get('id'),"phase":prog.get('phase'),"epoch":prog.get('epoch'),"batch":prog.get('batch')}}))
""",25)
    return result


if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        requests=[pool.submit(check_destination),*(pool.submit(check_origin,x) for x in HOSTS)]
        for request in requests:
            try:
                print(json.dumps(request.result()),flush=True)
            except Exception as exc:
                print(json.dumps({'error':type(exc).__name__,'detail':str(exc)[:300]}),flush=True)
