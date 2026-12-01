from pathlib import Path
import base64,json,shlex,sys
p=Path('D:/Codex/workspaces/pastis_aliyun_transfer_20261130')
sys.path.insert(0,str(p))
from transfer_access import destination,origin,execute,pyexec,DEST_IP,PY
serial=json.loads((p/'outputs/destination_disk.json').read_text())
uuid=serial['uuid']
key=(p/'transfer_key.pub').read_text().strip()
assert key.startswith('ssh-ed25519 ') and key.endswith(' pastis-autodl-transfer-20261130')
manifest=json.loads((p/'source_manifest.json').read_text())
assert serial['free_bytes']>=manifest['source_bytes']+5*1024**3
c,name=destination()
with c:
    hostkey=c.get_transport().get_remote_server_key()
    assert name=='ecs-user' and hostkey.get_name()=='ssh-ed25519'
    fingerprint=hostkey.fingerprint
    remote_c=execute(c,'printf "%s" "$HOME"')
    assert remote_c['rc']==0 and remote_c['out']=='/home/ecs-user'
    folder='/home/ecs-user/.pastis_transfer_20261130'
    before=execute(c,'umask 077 && mkdir -p "$HOME/.ssh" '+shlex.quote(folder)+' && test ! -L "$HOME/.ssh/authorized_keys" && chmod 700 "$HOME/.ssh" '+shlex.quote(folder))
    assert before['rc']==0, before
    with c.open_sftp() as sftp:
        for filename in ('verify_destination.py','source_manifest.json','transfer_key.pub'):
            sftp.put(str(p/filename),folder+'/'+filename)
            sftp.chmod(folder+'/'+filename,0o600)
        with sftp.open(folder+'/disk_uuid','w') as f:
            f.write(uuid+'\n')
        guard=f"""#!/bin/sh
set -eu
actual=$(/usr/bin/findmnt -n -M /data -o UUID)
test "$actual" = {shlex.quote(uuid)}
case "$SSH_ORIGINAL_COMMAND" in
    verify-pastis) exec /usr/bin/python3 -B {folder}/verify_destination.py ;;
    *) exec /usr/bin/rrsync -wo -no-del /data/PASTIS-R ;;
esac
"""
        with sftp.open(folder+'/receiver','w') as f:
            f.write(guard)
        sftp.chmod(folder+'/receiver',0o700)
    auth=pyexec(c,'/usr/bin/python3',f"""
from pathlib import Path
import json
p=Path.home()/'.ssh/authorized_keys'
line={('restrict,command="'+folder+'/receiver" '+key)!r}
content=p.read_text() if p.is_file() else ''
if not any(x.endswith(' '+{key!r}) for x in content.splitlines()):
    with p.open('a',encoding='utf-8') as f:
        f.write(('\\n' if content and not content.endswith('\\n') else '')+line+'\\n')
    p.chmod(0o600)
print(json.dumps({{'restricted_key_active':True}}))
""")
    assert auth['restricted_key_active']
with origin('west_b') as s:
    folder='/root/autodl-tmp/pastis_aliyun_transfer_20261130'
    with s.open_sftp() as sf:
        sf.put(str(p/'send_transfer.py'),folder+'/send_transfer.py')
        with sf.open(folder+'/destination_known_hosts','w') as f:
            f.write(f'{DEST_IP} {hostkey.get_name()} {hostkey.get_base64()}\n')
        sf.chmod(folder+'/destination_known_hosts',0o600)
    info=pyexec(s,PY,f"""
from pathlib import Path
import subprocess,sys,json
p=Path({folder!r})
with (p/'supervisor.log').open('xb') as log:
    child=subprocess.Popen([sys.executable,'-B','-u',str(p/'send_transfer.py')],cwd=p,
        stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
(p/'supervisor.pid').write_text(str(child.pid))
print(json.dumps({{'started_pid':child.pid,'source':'west_b'}}))
""")
print(json.dumps({**info,'host_fingerprint':fingerprint,'target_mount':'/data/PASTIS-R','total_bytes':manifest['source_bytes']}))
