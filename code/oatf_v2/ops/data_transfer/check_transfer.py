from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from transfer_access import destination, origin, pyexec, PY, WORK

origin_remote=r'''
from pathlib import Path
import json,re,time
p=Path('/root/autodl-tmp/pastis_aliyun_transfer_20261130')
state=json.loads((p/'state.json').read_text()) if (p/'state.json').exists() else {}
found=None; tail=[]
log=p/'transfer.log'
if log.exists():
    with log.open('rb') as file:
        file.seek(max(0,log.stat().st_size-12000))
        tail=file.read().decode(errors='replace').splitlines()
    for line in reversed(tail):
        m=re.search(r'^\s*([\d,]+)\s+(\d+)%\s+(\d+(?:\.\d+)?)\s*([kMG]?)B/s\s+([0-9:]+)',line)
        if m:
            found={'bytes':int(m[1].replace(',','')),'pct':int(m[2]),'rate':float(m[3]),'unit':m[4]+'B/s','time_field':m[5],'raw':line.strip()}
            break
pid=int((p/'supervisor.pid').read_text())
proc=Path(f'/proc/{pid}')
running=(proc/'cmdline').exists() and 'send_transfer.py' in (proc/'cmdline').read_text(errors='replace')
print(json.dumps({'state':state,'supervisor_running':running,'progress':found,'log_tail':tail[-4:]}))
'''
target_remote=r'''
from pathlib import Path
import json, os, subprocess
root=Path('/data/PASTIS-R')
p=Path.home()/'.pastis_transfer_20261130'
uuid=subprocess.check_output(['findmnt','-n','-M','/data','-o','UUID'],text=True).strip()
space=os.statvfs(root)
receipt=p/'verified.json'
print(json.dumps({'disk_uuid':uuid,'available_bytes':space.f_bavail*space.f_frsize,
                  'used_bytes':(space.f_blocks-space.f_bfree)*space.f_frsize,
                  'verified':json.loads(receipt.read_text()) if receipt.exists() else None}))
'''
def source_status():
    with origin('west_b') as c:
        return pyexec(c,PY,origin_remote)

def target_status():
    c,_=destination()
    with c:
        return pyexec(c,'/usr/bin/python3',target_remote)

with ThreadPoolExecutor(2) as pool:
    left=pool.submit(source_status)
    right=pool.submit(target_status)
    status={'observed_at_utc':datetime.now(timezone.utc).isoformat(),'source':left.result(),'destination':right.result()}
(WORK/'outputs'/'transfer_status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')
if status['destination']['verified']:
    (WORK/'outputs'/'upload_verified.json').write_text(json.dumps(status['destination']['verified'],indent=2)+'\n',encoding='utf-8')
print(json.dumps(status),flush=True)
