"""Run and verify one resumable transfer without depending on the PC session."""
from datetime import datetime,timezone
import fcntl
import json
import shlex
import subprocess
from pathlib import Path
import time

home=Path(__file__).resolve().parent
src=Path('/root/autodl-tmp/remote_sensing/datasets/PASTIS-R')
target='ecs-user@47.117.0.107'
ssh=['/usr/bin/ssh','-i',str(home/'transfer_key'),'-o','IdentitiesOnly=yes','-o','BatchMode=yes',
     '-o','StrictHostKeyChecking=yes','-o','HostKeyAlgorithms=ssh-ed25519',
     '-o','UserKnownHostsFile='+str(home/'destination_known_hosts'),'-o','ConnectTimeout=10',
     '-o','ServerAliveInterval=25','-o','ServerAliveCountMax=4']
argv=['/usr/bin/nice','-n','12','/usr/bin/ionice','-c2','-n7','/usr/bin/rsync',
      '-a','--no-owner','--no-group','--partial-dir=.rsync-partial','--info=progress2','--stats',
      '--bwlimit=10240','--timeout=120','--compress','--compress-choice=zstd','--compress-level=1',
      '-e',shlex.join(ssh)]
paths=[str(src/p) for p in ('metadata.geojson','DATA_S1A','DATA_S1D','DATA_S2','ANNOTATIONS')]
destination=target+':./'


def state(phase,**details):
    doc={'phase':phase,'updated_at_utc':datetime.now(timezone.utc).isoformat(),**details}
    t=home/'state.tmp'
    t.write_text(json.dumps(doc,indent=2)+'\n',encoding='utf-8')
    t.replace(home/'state.json')


def run():
    with (home/'send.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        started=datetime.now(timezone.utc).isoformat()
        manifest=json.loads((home/'source_manifest.json').read_text())
        state('checking',started_at_utc=started,total_bytes=manifest['source_bytes'])
        with (home/'transfer.log').open('ab',buffering=0) as log:
            probe=subprocess.run([*argv,'--dry-run',str(src/'metadata.geojson'),destination],stdout=log,stderr=log)
            if probe.returncode!=0:
                state('failed',stage='ssh_rsync_dry_run',exit_code=probe.returncode)
                return
            for attempt in range(1,5):
                state('copying',attempt=attempt,started_at_utc=started,total_bytes=manifest['source_bytes'])
                copy=subprocess.run([*argv,*paths,destination],stdout=log,stderr=log)
                if copy.returncode==0:
                    break
                if copy.returncode not in (10,12,23,30,35,255) or attempt==4:
                    state('failed',stage='rsync',attempt=attempt,exit_code=copy.returncode)
                    return
                state('retry_pending',attempt=attempt,exit_code=copy.returncode,started_at_utc=started)
                time.sleep(30*attempt)
        state('verifying',started_at_utc=started,total_bytes=manifest['source_bytes'])
        with (home/'transfer.log').open('ab',buffering=0) as log:
            receipt=subprocess.run([*ssh,target,'verify-pastis'],stdout=subprocess.PIPE,stderr=log,timeout=300)
            if receipt.returncode!=0:
                state('failed',stage='destination_verification',exit_code=receipt.returncode)
                return
            report=json.loads(receipt.stdout)
            assert report['status']=='verified' and report['bytes']==manifest['source_bytes']
            log.write(receipt.stdout)
        (home/'transfer_key').unlink()
        state('verified',started_at_utc=started,verification=report)


if __name__=='__main__':
    try:
        run()
    except Exception as exc:
        state('failed',stage=type(exc).__name__,detail=str(exc)[:450])
        raise
