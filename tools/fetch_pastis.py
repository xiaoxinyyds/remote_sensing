"""Download the exact PASTIS-R AnySat release from lightyoo/Pastis-R.
Python 3.9+ without extra packages. Run again in the same directory to resume.
"""
import argparse, concurrent.futures, hashlib, json, os, re, shutil, time
from pathlib import Path
from urllib import request, error
BASE='https://www.modelscope.cn/datasets/lightyoo/Pastis-R/resolve/master/'
INDEX='PASTIS-R.parts.json'
CODE='PASTIS-R_AnySat_Base.tar.gz'
PINNED=[
 (INDEX,8512,'4d12f15e6d741321bf317312efd9e41a3225f056d2eaaac52fe69e6c4b17f816'),
 (CODE,466855,'aa21b472daafd772770aa813010b892539c2f2de4309bf291c0e23d11b9c4994'),
 (CODE+'.sha256',94,'ef5d176c6047a64575dbe342705fb0a5e82911c5a89b9fdbff0a5a2c40116ee5'),
 ('PASTIS-R-SOURCES.md',1937,'3d44b4c33aa007169c1bb772fc0263d32beaab1d9f544e23629ac57e526c1ab5')]
CHUNK=32*1024**2
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(2**20),b''):h.update(data)
    return h.hexdigest()
def fetch(root,entry):
    name,size,expected=entry
    dst=root/name
    tmp=root/(name+'.ms-partial')
    if dst.is_symlink() or tmp.is_symlink():raise ValueError('Symlink: '+name)
    if dst.exists():
        if dst.stat().st_size==size and digest(dst)==expected:
            print('OK existing',name,flush=True)
            return
        raise ValueError('Existing file differs. Preserved: '+str(dst))
    n=tmp.stat().st_size if tmp.exists() else 0
    if n>size:raise ValueError('Oversized partial: '+str(tmp))
    if shutil.disk_usage(root).free < size-n+64*1024**2: raise ValueError('Not enough free space: '+str(root))
    while n<size:
        end=min(n+CHUNK,size)-1
        h={'Accept-Encoding':'identity','User-Agent':'PASTIS-R-repro/1.0'}
        if n or end+1!=size:h['Range']=f'bytes={n}-{end}'
        req=request.Request(BASE+name,headers=h)
        with request.urlopen(req,timeout=100) as r:
            if not r.geturl().startswith('https://'):raise ValueError('Expected HTTPS')
            if r.status==206:
                if r.headers.get('Content-Range')!=f'bytes {n}-{end}/{size}':raise OSError('Bad range')
            elif r.status!=200 or n or end+1!=size:raise OSError('Server did not honor Range')
            with tmp.open('ab') as f:
                if f.tell()!=n:raise ValueError('Partial changed, run a single copy')
                while n<=end:
                    b=r.read(min(2**20,end+1-n))
                    if not b:raise OSError('Short response')
                    f.write(b);n+=len(b)
        print(name,'%.1f%%'%(100*n/size),flush=True)
    if digest(tmp)!=expected:
        recovery=root/(name+'.bad-'+str(time.time_ns()))
        tmp.rename(recovery)
        raise OSError('Checksum mismatch, kept as '+recovery.name)
    if dst.exists():raise ValueError('Destination exists, run a single copy')
    tmp.rename(dst)
    print('OK SHA256',name,flush=True)
def download(root,entries,workers,rounds):
    pending=list(entries)
    for k in range(rounds):
        again=[]
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            tasks={pool.submit(fetch,root,e):e for e in pending}
            for future in concurrent.futures.as_completed(tasks):
                entry=tasks[future]
                try:future.result()
                except (OSError,error.URLError,TimeoutError) as ex:
                    if isinstance(ex,OSError) and ex.errno in (13,28):raise
                    print('Pending',entry[0],getattr(ex,'code',type(ex).__name__),flush=True)
                    again.append(entry)
        if not again:return
        pending=again
        if k+1<rounds:time.sleep(min(120,5*2**min(k,5)))
    raise SystemExit('Unavailable: '+', '.join(p[0] for p in pending)+'. Run the same command to resume.')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',nargs='?',default='Pastis-R')
    p.add_argument('--workers',type=int,choices=[1,2,3,4],default=2)
    p.add_argument('--rounds',type=int,default=12,help='retry rounds, including the initial pass')
    p.add_argument('--code-only',action='store_true')
    a=p.parse_args()
    if a.rounds<1:p.error('rounds must be positive')
    root=Path(a.folder).expanduser().resolve()
    root.mkdir(parents=True,exist_ok=True)
    download(root,PINNED,a.workers,a.rounds)
    if a.code_only:return
    parts=json.loads((root/INDEX).read_bytes())['parts']
    if len(parts)!=56 or sum(e[1] for e in parts)!=52442481956:raise ValueError('Wrong manifest')
    for i,(name,size,sha) in enumerate(parts,1):
        if name!=f'PASTIS-R_AnySat.tar.zst.part{i:03}' or not re.fullmatch('[a-f0-9]{64}',sha):raise ValueError('Unexpected part')
    download(root,parts,a.workers,a.rounds)
    print('All 56 volumes + package verified. In',root,'run: tar -xzf',CODE,'&& cd anysat_server && bash start.sh')
if __name__=='__main__':main()
