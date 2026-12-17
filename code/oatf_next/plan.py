"""Preview or execute the remaining experiments. The default performs no training."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
METHODS = ("v21", "utae_segmask", "maestro", "rsff", "anysat")
ORDER = [("ghana", "v21"), ("pastis", "rsff"), ("pastis", "anysat"),
         *(("ghana", m) for m in METHODS[1:]), *(("sickle", m) for m in METHODS)]


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--dataset", choices=["pastis", "ghana", "sickle"])
    p.add_argument("--method", choices=METHODS)
    p.add_argument("--folds", type=int, nargs="+", choices=range(1, 6), default=list(range(1, 6)),
                   help="PASTIS-R only")
    p.add_argument("--sickle-seeds", type=int, nargs="+", default=[1])
    for dataset in ("ghana","pastis","sickle"):
        p.add_argument(f"--{dataset}-root", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    p.add_argument("--batch-size", type=int, help="Override Ghana/SICKLE batch size only")
    p.add_argument("--fp32", action="store_true", help="Ghana/SICKLE only")
    p.add_argument("--smoke", action="store_true", help="Run short checks under _smoke with the first selected fold/seed")
    p.add_argument("--execute", action="store_true", help="Explicitly execute the queue sequentially")
    p.add_argument("--json", type=Path, help="Also write the queue to this path")
    a = p.parse_args(argv)
    if len(set(a.folds))!=len(a.folds) or len(set(a.sickle_seeds))!=len(a.sickle_seeds):
        p.error("Folds and seeds must not be repeated")
    if any(x < 0 or x>=2**32 for x in a.sickle_seeds) or a.workers<0 or (a.batch_size is not None and a.batch_size<1):
        p.error("Check the seed, workers and batch size")
    if a.dataset=="pastis" and (a.batch_size or a.fp32):
        p.error("PASTIS-R batch size and precision are frozen in its configs")
    if not list(jobs(a)):
        p.error("This dataset/method is already frozen or outside the comparison")
    return a


def jobs(a):
    for dataset, method in ORDER:
        if (a.dataset and a.dataset!=dataset) or (a.method and a.method!=method):
            continue
        indices = a.folds if dataset=="pastis" else a.sickle_seeds if dataset=="sickle" else [1]
        for index in (indices[:1] if a.smoke else indices):
            tag = ("fold_" if dataset=="pastis" else "seed_")+str(index)
            yield dataset, method, tag


def command(a, job):
    dataset, method, tag = job
    number = tag.split("_")[1]
    out = a.runs.resolve()
    run = (out/"_smoke" if a.smoke else out)/dataset/method/tag
    data = getattr(a, dataset+"_root")
    if data is None or not data.is_dir():
        raise FileNotFoundError(f"Set --{dataset}-root to an existing data directory")
    base = [sys.executable, "-B", "-u"]
    common = ["--device",a.device,"--data-root",str(data.resolve()),"--run-dir",str(run)]
    if dataset=="pastis":
        args = base+["train_v2.py","--config",f"configs/{method}.json","--fold",number,
                     "--num-workers",str(a.workers),"--resume","auto"]+common
        if a.smoke:
            args += ["--epochs","1","--max-train-batches","4","--max-val-batches","2"]
        else:
            args += ["--test-after-training"]
        return ROOT/"pastis", args
    args = base+["train.py","--dataset",dataset,"--method",method,"--seed",number,
                 "--batch-size",str(a.batch_size or 4),"--workers",str(a.workers),"--resume"]+common
    if a.smoke:
        args += ["--smoke"]
    if a.fp32:
        args += ["--fp32"]
    return ROOT,args


def main():
    a = parse()
    queue = list(jobs(a))
    print(f"{len(queue)} {'smoke checks' if a.smoke else 'training runs'}",flush=True)
    for index, job in enumerate(queue,1):
        print(f"{index:02d}  {'/'.join(job)}")
    if a.json:
        a.json.parent.mkdir(parents=True,exist_ok=True)
        a.json.write_text(json.dumps(dict(smoke=a.smoke,count=len(queue),
            jobs=[dict(dataset=d,method=m,run=tag) for d,m,tag in queue]),indent=2)+"\n",encoding="utf-8")
    if not a.execute:
        print("Preview only. Pass --execute and the data roots to start.")
        return
    commands = [command(a,job) for job in queue]
    for i,(cwd,argv) in enumerate(commands):
        print(f"[{i+1}/{len(queue)}] {'/'.join(queue[i])}",flush=True)
        subprocess.run(argv,cwd=cwd,check=True)


if __name__=="__main__":
    main()
