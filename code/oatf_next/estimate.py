"""Recompute a planning scenario from archived throughput observations."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT/"evidence/timings.json").read_bytes())
MODELS = ["v21","utae_segmask","maestro","rsff","anysat"]


def estimate(*, public_train=1896, public_val=237, repeats=1, local_anysat=False, limit=70):
    history = DATA["historical"]["pastis_anysat_base"]
    splits = history["fold_train_val_test_counts"]
    for d, source, size, n in (("ghana","ghana_64",(2260,298),1),
                               ("sickle","sickle_synthetic_32",(public_train,public_val),repeats)):
        for model in MODELS:
            data=DATA[source][model]
            sec=size[0]/data["train_samples_per_second"]+size[1]/data["eval_samples_per_second"]
            yield d,model,n,sec/60,n*sec*25/3600,n*sec*60/3600
    for model in ("rsff","anysat"):
        if model=="anysat" and not local_anysat:
            bsz=history["batch"]
            train=history["snapshot_train_seconds"]/history["snapshot_train_batches"]
            val=history["seconds_per_validation_batch"]
        else:
            key="pastis_rsff_128_b1" if model=="rsff" else "pastis_anysat_base_128_b1_row4"
            bsz=DATA[key]["bs"]
            train,val=(mean(DATA[key]["times"][k]) for k in ("True","False"))
        sec=sum(math.ceil(t/bsz)*train+math.ceil(v/bsz)*val for t,v,_ in splits)
        yield "pastis",model,len(splits),sec/len(splits)/60,sec*40/3600,sec*limit/3600


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sickle-train",type=int,default=1896)
    cli.add_argument("--sickle-val",type=int,default=237)
    cli.add_argument("--sickle-repeats",type=int,choices=[1,5],default=1)
    cli.add_argument("--pastis-high",type=int,choices=range(40,101),metavar="40..100",default=70)
    cli.add_argument("--local-anysat",action="store_true",help="Use laptop B1 row_chunk=4 in place of the historical B4 PASTIS-R estimate")
    a=cli.parse_args()
    if min(a.sickle_train,a.sickle_val)<=0:
        cli.error("Expected positive sample counts")
    rows=list(estimate(public_train=a.sickle_train,public_val=a.sickle_val,repeats=a.sickle_repeats,
                       local_anysat=a.local_anysat,limit=a.pastis_high))
    print("Planning assumptions only. See README for the different GPUs and batch sizes.")
    print("dataset  model         jobs   min/epoch   group hours")
    for d,m,n,minutes,low,high in rows:
        print(f"{d:8} {m:14} {n:3}  {minutes:10.2f}    {low:.2f} - {high:.2f}")
    low,high=sum(r[-2] for r in rows),sum(r[-1] for r in rows)
    print(f"Total {sum(r[2] for r in rows)} jobs   {low:.1f} - {high:.1f} hours   {low/24:.1f} - {high/24:.1f} days")


if __name__=="__main__":
    main()
