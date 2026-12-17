"""Short PASTIS-R device-only throughput check. No checkpoint or formal result."""
import argparse
import json
from pathlib import Path
import statistics
import time
import torch

import train_v2
from oatf.nextstage.data import build_loader


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data-root",required=True,type=Path)
    cli.add_argument("--method",required=True,choices=("rsff","anysat"))
    cli.add_argument("--batch-size",type=int,default=4)
    cli.add_argument("--row-chunk",type=int,choices=(4,8,16),default=16)
    cli.add_argument("--batches",type=int,default=3,help="Timed batches per phase, after warm-up")
    cli.add_argument("--memory-fraction",type=float,help="Independent probe only. Default uses the training reserve.")
    a=cli.parse_args()
    if a.batch_size<1 or a.batches<1:
        cli.error("Expected positive batches")
    if not torch.cuda.is_available():
        cli.error("No CUDA GPU")
    torch.set_num_threads(3)
    torch.manual_seed(1)
    if a.memory_fraction is None:
        train_v2.install_budget_guard()
    else:
        if not 0 < a.memory_fraction <= 1:
            cli.error("Invalid memory fraction")
        available,total=torch.cuda.mem_get_info()
        fraction=min(a.memory_fraction,(available-1500*2**20)/total)
        if fraction<=0:
            cli.error("Insufficient free GPU memory")
        torch.cuda.set_per_process_memory_fraction(fraction)
    cfg=json.loads((train_v2.ROOT/"configs"/(a.method+".json")).read_bytes())
    cfg["training"]["batch_size"]=a.batch_size
    if a.method=="anysat":
        cfg["model"]["row_chunk"]=a.row_chunk
        from v2_models.anysat import build_model
    else:
        from v2_models.rsff import build_model
    loader=build_loader(cfg,a.data_root,1,"train",num_workers=0)
    if len(loader)<=2*(a.batches+1):
        cli.error("Probe would exhaust the training loader")
    model=build_model(cfg).cuda()
    opt=torch.optim.Adam(model.parameters(),lr=1e-5)
    scaler=torch.amp.GradScaler("cuda",init_scale=128.)
    observations={}
    it=iter(loader)
    for training,phase in ((True,"train"),(False,"eval")):
        model.train(training)
        observations[phase]=[]
        for step in range(a.batches+1):
            b={k:v.cuda() if torch.is_tensor(v) else v for k,v in next(it).items()}
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            start=time.perf_counter()
            with torch.autocast("cuda"),torch.set_grad_enabled(training):
                out=model(b)["logits"]
                loss=torch.nn.functional.cross_entropy(out,b["label"],ignore_index=-100)
            if training:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            torch.cuda.synchronize()
            dt=time.perf_counter()-start
            print(phase,step,round(dt,3),flush=True)
            if step:
                observations[phase].append(dt)
            del out,b,loss
    if not opt.state:
        raise RuntimeError("No optimizer update")
    avg={k:statistics.mean(times) for k,times in observations.items()}
    val=build_loader(cfg,a.data_root,1,"val",num_workers=0)
    minutes=(avg["train"]*len(loader)+avg["eval"]*len(val))/60
    print(json.dumps(dict(formal_result=False,method=a.method,model=cfg["model"],
        batch=a.batch_size,gpu=torch.cuda.get_device_name(0),
        peak_MiB=round(torch.cuda.max_memory_allocated()/2**20),
        seconds=observations,fold1_minutes_per_epoch=round(minutes,2)),indent=2))


if __name__=="__main__":
    main()
