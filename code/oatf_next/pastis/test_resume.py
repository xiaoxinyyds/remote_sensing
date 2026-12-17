"""CPU self-test of the production training loop, using a tiny stochastic model."""
from pathlib import Path
import argparse
import sys
import json
import tempfile
import torch
import train_v2
from oatf.nextstage import runner
from oatf.training.checkpoint import load_checkpoint


class Meta:
    sha256 = "0"*64
    fingerprint = "1"*64
    def folds_for(self, fold, split):
        return split
    def ids_for_folds(self, split):
        return list(range(13 if split == "train" else 4))


class Samples(torch.utils.data.Dataset):
    def __init__(self, split):
        self.protocol = self.metadata = Meta()
        self.patch_ids = self.metadata.ids_for_folds(split)
    def __len__(self):
        return len(self.patch_ids)
    def __getitem__(self, i):
        return dict(patch_id=i, x=torch.ones(1, 3, 3)*(i+1)/13,
                    label=torch.full((3, 3), i % 4, dtype=torch.long))


class Net(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Dropout(0.25), torch.nn.Conv2d(1,19,1))
    def forward(self, batch):
        return self.net(batch["x"])


def loader(config, root, fold, split, *, num_workers, **kwargs):
    return torch.utils.data.DataLoader(Samples(split), batch_size=4, shuffle=split=="train",
        generator=torch.Generator().manual_seed(1),num_workers=num_workers)


def exercise(parent, workers):
    def execute(name, stop_at=None):
        path=parent/name
        args = runner.build_parser().parse_args(["--config",str(train_v2.ROOT/"configs/anysat.json"),
            "--data-root",str(parent), "--run-dir",str(path),"--device","cpu",
            "--epochs","2","--num-workers",str(workers),"--resume","auto",
            "--step-save","1","--keep-steps","2","--keep-epochs","1"])
        def stop():
            return stop_at is not None and (path/stop_at).exists()
        result=runner.run_training(args, model_factory=Net, loader_factory=loader, stop_requested=stop)
        assert result['status']==('stopped' if stop_at else 'trained'), result
        return load_checkpoint(path/'last.pt')
    ref=execute('uninterrupted')
    for name, interrupt in [('middle','ckpt_step_0001_000001.pt'),('before_val','ckpt_step_0001_000004.pt'),
                            ('later','ckpt_step_0002_000001.pt')]:
        part=execute(name, interrupt)
        assert part['cursor']['batch'] in (2,4)
        final=execute(name)
        assert final['global_step']==ref['global_step']==8
        for k,v in ref['model_state'].items():
            assert torch.equal(v,final['model_state'][k]), k
        for original,resumed in zip(ref['history'],final['history']):
            for k in ('patch_ids','loss','optimizer_steps','confusion_matrix'):
                assert original['train'][k]==resumed['train'][k],k
            assert original['validation_score']==resumed['validation_score']
        assert len(list((parent/name).glob('ckpt_epoch_*.pt')))==1
        assert len(list((parent/name).glob('ckpt_step_*.pt')))==2
        print("PASS",name,"workers",workers,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=0)
    args=p.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        exercise(Path(tmp),args.workers)
