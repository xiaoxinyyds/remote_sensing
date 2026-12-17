"""Small CPU checks of the queue, split guards and mid-epoch state restoration."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch

import plan
import train
from sickle.synthetic import create


class ToyHead(torch.nn.Module):
    def __init__(self,*args,**kw):
        super().__init__()
        self.out = torch.nn.Sequential(torch.nn.Dropout2d(.2),torch.nn.Conv2d(10,2,1))

    def forward(self,batch):
        return {"logits":self.out(batch["s2"][:,0])}


class Pipeline(unittest.TestCase):
    def test_schedule(self):
        all_runs = list(plan.jobs(plan.parse([])))
        self.assertEqual(len(set(all_runs)),20)
        self.assertEqual([sum(j[0]==d for j in all_runs) for d in ("pastis","ghana","sickle")],[10,5,5])
        more = plan.parse("--sickle-seeds 0 1 2 3 4".split())
        self.assertEqual(len(set(plan.jobs(more))),40)
        smoke = plan.parse(["--smoke","--pastis-root",".","--ghana-root",".","--sickle-root","."])
        self.assertEqual(len(list(plan.jobs(smoke))),12)
        for job in plan.jobs(smoke):
            cwd,cmd=plan.command(smoke,job)
            self.assertTrue((cwd/cmd[3]).exists())
            self.assertIn("_smoke",Path(cmd[cmd.index("--run-dir")+1]).parts)
            self.assertNotIn("--test-after-training",cmd)

    def test_public_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            create(Path(tmp)/"fixture",with_test=True)
            with self.assertRaisesRegex(ValueError,"synthetic"):
                train.get_data("sickle",Path(tmp)/"fixture")
            subsets,_,_,ids,_ = train.get_data("sickle",Path(tmp)/"fixture",2)
            self.assertEqual(set(subsets),{"train","val"})
            self.assertNotIn("test",ids)

    @patch.object(train,"build",ToyHead)
    def test_resume_after_first_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            create(d/"synthetic")
            argv = ["train.py","--device","cpu","--workers","0","--batch-size","2",
                    "--data-root",str(d/"synthetic"),"--step-save","1","--method","v21",
                    "--dataset","sickle","--smoke","--resume","--run-dir",str(d/"control")]
            with patch.object(sys,"argv",argv):
                cfg = train.settings()
            train.run(cfg)
            cfg.run_dir=d/"interrupted"
            original = train.os.replace
            def interrupt(source,dest):
                original(source,dest)
                if Path(dest).name=="last.pt":
                    raise InterruptedError("after first batch")
            with patch.object(train.os,"replace",interrupt),self.assertRaises(InterruptedError):
                train.run(cfg)
            def read(root):
                return torch.load(root/"last.pt",map_location="cpu",weights_only=False)
            self.assertEqual(read(cfg.run_dir)["cursor"]["samples"],2)
            train.run(cfg)
            expected=read(d/"control")
            actual=read(cfg.run_dir)
            self.assertEqual(actual["history"][0]["updates"],2)
            for key in actual["model"]:
                torch.testing.assert_close(actual["model"][key],expected["model"][key],rtol=0,atol=0)
            self.assertEqual(actual["best"],expected["best"])
            self.assertFalse(json.loads((cfg.run_dir/"smoke.json").read_bytes())["formal"])
            self.assertFalse((cfg.run_dir/"test_results.json").exists())
            cfg.seed+=1
            with self.assertRaisesRegex(ValueError,"different"):
                train.run(cfg)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
