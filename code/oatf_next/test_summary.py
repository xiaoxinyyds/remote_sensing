"""Offline tests. All new reports live in a temporary directory and contain invented predictions."""
import json
from pathlib import Path
import statistics
import tempfile
import unittest
from unittest.mock import patch

import summarize as s

HASH = "b" * 64


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def fixed(root, task="sickle", seed=1, test=False, method="v21", ids=None):
    directory = root / task / method / f"seed_{seed}"
    ghana = task == "ghana"
    part = "test" if test else "val"
    if ghana:
        stats = s.load(s.ROOT / "protocol/ghana/train_stats.json")
        split_hash = s.load(s.ROOT / "protocol/ghana/data_check.json")["split_sha256"]
        stats_hash = s.sha(s.ROOT / "protocol/ghana/train_stats.json")
        target = "miou"
        counts = [76787, 254040, 74721, 53804]
        cm = [[56671,0,0,0], [0]*4, [0]*4, [0]*4]
        test_cm = s.frozen("late_fusion")["test_metrics"]["confusion_matrix"]
    else:
        ids = {"train":["a","b"],"val":["c"]}
        if test:
            ids["test"] = ["d"]
        split_hash, stats_hash = HASH, HASH
        target = "paddy_iou"
        counts = [10,10]
        stats = dict(source_kind="official", synthetic=False, format="sickle-paddy-s1s2-v1",
                     split_sha256=HASH, class_counts=counts, classes=["non_paddy","paddy"],
                     time_window=[1,183], split_counts={k:len(v) for k,v in ids.items()},
                     pixel_counts={k:counts for k in ids})
        cm = [[10,0],[10-seed,seed]]
        test_cm = [[10,0],[1,9]]
    spec = dict(counts={k:len(v) for k,v in ids.items()}, source_kind="official", class_counts=counts,
                channels={"s1":3 if ghana else 2,"s2":10}, side=64 if ghana else 32,
                window=[0,365] if ghana else [1,183], split_sha256=split_hash, stats_sha256=stats_hash,
                classes=len(cm), target=target)
    cfg = dict(dataset=task, method=method, seed=seed, smoke=False, protocol=spec, code_sha256=HASH,
               min_epochs=25, patience=12, epochs=60, batch_size=4, amp=True)
    def metrics(matrix, split):
        return {target:s.score(matrix, len(matrix), not ghana), "samples":len(ids[split]),
                "valid_pixels":sum(map(sum,matrix)), "confusion_matrix":matrix}
    val = metrics(cm,"val")
    best = dict(score=val[target], epoch=1)
    history = [dict(epoch=i+1, updates=1, train_loss=1., score=val[target], validation=val) for i in range(25)]
    save(directory/"history.json",dict(history=history,best=best,monitor=target,stop="early_stopping"))
    save(directory/"config.json",cfg)
    save(directory/"split_ids.json",ids)
    save(directory/"train_stats.json",stats)
    path = directory / ("test_results.json" if test else "validation_results.json")
    save(path,dict(complete=True, formal=True, evaluation_split=part, config=cfg, best=best,
                   best_sha256=HASH, epochs=25, stop="early_stopping",
                   metrics=metrics(test_cm,part) if test else val))
    return path


def pastis(root, method):
    """Vary predictions by fold and preserve the overall distribution of labels."""
    base = s.ROOT / "pastis"
    cfg = s.load(base/f"configs/{method}.json")
    reference = s.frozen("v21")
    remaining = list(map(sum, reference["confusion_matrix"]))
    paths = []
    for f, row in enumerate(reference["folds"],1):
        capacity = row["valid_pixels"]
        cm = [[0]*19 for _ in range(19)]
        for k,v in enumerate(remaining):
            n = min(v,capacity)
            cm[k][k] = n*f//5
            cm[k][(k+1)%19] = n-cm[k][k]
            remaining[k] -= n
            capacity -= n
        folder = base/f"assets/missing_v1/manifests/fold_{f}"
        manifest = s.load(folder/"test/none_seed_1.json")
        ids = manifest["patch_ids"]
        hashes = dict(test=manifest["patch_ids_sha256"],
                      train=s.load(base/f"assets/normalization/fold_{f}.json")["training_patch_ids_sha256"],
                      val=s.load(folder/"val/none_seed_1.json")["patch_ids_sha256"])
        identity = dict(smoke_run=False, config_sha256=s.digest(cfg), experiment=cfg["experiment"],
                        experiment_fold=f, model=cfg["model"], implementation_fingerprint=HASH,
                        effective_epochs=100, metadata_sha256=manifest["metadata_sha256"],
                        base_protocol_fingerprint=manifest["protocol_fingerprint"], split_ids_sha256=hashes)
        metrics = dict(mIoU=100*s.score(cm,19),units="percent_0_to_100",valid_pixels=row["valid_pixels"])
        scenario = dict(complete_coverage=True,partial_dataset=False,interrupted=False,scenario="none",
                        sample_count=len(ids),expected_sample_count=len(ids),expected_test_ids=ids,
                        patch_ids=ids,manifest_fingerprint=manifest["manifest_fingerprint"],
                        confusion_matrix=cm,metrics=metrics,valid_pixels=row["valid_pixels"],
                        checkpoint_sha256=HASH,checkpoint_epoch=25)
        report = dict(trained_run_identity=identity,formal_result=True,smoke_run=False,
                      training_completion_verified=True,phase="test",status="complete",evaluation_device="cuda",
                      effective_amp=True,selection_scenarios=["none"],scenarios={"none":scenario},
                      experiment=cfg["experiment"],experiment_fold=f,last_epoch_completed=40,best_epoch=25,
                      checkpoint_sha256=HASH,checkpoint_epoch=25,completion_reason="early_stopping",
                      early_stopping=dict(policy=cfg["training"]["early_stopping"],
                                          trigger=dict(epoch=40,reference_epoch=25)))
        path = root/f"pastis/{method}/fold_{f}/test_results.json"
        save(path,report)
        paths.append(path)
    return paths


class TestSummary(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def collect(self, multi=False):
        return s.collect(self.root, list(range(5)) if multi else [1])

    def test_frozen(self):
        a = self.collect()
        self.assertEqual(a["errors"],[])
        self.assertEqual([round(a["scores_percent"][m]["pastis"],2) for m in
                         ["maestro","utae_segmask","v21"]],[58.55,63.84,66.34])
        self.assertEqual(round(a["ghana_late_fusion_percent"],2),43.91)
        s.render(a,self.root)
        self.assertEqual(s.load(self.root/"audit.json"),a)

    def test_five_fold_pool(self):
        for method in ("rsff","anysat"):
            paths = pastis(self.root,method)
            audit = self.collect()
            self.assertEqual(audit["errors"],[])
            matrix = audit["groups"]["pastis/"+method]["pooled_confusion"]
            value = audit["scores_percent"][method]["pastis"]
            self.assertAlmostEqual(value,s.score(matrix,19)*100)
            mean = statistics.mean(s.load(p)["scenarios"]["none"]["metrics"]["mIoU"] for p in paths)
            self.assertNotAlmostEqual(value, mean)
            paths[-1].unlink()
            self.assertNotIn("pastis", self.collect()["scores_percent"][method])

    def test_bad_fold(self):
        path = pastis(self.root,"anysat")[1]
        report = s.load(path)
        ids = report["scenarios"]["none"]["patch_ids"]
        ids[0] = ids[-1]
        save(path,report)
        self.assertTrue(self.collect()["errors"])
        self.assertNotIn("pastis", self.collect()["scores_percent"]["anysat"])

    def test_ghana(self):
        ids = {k:[k+str(i) for i in range(n)] for k,n in zip(("train","val","test"), (2260,298,323))}
        path = fixed(self.root,"ghana",test=True,ids=ids)
        self.assertTrue(self.collect()["errors"])
        with patch.object(s,"GHANA_IDS",s.digest(ids)):
            a = self.collect()
            self.assertEqual(a["errors"],[])
            self.assertAlmostEqual(a["scores_percent"]["v21"]["ghana"],43.91230711616274)
            (path.parent/"best.pt").write_bytes(b"wrong")
            self.assertTrue(self.collect()["errors"])

    def test_sickle(self):
        fixed(self.root)
        fixed(self.root,method="rsff",test=True)
        a = self.collect()
        self.assertEqual(a["errors"],[])
        scores = a["scores_percent"]
        self.assertEqual(scores["v21"]["sickle_val"],10.)
        self.assertNotIn("sickle_test",scores["v21"])
        self.assertEqual(scores["rsff"]["sickle_test"],90.)
        self.assertNotIn("sickle_val",scores["rsff"])
        self.assertNotIn("sickle_val",self.collect(True)["scores_percent"]["v21"])

    def test_five_seeds(self):
        for seed in range(5):
            fixed(self.root,seed=seed)
        a = self.collect(True)
        self.assertEqual(a["errors"],[])
        row = a["scores_percent"]["v21"]
        self.assertEqual(row["sickle_val"],20.)
        self.assertAlmostEqual(row["sickle_val_sd"],statistics.stdev([0,10,20,30,40]))

    def test_mixing(self):
        for seed in range(5):
            fixed(self.root,seed=seed,test=seed==4)
        a = self.collect(True)
        self.assertTrue(a["errors"])
        self.assertNotIn("sickle_val",a["scores_percent"]["v21"])
        self.assertNotIn("sickle_test",a["scores_percent"]["v21"])

    def test_smoke_and_budget(self):
        path = fixed(self.root)
        (path.parent/"smoke.json").write_text("{}")
        self.assertTrue(self.collect()["errors"])
        (path.parent/"smoke.json").unlink()
        report = s.load(path)
        report["config"]["epochs"] = 30
        save(path,report)
        save(path.parent/"config.json",report["config"])
        self.assertTrue(self.collect()["errors"])


if __name__ == "__main__":
    unittest.main()
