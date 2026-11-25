import copy,importlib.util,json,pathlib,sys,tempfile,unittest
from unittest.mock import patch
import torch
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'tests'))
from oatf.protocol import canonical_sha256
from oatf.nextstage.data import FrozenMissingDataset,FrozenTrackMissingDataset
from oatf.nextstage.runner import required_test_scenarios
from oatf.data.missing_schedule import GENERATOR_VERSION,generate_plan
from test_nextstage_data import FakeDataset,missing_config
from test_nextstage_queue import queue,write_formal_fixture

class FinalIntegrityTests(unittest.TestCase):
 def test_wrong_fold_or_source_last_checkpoint_cannot_certify_a_fold(self):
  cfg=json.loads((ROOT/'configs/m3_orbit.json').read_text(encoding='utf-8'))
  with tempfile.TemporaryDirectory() as td:
   folder=pathlib.Path(td)/'fold1';report=write_formal_fixture(folder,cfg,1)
   queue.validate_fold_files(folder,report,cfg)
   original=torch.load(folder/'last.pt',weights_only=False)
   for field,value in [('experiment_fold',2),('normalization_sha256','wrong'),('implementation_fingerprint','wrong')]:
    bad=copy.deepcopy(original);bad['run_identity'][field]=value;torch.save(bad,folder/'last.pt')
    with self.assertRaisesRegex(ValueError,'identity mismatch'):queue.validate_fold_files(folder,report,cfg)
 def test_reserve_less_than_4g_is_rejected(self):
  cfg=json.loads((ROOT/'configs/m2_gap.json').read_text(encoding='utf-8'))
  with tempfile.TemporaryDirectory() as td,patch.object(queue,'PROJECT',pathlib.Path(td)),patch.object(queue,'implementation_fingerprint',return_value='fixture'),patch.object(queue,'runtime_signature',return_value={'gpu':'fixture'}):
   p=pathlib.Path(td)/'outputs/preflight/m2_gap.json';p.parent.mkdir(parents=True)
   stamp={'passed':True,'tiny':False,'native_size':128,'batch_size':4,'config_sha256':canonical_sha256(cfg),'source_fingerprint':'fixture','reserve_required_mib':4096,'minimum_estimated_free_mib':5000,'observed_min_free_mib':5000,'runtime_signature':{'gpu':'fixture'}}
   p.write_text(json.dumps(stamp));queue.validate_preflight(cfg)
   for field in ['minimum_estimated_free_mib','observed_min_free_mib']:
    bad={**stamp,field:4095};p.write_text(json.dumps(bad))
    with self.assertRaisesRegex(ValueError,'4GiB'):queue.validate_preflight(cfg)
 def test_m3_requires_two_extra_single_orbit_conditions(self):
  for name,n in [('m2_gap',12),('m3_orbit',14),('m3_shared',14)]:
   cfg=json.loads((ROOT/f'configs/{name}.json').read_text(encoding='utf-8'))
   self.assertEqual(len(required_test_scenarios(cfg)),n);self.assertEqual(set(cfg['evaluation']['test_scenarios']),required_test_scenarios(cfg))
 def test_single_orbit_recipe_is_authenticated_and_keeps_other_inputs(self):
  base=FakeDataset('val',count=2);cfg=missing_config()
  body={'schema_version':1,'generator_version':GENERATOR_VERSION,'experiment_fold':1,'split':'val','scenario':cfg.scenarios['none'].as_dict(),'seed':cfg.seed,'protocol_fingerprint':base.protocol.fingerprint,'missing_config_fingerprint':cfg.fingerprint,'metadata_sha256':base.metadata.sha256,'patch_ids':list(base.patch_ids),'patch_ids_sha256':canonical_sha256(list(base.patch_ids)),'plans':{str(r.patch_id):generate_plan(r.dates,patch_id=r.patch_id,experiment_fold=1,scenario=cfg.scenarios['none'],seed=cfg.seed,window=cfg.window,anchors=cfg.anchors) for r in base.records}}
  body['manifest_fingerprint']=canonical_sha256(body)
  with tempfile.TemporaryDirectory() as td:
   p=pathlib.Path(td)/'none.json';p.write_text(json.dumps(body));none=FrozenMissingDataset(base,config=cfg,scenario='none',manifest_path=p)
   for scenario,drop in [('s1a_missing','S1A'),('s1d_missing','S1D')]:
    r={'schema_version':1,'generator_version':'oatf_orbit_missing_v1','experiment_fold':1,'split':'val','scenario':scenario,'dropped_modality':drop,'seed':1,'base_none_manifest_fingerprint':none.manifest_fingerprint,'metadata_sha256':base.metadata.sha256,'protocol_fingerprint':base.protocol.fingerprint,'patch_ids_sha256':canonical_sha256(list(base.patch_ids)),'operation':'remove_all_observations_of_named_orbit'};r['manifest_fingerprint']=canonical_sha256(r)
    p=pathlib.Path(td)/'recipe.json';p.write_text(json.dumps(r));view=FrozenTrackMissingDataset(none,scenario=scenario,manifest_path=p,seed=1)[0];key=drop.lower()
    self.assertEqual(view[key].shape[0],0);self.assertEqual(len(view['dates_'+key]),0);self.assertEqual(len(view['mask_'+key]),0)
    for other in set(['s2','s1a','s1d'])-{key}:self.assertTrue(torch.equal(view[other],none[0][other]))
    wrong=copy.deepcopy(r);wrong.pop('manifest_fingerprint');wrong['experiment_fold']=2;wrong['manifest_fingerprint']=canonical_sha256(wrong);p.write_text(json.dumps(wrong))
    with self.assertRaisesRegex(ValueError,'experiment_fold'):FrozenTrackMissingDataset(none,scenario=scenario,manifest_path=p,seed=1)

if __name__=='__main__':unittest.main()
