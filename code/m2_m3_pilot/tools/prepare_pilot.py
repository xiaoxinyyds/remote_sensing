"""Fit new train-only moments and freeze the single validation missingness grid."""
import argparse,hashlib,json,pathlib,sys,time
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from oatf.pilot.data import PilotProtocol,project_path,build_loader
from oatf.data.metadata import load_metadata,CHANNELS
from oatf.data.normalization import RunningMoments,TrainOnlyNormalizer
from oatf.data.missing_schedule import MissingConfig,GENERATOR_VERSION,generate_plan
from oatf.protocol import canonical_sha256

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def write(p,obj):
 if p.exists():
  if json.loads(p.read_text(encoding='utf-8'))!=obj:raise ValueError('Existing frozen preparation artifact differs: '+str(p))
  return
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8');tmp.replace(p)

def prepare(data_root,fit_only=False):
 protocol=PilotProtocol.from_file(ROOT/'configs/pilot_protocol.json');metadata=load_metadata(data_root,protocol.config['data']['reference_date'])
 if metadata.sha256!=protocol.metadata_sha256:raise ValueError('Metadata identity mismatch')
 train=metadata.ids_for_folds([1,2,3,5]);val=metadata.ids_for_folds([4]);dest=ROOT/'assets/pilot';norm=dest/'normalization.json'
 if norm.exists():TrainOnlyNormalizer(norm,expected_training_ids=train,metadata_sha256=metadata.sha256,experiment_fold=1,protocol_fingerprint=protocol.fingerprint)
 else:
  moments={m:RunningMoments(c) for m,c in CHANNELS.items()};start=time.monotonic()
  for index,pid in enumerate(train):
   for m in moments:moments[m].update(np.load(pathlib.Path(data_root)/f'DATA_{m}'/f'{m}_{pid}.npy',allow_pickle=False))
   if (index+1)%100==0:print(json.dumps({'stage':'train_only_normalization','patches':index+1,'total':len(train),'elapsed_seconds':time.monotonic()-start}),flush=True)
  artifact={'schema_version':1,'method':'train_only_population','experiment_fold':1,'protocol_fingerprint':protocol.fingerprint,
   'metadata_sha256':metadata.sha256,'training_folds':[1,2,3,5],'training_patch_ids':train,'training_patch_ids_sha256':canonical_sha256(train),
   'ddof':0,'modalities':{m:v.to_dict() for m,v in moments.items()},'scope':'pilot four-train one-val only; not official fivefold'}
  write(norm,artifact)
 write(dest/'split_ids.json',{'protocol_fingerprint':protocol.fingerprint,'metadata_sha256':metadata.sha256,'train':train,'val':val,'test':None})
 if fit_only:return {'status':'normalization_ready','train_count':len(train),'val_count':len(val),'normalization_sha256':sha(norm)}
 missing=MissingConfig.from_file(ROOT/'configs/pilot_missing.json');records=[r for r in metadata.records if r.fold==4];folder=dest/'manifests'
 for name,scenario in missing.scenarios.items():
  plans={str(r.patch_id):generate_plan(r.dates,patch_id=r.patch_id,experiment_fold=1,scenario=scenario,seed=1,window=missing.window,anchors=missing.anchors,epoch=None) for r in records}
  manifest={'schema_version':1,'generator_version':GENERATOR_VERSION,'experiment_fold':1,'split':'val','scenario':scenario.as_dict(),'seed':1,
   'protocol_fingerprint':protocol.fingerprint,'missing_config_fingerprint':missing.fingerprint,'metadata_sha256':metadata.sha256,
   'patch_ids':val,'patch_ids_sha256':canonical_sha256(val),'plans':plans}
  manifest['manifest_fingerprint']=canonical_sha256(manifest);p=folder/f'{name}_seed_1.json'
  if p.exists() and json.loads(p.read_text())!=manifest:raise ValueError('Existing frozen manifest differs: '+name)
  if not p.exists():write(p,manifest)
 none=json.loads((folder/'none_seed_1.json').read_text())
 for name,modality in [('s1a_missing','S1A'),('s1d_missing','S1D')]:
  content={'schema_version':1,'generator_version':'oatf_orbit_missing_v1','experiment_fold':1,'split':'val','scenario':name,'dropped_modality':modality,
   'seed':1,'base_none_manifest_fingerprint':none['manifest_fingerprint'],'metadata_sha256':metadata.sha256,
   'protocol_fingerprint':protocol.fingerprint,'patch_ids_sha256':canonical_sha256(val),'operation':'remove_all_observations_of_named_orbit'}
  content['manifest_fingerprint']=canonical_sha256(content);p=folder/f'{name}_seed_1.json'
  if p.exists() and json.loads(p.read_text())!=content:raise ValueError('Existing orbit recipe differs')
  if not p.exists():write(p,content)
 receipt={'status':'prepared','protocol_id':protocol.config['protocol_id'],'protocol_fingerprint':protocol.fingerprint,'train_count':len(train),'val_count':len(val),'test_count':0,
  'normalization_sha256':sha(norm),'manifest_sha256':{p.name:sha(p) for p in sorted(folder.glob('*.json'))}}
 write(dest/'preparation_receipt.json',receipt);print(json.dumps(receipt),flush=True);return receipt

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data-root',type=pathlib.Path,required=True);p.add_argument('--fit-only',action='store_true');a=p.parse_args();prepare(a.data_root,a.fit_only)
