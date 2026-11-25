"""One fixed four-training-group/one-validation-group development protocol."""
from __future__ import annotations
import copy,hashlib,json
from pathlib import Path
from torch.utils.data import DataLoader
import torch
from oatf.protocol import canonical_sha256
from oatf.data.pastis_adapter import PASTISAdapter
from oatf.data.loaders import seed_worker
from oatf.data.missing_schedule import MissingConfig
from oatf.nextstage.data import MixedMissingDataset,FrozenMissingDataset,FrozenTrackMissingDataset,collate_views,ORBIT_SCENARIOS

PROJECT=Path(__file__).resolve().parents[3]

def project_path(value):
 p=Path(value);return p if p.is_absolute() else PROJECT/p

def file_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class PilotProtocol:
 def __init__(self,config):
  self._config=copy.deepcopy(config)
  if config.get('protocol_id')!='oatf_m2_m3_pilot_4train1val_v1':raise ValueError('Unknown pilot protocol')
  if config.get('pilot_split')!={'train':[1,2,3,5],'val':[4]}:raise ValueError('Pilot split must be fixed and disjoint')
  if config['data']['temporal_sampling']!='all_original_observations':raise ValueError('Temporal input budget changed')
  if config['normalization']['method']!='train_only_population':raise ValueError('Train-only normalization required')
 @classmethod
 def from_file(cls,path):return cls(json.loads(Path(path).read_text(encoding='utf-8')))
 @property
 def config(self):return copy.deepcopy(self._config)
 @property
 def fingerprint(self):return canonical_sha256(self._config)
 @property
 def metadata_sha256(self):return self._config['data']['metadata_sha256']
 def folds_for(self,experiment_fold,split):
  if type(experiment_fold) is not int or experiment_fold!=1:raise ValueError('Pilot has only one fixed split, identifier1')
  if split not in ('train','val'):raise ValueError('Pilot has no final test split; validation only')
  return list(self._config['pilot_split'][split])

def build_loader(config,data_root,split,scenario='none',num_workers=None):
 if split not in ('train','val'):raise ValueError('Pilot only supports train/val')
 data=config['data'];protocol=PilotProtocol.from_file(project_path(data['protocol_path']))
 modalities=[str(m).upper() for m in config['pilot']['active_modalities']]
 if not modalities or not set(modalities)<=set(['S2','S1A','S1D']):raise ValueError('Invalid active modalities')
 norm=project_path(data['normalization_path'])
 base=PASTISAdapter(data_root,1,split,norm,modalities=modalities,protocol=protocol)
 missing=MissingConfig.from_file(project_path(data['missing_config']))
 if split=='train':
  if scenario!='none':raise ValueError('Training conditions are specified by augmentation')
  ds=MixedMissingDataset(base,missing_config=missing,augmentation=config['augmentation'],teacher=bool(config.get('distillation',{}).get('enabled')))
 else:
  folder=project_path(data['manifest_root']);seed=config['evaluation'].get('mask_seed',1)
  if scenario in ORBIT_SCENARIOS:
   if ORBIT_SCENARIOS[scenario] not in modalities:raise ValueError('Orbit-removal scenario is not applicable to these active inputs')
   none=FrozenMissingDataset(base,config=missing,scenario='none',manifest_path=folder/f'none_seed_{seed}.json',seed=seed)
   ds=FrozenTrackMissingDataset(none,scenario=scenario,manifest_path=folder/f'{scenario}_seed_{seed}.json',seed=seed)
  else:
   ds=FrozenMissingDataset(base,config=missing,scenario=scenario,manifest_path=folder/f'{scenario}_seed_{seed}.json',seed=seed)
 train_ids=base.metadata.ids_for_folds(protocol.folds_for(1,'train'));val_ids=base.metadata.ids_for_folds(protocol.folds_for(1,'val'))
 ds.identity={'protocol_id':protocol.config['protocol_id'],'pilot_protocol_fingerprint':protocol.fingerprint,
  'metadata_sha256':base.metadata.sha256,'normalization_sha256':file_sha(norm),
  'training_ids_sha256':canonical_sha256(train_ids),'validation_ids_sha256':canonical_sha256(val_ids),
  'active_modalities':[m.lower() for m in modalities],'split':split,'patch_ids_sha256':canonical_sha256(list(ds.patch_ids)),
  'patch_count':len(ds),'manifest_fingerprint':getattr(ds,'manifest_fingerprint',None),
  'augmentation_sha256':canonical_sha256(config['augmentation']) if split=='train' else None,'scenario':scenario}
 generator=torch.Generator().manual_seed(config['training']['seed'])
 workers=config['training'].get('num_workers',2) if num_workers is None else num_workers
 if type(workers) is not int or workers<0:raise ValueError('Invalid worker count')
 return DataLoader(ds,batch_size=config['training']['batch_size'],shuffle=split=='train',drop_last=False,
  num_workers=workers,collate_fn=collate_views,generator=generator,worker_init_fn=seed_worker,pin_memory=False,persistent_workers=False)
