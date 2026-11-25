"""Certify one pilot setting on native128 longest sequences before its queue job."""
import argparse,copy,datetime,json,pathlib,sys,threading,time
import torch
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from oatf.models.pilot import build_model
from oatf.pilot.training import run_epoch,implementation_fingerprint,runtime_signature
from oatf.protocol import canonical_sha256

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=pathlib.Path,required=True);p.add_argument('--data-root',type=pathlib.Path,required=True);p.add_argument('--steps',type=int,default=3);p.add_argument('--tiny',action='store_true');p.add_argument('--device',choices=['cuda','cpu'],default='cuda');a=p.parse_args()
 if a.steps<1:raise ValueError('Positive steps required')
 if a.device=='cpu' and not a.tiny:raise ValueError('Formal capacity check requires CUDA')
 config=json.loads(a.config.read_text(encoding='utf-8'));cfg=copy.deepcopy(config);device=torch.device(a.device)
 if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 torch.set_num_threads(2);torch.manual_seed(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 if a.tiny:cfg['model'].update(encoder_widths=[16,16,32,32],decoder_widths=[16,16,16,32],n_head=4,d_model=64,frame_chunk_size=4,pixel_chunk_size=16)
 batch=1 if a.tiny else cfg['training']['batch_size'];size=32 if a.tiny else 128;lengths=[3,4,4] if a.tiny else [61,71,70]
 samples=[];done=threading.Event();watcher=None;initial_free=None
 def watch():
  while not done.is_set():
   try:samples.append(torch.cuda.mem_get_info(device)[0]/2**20)
   except Exception:pass
   done.wait(.02)
 stamp={'passed':False,'tiny':a.tiny,'experiment':config['experiment'],'batch_size':cfg['training']['batch_size'],'native_size':size,
        'config_sha256':canonical_sha256(config),'source_fingerprint':implementation_fingerprint(),'created_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
 try:
  if device.type=='cuda':
   torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(device);initial_free,total=torch.cuda.mem_get_info(device)
   if not a.tiny and initial_free<total-4*2**30:raise RuntimeError('GPU is occupied; do not preflight alongside the old training child')
   watcher=threading.Thread(target=watch,daemon=True);watcher.start()
  model=build_model(cfg).to(device);teacher=None
  if cfg.get('distillation',{}).get('enabled'):
   declared=json.loads((ROOT/cfg['distillation']['teacher_config']).read_text(encoding='utf-8'))
   if a.tiny:
    declared['model']=copy.deepcopy(cfg['model']);teacher=build_model(declared).to(device)
   else:
    checkpoint=torch.load(cfg['distillation']['teacher_checkpoint'],map_location='cpu',weights_only=False)
    if not checkpoint.get('complete_epoch'):raise ValueError('Teacher incomplete')
    teacher=build_model(declared).to(device);teacher.load_state_dict(checkpoint['model_state'])
   teacher.requires_grad_(False).eval()
  optimizer=torch.optim.Adam([v for v in model.parameters() if v.requires_grad],lr=cfg['training']['lr'])
  scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
  data={'label':torch.randint(0,19,(batch,size,size)),'modality_present':torch.zeros(batch,3,dtype=torch.bool),'patch_id':torch.arange(batch),'fold':torch.ones(batch,dtype=torch.long)}
  data['label'][:,0,0]=-100
  for index,(key,ch,length) in enumerate(zip(['s2','s1a','s1d'],[10,3,3],lengths)):
   if key not in cfg['pilot']['active_modalities']:continue
   data[key]=torch.randn(batch,length,ch,size,size);data['dates_'+key]=torch.linspace(0,459,length).round().long()[None].expand(batch,-1).clone();data['mask_'+key]=torch.ones(batch,length,dtype=torch.bool);data['modality_present'][:,index]=True
  source={'student':data,'teacher':data} if teacher is not None else data
  start=time.monotonic();result=run_epoch(model,[source]*a.steps,device=device,optimizer=optimizer,scaler=scaler,amp=device.type=='cuda',teacher=teacher,distillation=cfg.get('distillation'),prototype=cfg.get('prototype'),active_modalities=cfg['pilot']['active_modalities'])
  if result['optimizer_steps']<1:raise FloatingPointError('No finite parameter update in preflight')
  stamp.update(passed=True,finite_updates=result['optimizer_steps'],steps=a.steps,elapsed_seconds=time.monotonic()-start,loss=result['loss'],model_parameters=sum(x.numel() for x in model.parameters()))
  if device.type=='cuda':
   peak=torch.cuda.max_memory_reserved(device)/2**20
   stamp.update(peak_reserved_mib=peak,peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,initial_free_mib=initial_free/2**20,
      minimum_estimated_free_mib=initial_free/2**20-peak,observed_min_free_mib=min(samples) if samples else -1,reserve_required_mib=4096,runtime_signature=runtime_signature())
   if not a.tiny and min(stamp['minimum_estimated_free_mib'],stamp['observed_min_free_mib'])<4096:raise MemoryError('Must reserve at least4GiB')
 except Exception as exc:stamp.update(passed=False,error_type=type(exc).__name__,message=str(exc))
 finally:
  done.set()
  if watcher:watcher.join(timeout=2)
 folder=ROOT/'outputs/pilot_preflight';folder.mkdir(parents=True,exist_ok=True);name=config['experiment']+('_tiny' if a.tiny else '')+'.json'
 (folder/name).write_text(json.dumps(stamp,indent=2),encoding='utf-8');print(json.dumps(stamp,ensure_ascii=False),flush=True)
 return 0 if stamp['passed'] else 1

if __name__=='__main__':raise SystemExit(main())
