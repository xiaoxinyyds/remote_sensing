"""A few bounded optimizer steps to check the rented GPU before long runs."""
import argparse,copy,datetime,hashlib,json,pathlib,sys,time,threading,gc
import torch
from torch.nn import functional as F
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from oatf.models.nextstage import build_model
from oatf.models.fusion_segmenter import CrossModalSegmenter
from oatf.nextstage.losses import confidence_masked_kl
from oatf.protocol import canonical_sha256

def source_fingerprint():
 from oatf.nextstage.runner import implementation_fingerprint
 return implementation_fingerprint()

def config_path(experiment,batch):
 return ROOT/'configs'/f'{experiment}.json' if batch==4 else ROOT/'configs/batch_candidates'/f'{experiment}_b{batch}.json'

def synthetic_batch(batch,size,lengths,device):
 result={'label':torch.randint(0,19,(batch,size,size),device=device),'modality_present':torch.ones(batch,3,dtype=torch.bool,device=device),'patch_id':torch.arange(batch,device=device),'fold':torch.ones(batch,dtype=torch.int64,device=device)}
 result['label'][:,0,0]=-100
 for key,channels,length in zip(['s2','s1a','s1d'],[10,3,3],lengths):
  result[key]=torch.randn(batch,length,channels,size,size,device=device)
  result[f'dates_{key}']=torch.linspace(0,459,length,device=device).round().long()[None].expand(batch,-1).clone()
  result[f'mask_{key}']=torch.ones(batch,length,dtype=torch.bool,device=device)
 return result

def run_case(config,path,batch_size,device,tiny,steps,fold):
 cfg=copy.deepcopy(config)
 if tiny:cfg['model'].update(encoder_widths=[16,16,32,32],decoder_widths=[16,16,16,32],n_head=4,d_model=64,pixel_chunk_size=16,frame_chunk_size=4)
 size=32 if tiny else 128;lengths=[3,4,4] if tiny else [61,71,70]
 torch.manual_seed(1)
 if device.type=='cuda':torch.cuda.manual_seed_all(1);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(device)
 initial_free=torch.cuda.mem_get_info(device)[0] if device.type=='cuda' else None
 model=build_model(cfg).to(device);optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=cfg['training']['lr']);scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
 teacher=None
 if cfg['distillation']['enabled']:
  if tiny:teacher=CrossModalSegmenter(cfg['model']).to(device)
  else:
   path_teacher=ROOT/cfg['distillation']['teacher_pattern'].format(fold=fold);saved=torch.load(path_teacher,map_location='cpu',weights_only=False)
   if saved['fold']!=fold:raise ValueError('Teacher fold不匹配')
   teacher=CrossModalSegmenter(saved['model_config']).to(device);teacher.load_state_dict(saved['model_state'])
  teacher.eval().requires_grad_(False)
 data=synthetic_batch(batch_size,size,lengths,device);losses=[];times=[];updates=0
 model.train()
 for _ in range(steps):
  if device.type=='cuda':torch.cuda.synchronize(device)
  t=time.perf_counter();optimizer.zero_grad(set_to_none=True)
  with torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
   reference=None
   if teacher is not None:
    with torch.no_grad():reference=teacher(data)['logits'].detach()
   out=model(data)['logits'];valid=data['label']!=-100;loss=F.cross_entropy(out,data['label'],ignore_index=-100,reduction='sum')/valid.sum()
   if reference is not None:loss=loss+cfg['distillation']['weight']*confidence_masked_kl(out,reference,data['label'],cfg['distillation']['temperature'],cfg['distillation']['min_confidence'])
  if not bool(torch.isfinite(loss)):raise FloatingPointError('loss非有限')
  previous=scaler.get_scale();scaler.scale(loss).backward()
  if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
   # GradScaler can legitimately reject initial FP16 scale overflows.
   scaler.step(optimizer);scaler.update();continue
  scaler.step(optimizer);scaler.update();updates+=int(scaler.get_scale()>=previous)
  if device.type=='cuda':torch.cuda.synchronize(device)
  times.append(time.perf_counter()-t);losses.append(float(loss.detach()))
 if updates==0:raise FloatingPointError('短测未完成一次有限参数更新，请检查精度设置或增加--steps')
 model.eval()
 with torch.no_grad(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
  for mode in ['optical_missing','sar_missing']:
   view=dict(data);view['modality_present']=data['modality_present'].clone()
   absent=['s2'] if mode=='optical_missing' else ['s1a','s1d']
   for key in absent:
    view[f'mask_{key}']=torch.zeros_like(data[f'mask_{key}']);view['modality_present'][:,['s2','s1a','s1d'].index(key)]=False
   prediction=model(view)['logits']
   if prediction.shape!=(batch_size,19,size,size) or not bool(torch.isfinite(prediction).all()):raise FloatingPointError('缺模态测试不通过')
 report={'passed':True,'tiny':tiny,'experiment':config['experiment'],'batch_size':batch_size,'native_size':size,'stress_lengths':lengths,'finite_updates':updates,'requested_steps':steps,'losses':losses,'seconds_per_successful_step':times,'peak_allocated_mib':torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,'model_parameters':sum(p.numel() for p in model.parameters()),'config_sha256':canonical_sha256(config),'source_fingerprint':source_fingerprint(),'torch':torch.__version__,'device':str(device),'created_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'Synthetic maximum-length native128 capacity/finite check; not an accuracy result' if not tiny else 'Small-network smoke only; cannot authorize a formal128 run'}
 if device.type=='cuda':
  from oatf.nextstage.runner import runtime_signature
  report.update(peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20,initial_free_mib=initial_free/2**20,
                minimum_estimated_free_mib=(initial_free-torch.cuda.max_memory_reserved(device))/2**20,
                reserve_required_mib=4096,runtime_signature=runtime_signature())
 del model,optimizer,scaler,teacher,data
 if device.type=='cuda':torch.cuda.empty_cache()
 return report

def main():
 p=argparse.ArgumentParser();p.add_argument('--experiments',nargs='+',default=['m2_features','m2_gap','m3_shared','m3_orbit']);p.add_argument('--batch-sizes',nargs='+',type=int,choices=[4,6,8],default=[4]);p.add_argument('--device',default='cuda',choices=['cuda','cpu']);p.add_argument('--tiny',action='store_true');p.add_argument('--steps',type=int,default=3);p.add_argument('--fold',type=int,choices=range(1,6),default=1);a=p.parse_args()
 if a.steps<1:raise ValueError('--steps must be positive')
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA不可用；不会静默改用CPU')
 if a.device=='cpu' and not a.tiny:raise ValueError('CPU只允许--tiny短测；正式容量检查必须用CUDA')
 torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 output=ROOT/'outputs/preflight';output.mkdir(parents=True,exist_ok=True);failed=False
 for exp in a.experiments:
  for b in a.batch_sizes:
   path=config_path(exp,b);cfg=json.loads(path.read_text(encoding='utf-8'));record=None
   samples=[];done=threading.Event()
   def watch_memory():
    while not done.is_set():
     try:samples.append(torch.cuda.mem_get_info()[0]/2**20)
     except Exception:pass
     done.wait(.02)
   watcher=threading.Thread(target=watch_memory,daemon=True) if a.device=='cuda' else None
   if watcher:watcher.start()
   try:
    record=run_case(cfg,path,b,torch.device(a.device),a.tiny,a.steps,a.fold)
    if samples:record['observed_min_free_mib']=min(samples)
    if not a.tiny and a.device=='cuda' and (record['minimum_estimated_free_mib']<4096 or not samples or min(samples)<4096):
     record.update(passed=False,message='未满足至少预留4GiB显存；这个batch不允许正式启动')
     failed=True
   except Exception as exc:
    failed=True;record={'passed':False,'tiny':a.tiny,'experiment':cfg['experiment'],'batch_size':b,'error_type':type(exc).__name__,'message':str(exc),'created_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    if a.device=='cuda':torch.cuda.empty_cache()
   finally:
    done.set()
    if watcher:watcher.join(timeout=2)
   gc.collect()
   if a.device=='cuda':torch.cuda.empty_cache()
   filename=cfg['experiment']+('_tiny' if a.tiny else '')+'.json';(output/filename).write_text(json.dumps(record,indent=2),encoding='utf-8')
   print(json.dumps(record,ensure_ascii=False),flush=True)
 return 1 if failed else 0

if __name__=='__main__':raise SystemExit(main())
