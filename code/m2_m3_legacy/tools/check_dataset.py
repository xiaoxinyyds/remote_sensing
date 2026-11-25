"""Read-only dataset and train-only statistics validation."""
import argparse,hashlib,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from oatf.protocol import Protocol
from oatf.data.metadata import load_metadata,MODALITIES
from oatf.data.pastis_adapter import PASTISAdapter

def main():
 p=argparse.ArgumentParser();p.add_argument('--data-root',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path);a=p.parse_args()
 protocol=Protocol.from_file(ROOT/'configs/protocol_v1_1.json');meta=load_metadata(a.data_root,protocol.config['data']['reference_date'])
 if meta.sha256!=protocol.metadata_sha256:raise ValueError('metadata SHA与已完成B2实验不一致，不能混用数据版本')
 missing=[]
 for r in meta.records:
  for name in [f'ANNOTATIONS/TARGET_{r.patch_id}.npy']+[f'DATA_{m}/{m}_{r.patch_id}.npy' for m in MODALITIES]:
   if not (a.data_root/name).is_file():missing.append(name)
 if missing:raise FileNotFoundError(f'缺少{len(missing)}个必要文件，例如{missing[:4]}')
 shapes={}
 for fold in range(1,6):
  data=PASTISAdapter(a.data_root,fold,'train',ROOT/f'assets/normalization/fold_{fold}.json',protocol=protocol)
  sample=data[0];shapes[str(fold)]={m:list(sample[m.lower()].shape) for m in MODALITIES}
 report={'status':'passed','patch_count':len(meta.records),'metadata_sha256':meta.sha256,'required_image_label_files':len(meta.records)*4,'five_fold_normalization_checked':True,'sample_shapes':shapes,'max_frames':{m:max(len(r.dates[m]) for r in meta.records) for m in MODALITIES},'data_root':str(a.data_root.resolve())}
 if a.output:a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
 print(json.dumps(report,ensure_ascii=False,indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
