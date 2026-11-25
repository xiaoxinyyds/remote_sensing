"""Do not launch a multi-day queue with only a tiny development smoke test."""
import argparse,importlib.util,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from oatf.protocol import canonical_sha256
from oatf.nextstage.runner import implementation_fingerprint

def main():
 p=argparse.ArgumentParser();p.add_argument('--suite',required=True);p.add_argument('--batch-size',type=int,choices=[4,6,8],default=4);a=p.parse_args()
 spec=importlib.util.spec_from_file_location('queue_def',ROOT/'server/run_queue.py');queue=importlib.util.module_from_spec(spec);sys.modules[spec.name]=queue;spec.loader.exec_module(queue)
 for exp in queue.SUITES[a.suite]:
  path=ROOT/'configs'/f'{exp}.json' if a.batch_size==4 else ROOT/'configs/batch_candidates'/f'{exp}_b{a.batch_size}.json'
  cfg=json.loads(path.read_text(encoding='utf-8'));stamp=ROOT/'outputs/preflight'/f"{cfg['experiment']}.json"
  if not stamp.is_file():raise RuntimeError(f"还没有正式宽度显存检查：先运行 tools/preflight.py --experiments {' '.join(queue.SUITES[a.suite])} --batch-sizes {a.batch_size}")
  queue.validate_preflight(cfg)
 print('所选队列的正式128×128预检记录全部匹配。')

if __name__=='__main__':main()
