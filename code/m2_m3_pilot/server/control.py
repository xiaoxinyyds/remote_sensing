"""Inspect or gracefully stop this exact Linux queue, never arbitrary Python."""
import argparse,json,os,pathlib,signal,sys
ROOT=pathlib.Path(__file__).resolve().parents[1]

def verified_pid(folder):
 path=folder/'queue.pid'
 if not path.exists():return None
 try:pid=int(path.read_text().strip())
 except ValueError:raise RuntimeError('PID文件内容无效')
 proc=pathlib.Path(f'/proc/{pid}')
 if not proc.exists():return None
 tokens=[s.decode() for s in (proc/'cmdline').read_bytes().split(b'\0') if s]
 target=(ROOT/'server/run_queue.py').resolve()
 if str(target) not in tokens:raise RuntimeError('PID已经属于其他进程，不对它发送信号')
 if '--result-root' not in tokens:raise RuntimeError('无法核对队列结果目录')
 result=pathlib.Path(tokens[tokens.index('--result-root')+1]).resolve()
 if folder.resolve().parent.parent!=result:raise RuntimeError('PID结果目录与指定队列不匹配')
 if folder.resolve().parent.name!='queue':raise RuntimeError('不是预期的queue子目录')
 expected_name=(tokens[tokens.index('--queue-name')+1] if '--queue-name' in tokens else tokens[tokens.index('--suite')+1] if '--suite' in tokens else 'custom')
 if folder.resolve().name!=expected_name:raise RuntimeError('PID属于另一个实验队列，不对它发送信号')
 return pid

def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['status','stop','is-running']);p.add_argument('--queue-dir',type=pathlib.Path,required=True);a=p.parse_args()
 pid=verified_pid(a.queue_dir)
 if a.action=='is-running':return 0 if pid is not None else 1
 if a.action=='stop':
  if pid is None:print('该队列没有运行中的进程。');return 0
  os.kill(pid,signal.SIGTERM);print('已请求队列安全停止。未完成的一轮不算完成；重新启动会从上个完整轮次续跑。');return 0
 state=a.queue_dir/'state.json'
 print(json.dumps({'verified_running_pid':pid,'state':json.loads(state.read_text(encoding='utf-8')) if state.exists() else '尚无state.json'},ensure_ascii=False,indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
