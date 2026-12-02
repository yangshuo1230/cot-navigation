"""Replace only our queue coordinators; keep every live training PID untouched."""
import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from cot_navigation.data.shards import atomic_json
OUT=ROOT/'outputs/dfs_n64_short300k_20261122';HERE=Path(__file__).parent
def argv(pid):
 try:return (Path('/proc')/str(pid)/'cmdline').read_bytes().decode().split('\0')
 except FileNotFoundError:return []
def main():
 p=argparse.ArgumentParser();p.add_argument('--host',type=int,required=True,choices=[0,1]);a=p.parse_args()
 selected=json.load(open(OUT/f'host{a.host}_jobs.json'));assert selected['host']['hostname']==os.uname().nodename
 configs={j['config'] for j in selected['jobs']};controls={};workers={}
 for proc in Path('/proc').iterdir():
  if not proc.name.isdigit():continue
  try:
   if proc.stat().st_uid!=os.getuid():continue
   args=argv(proc.name)
   for name in ('pipeline.py','run_queue.py'):
    if str(HERE/name) in args and '--host' in args and args[args.index('--host')+1]==str(a.host):
     assert name not in controls,'multiple coordinators found';controls[name]=int(proc.name)
   if 'cot_navigation.cli' in args and 'train' in args and '--config' in args:
    config=args[args.index('--config')+1]
    if config in configs:workers[int(proc.name)]=config
  except FileNotFoundError:continue
 assert set(controls)=={'pipeline.py','run_queue.py'} and workers
 q=controls['run_queue.py'];os.kill(q,signal.SIGSTOP)
 try:
  state=json.load(open(OUT/f'formal_queue_host{a.host}/status.json'))
  recorded={int(x['pid']):x['config'] for x in state['running'].values() if argv(x['pid'])}
  assert recorded==workers,'worker snapshot changed; retry handoff after next status update'
  evidence=dict(time=time.time(),host=a.host,old_controls=controls,workers=workers,previous_status=state,operation='replace coordinators only; retain every training PID')
  receipt=OUT/f'queue_handoff_host{a.host}_{time.time_ns()}.json';atomic_json(receipt,evidence)
  os.kill(controls['pipeline.py'],signal.SIGTERM)
  os.kill(q,signal.SIGTERM)
 finally:
  try:os.kill(q,signal.SIGCONT)
  except ProcessLookupError:pass
 for _ in range(100):
  if all(not any(str(HERE/name)==v for v in argv(pid)) for name,pid in controls.items()):break
  time.sleep(.1)
 else:raise RuntimeError('old coordinator still alive; no duplicate started')
 ended=[pid for pid,config in workers.items() if config not in argv(pid)]
 if ended:print('Workers ended independently during handoff; new queue will inspect checkpoints:',ended,flush=True)
 subprocess.run([sys.executable,str(HERE/'pipeline.py'),'--host',str(a.host),'--background','--adopt'],check=True)
 print('HANDOFF_PRESERVED',len(workers),'training processes; receipt',receipt,flush=True)
if __name__=='__main__':main()
