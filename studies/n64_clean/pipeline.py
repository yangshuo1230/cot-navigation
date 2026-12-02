"""Run the authorized calibration, freeze common LR, then run the formal matrix."""
import argparse,json,subprocess,sys,time,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from cot_navigation.experiments.scheduler import file_lock
from cot_navigation.data.shards import atomic_json
OUT=ROOT/'outputs/dfs_n64_short300k_20261122';HERE=Path(__file__).parent
def main():
 p=argparse.ArgumentParser();p.add_argument('--host',type=int,required=True,choices=[0,1]);p.add_argument('--background',action='store_true');p.add_argument('--adopt',action='store_true');a=p.parse_args()
 if a.background:
  with (OUT/f'pipeline_host{a.host}.log').open('a') as log:
   proc=subprocess.Popen([sys.executable,str(__file__),'--host',str(a.host)]+(['--adopt'] if a.adopt else []),cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'PYTHONUNBUFFERED':'1'})
  print('PIPELINE_STARTED',a.host,proc.pid);return
 with file_lock(OUT/f'.pipeline_host{a.host}.lock',blocking=False):
  try:
   if not (OUT/'lr_selection.json').exists():
    subprocess.run([sys.executable,str(HERE/'run_queue.py'),'--host',str(a.host),'--phase','calibration'],check=True)
    print('LOCAL_CALIBRATION_COMPLETE; waiting for both hosts',flush=True)
    while True:
     states=[]
     for h in (0,1):
      path=OUT/f'calibration_queue_host{h}/status.json'
      if path.exists():states.append(json.load(open(path)))
     if any(s['failed'] for s in states):raise RuntimeError('Calibration failures require inspection; formal training blocked')
     if len(states)==2 and all(len(s['completed'])==4 and not s['running'] and not s['pending'] for s in states):break
     time.sleep(20)
    if a.host==0:subprocess.run([sys.executable,str(HERE/'freeze_lr.py')],check=True)
    else:
     while not (OUT/'lr_selection.json').exists():
      if (OUT/'pipeline_host0.failed.json').exists():raise RuntimeError('Host0 pipeline failed before LR selection')
      time.sleep(10)
   subprocess.run([sys.executable,str(HERE/'run_queue.py'),'--host',str(a.host),'--phase','formal']+(['--adopt'] if a.adopt else []),check=True)
   atomic_json(OUT/f'pipeline_host{a.host}.complete.json',dict(time=time.time()))
  except Exception as e:
   atomic_json(OUT/f'pipeline_host{a.host}.failed.json',dict(time=time.time(),error=repr(e)));raise
if __name__=='__main__':main()
