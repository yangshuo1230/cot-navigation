"""Two-host, CPU-only preparation. Never launches a training command."""
import argparse,concurrent.futures,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/n64_short_preparation_20261122'
def jobs():
 return [(f,n) for f in ('simple','hard') for n in (16,24,36,48,64,80,100)]+[(f,n) for f in ('layered','layered_dense','random','random_dense') for n in (64,100)]
def run(job):
 f,n=job;log=OUT/f'{f}_n{n}.log';status=OUT/f'{f}_n{n}.status.json'
 command=[sys.executable,str(Path(__file__).with_name('prepare.py')),'--family',f,'--n',str(n)]
 with log.open('a',buffering=1) as h:
  status.write_text(json.dumps({'phase':'running','host':os.uname().nodename,'pid':os.getpid(),'started':time.time()}))
  try:
   subprocess.run(command,stdout=h,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
   pools=['large','small','medium'] if f in ('simple','hard') and n in (16,36,64) else ['large']
   for pool in pools:subprocess.run(command+['--cache','--pool',pool],stdout=h,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
   status.write_text(json.dumps({'phase':'complete','host':os.uname().nodename,'finished':time.time()}))
   return {'family':f,'n':n,'phase':'complete'}
  except Exception as e:
   status.write_text(json.dumps({'phase':'failed','error':str(e)}));raise
def main():
 p=argparse.ArgumentParser();p.add_argument('--host',type=int,choices=[0,1],required=True);p.add_argument('--workers',type=int,default=2);p.add_argument('--job');a=p.parse_args();OUT.mkdir(exist_ok=True)
 items=jobs()[a.host::2]
 if a.job:items=[j for j in items if f'{j[0]}:{j[1]}'==a.job];assert items,'job not assigned to host'
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
  for result in pool.map(run,items):print(json.dumps(result),flush=True)
if __name__=='__main__':main()
