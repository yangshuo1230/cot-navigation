"""Prepared two-host launcher. Explicit pause/data/LR gates; never auto-resumes."""
import argparse,json,os,sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from cot_navigation.experiments import scheduler
from cot_navigation.runtime.launch import idle_gpus
from cot_navigation.data.provenance import digest
from cot_navigation.config import load_config,to_plain
OUT=ROOT/'outputs/dfs_n64_short300k_20261122'
def main():
 p=argparse.ArgumentParser();p.add_argument('--host',type=int,choices=[0,1],required=True);a=p.parse_args()
 if (OUT/'PAUSED_BY_USER.json').exists():raise SystemExit('Paused by user: no training started.')
 audit=json.load(open(OUT/'readiness.json'));assert audit['ready_for_lr_selection'],'data/code audit incomplete'
 lr=json.load(open(OUT/'lr_selection.json'));assert lr['selected_lr'] in [.0003,.001]
 selected=json.load(open(OUT/f'host{a.host}_jobs.json'));assert os.uname().nodename==selected['host']['hostname'],'wrong physical host'
 jobs=[]
 for j in selected['jobs']:
  cfg=load_config([j['config']]);assert cfg.train.lr==cfg.train.min_lr==lr['selected_lr'],'freeze selected LR in every config before launch'
  jobs.append(scheduler.Job(j['name'],Path(j['config']),[],Path(j['output']),j['steps']))
 hostout=OUT/f'queue_host{a.host}';hostout.mkdir(exist_ok=True)
 with scheduler.file_lock(hostout/'.launch.lock',blocking=False):
  gpus=[x['index'] for x in idle_gpus() if x['idle']]
  if not gpus:raise SystemExit('No idle GPUs; no jobs started')
  scratch=OUT/f'runtime_host{a.host}';scratch.mkdir(exist_ok=True)
  env={**os.environ,'PYTHONPATH':str(ROOT/'src'),'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','TORCHINDUCTOR_CACHE_DIR':str(scratch/'inductor'),'TRITON_CACHE_DIR':str(scratch/'triton')}
  scheduler.run_jobs(SimpleNamespace(resume=True,wait=True,share_gpus=[]),jobs,hostout,gpus,env)
if __name__=='__main__':main()
