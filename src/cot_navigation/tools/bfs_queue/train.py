"""Resumable independent jobs; recheck GPU occupancy before every launch."""
import argparse,json,os,sys,time,subprocess,shutil
from pathlib import Path
from cot_navigation.tools.artifacts import artifact_path
from . import jobs as scheduler
from .jobs import ROOT
from cot_navigation.tools.launch import idle_gpus
from cot_navigation.data.reachability.shards import atomic_json
PROC=Path('/proc')


def available(row):
 return row['idle'] and row['memory_used_mb']<1024 and row['util']==0

def completion_ready(job):
 # Completed cohorts retain the final milestone after removing the rolling copy.
 if not scheduler.job_complete(job, allow_final_milestone=True):return False
 cfg=scheduler.load_config([job.config]);reports=[]
 for kind,interval in [('teacher_forced',cfg.train.eval_interval),('free',cfg.train.free_eval_interval or cfg.train.eval_interval)]:
  if interval and job.steps%interval==0:reports.append(job.output/'eval'/f'{kind}_{job.steps:08d}.json')
 if cfg.train.evaluate_previous_stage and job.steps in cfg.train.scale_stage_ends:
  reports += [job.output/'eval'/f'panel_{job.steps:08d}_{Path(root).name}.json' for root in cfg.train.scale_roots]
 for path in reports:
  try:
   report=json.loads(path.read_text())
   if report.get('step')!=job.steps or report.get('overall',{}).get('n',0)<=0:return False
  except (OSError,ValueError):return False
 return True

class AdoptedProcess:
 def __init__(self,pid,job,gpu):
  self.pid=pid;self.job=job;proc=PROC/str(pid)
  assert proc.stat().st_uid==os.getuid(),'refuse another user process'
  assert str(job.config).encode() in proc.joinpath('cmdline').read_bytes().split(b'\0'),'PID/config mismatch'
  assert f'CUDA_VISIBLE_DEVICES={gpu}'.encode() in proc.joinpath('environ').read_bytes().split(b'\0'),'PID/GPU mismatch'
 def poll(self):
  try:
   proc=PROC/str(self.pid)
   if str(self.job.config).encode() in proc.joinpath('cmdline').read_bytes().split(b'\0') and '\nState:\tZ' not in '\n'+proc.joinpath('status').read_text():return None
  except FileNotFoundError:pass
  return 0 if completion_ready(self.job) else 1

def archive_compile_failure(job, root):
 """Preserve an identified infrastructure failure before restarting its seed."""
 log=job.output/'train.log'
 if not log.exists() or list((job.output/'checkpoints').glob('*.pt')):return None
 message=log.read_text(errors='replace')
 if 'JSONDecodeError' not in message or 'autotune_cache.py' not in message:return None
 assert job.output.resolve().is_relative_to(root.resolve())
 archive=root/'failed_attempts'/(job.name.replace('/','__')+'__'+str(time.time_ns()))
 archive.parent.mkdir(exist_ok=True);job.output.rename(archive)
 return dict(job=job.name,archive=str(archive),reason='corrupt shared autotune JSON; no recoverable checkpoint; restart identical seed and exposure')

def main(argv, *, root, placement, storage_exit, write_status, environment):
 OUT=root
 p=argparse.ArgumentParser();p.add_argument('--host',type=int,required=True,choices=[0,1]);p.add_argument('--phase',choices=['calibration','formal'],required=True);p.add_argument('--adopt',action='store_true');a=p.parse_args(argv)
 assert json.load(open(OUT/'authorization.json'))['training_authorized']
 assert json.load(open(OUT/'readiness.json'))['ready_for_lr_selection']
 manifest=json.load(open(OUT/'manifest.json'));assert os.uname().nodename==manifest['hosts'][a.host]['hostname']
 if a.phase=='formal':
  assert not (OUT/'PAUSED_BY_USER.json').exists()
  lr=json.load(open(OUT/'lr_selection.json'))['selected_lr']
  specs=json.load(open(OUT/f'host{a.host}_jobs.json'))['jobs']
  for s in specs:
   cfg=scheduler.load_config([s['config']]);assert cfg.train.lr==cfg.train.min_lr==lr
 else:
  specs=[j for i,j in enumerate(json.load(open(OUT/'calibration_plan.json'))['jobs']) if (i//2)%2==a.host]
 jobs=[scheduler.Job(s['name'],artifact_path(s['config']),[],artifact_path(scheduler.load_config([s['config']]).output_dir),s['steps']) for s in specs]
 out=OUT/f'{a.phase}_queue_host{a.host}';out.mkdir(exist_ok=True)
 with scheduler.file_lock(out/'.lock',blocking=False):
  status_path=out/'status.json';previous=json.load(open(status_path)) if status_path.exists() else {}
  running={};done=set();failed={};attempts=previous.get('attempts',{});pending=[];recovery=previous.get('recovery',[]);lookup={j.name:j for j in jobs};adopted=set()
  for gpu,item in previous.get('running',{}).items():
   proc=PROC/str(item['pid'])/'cmdline'
   if proc.exists() and item['config'].encode() in proc.read_bytes():
    if not a.adopt:raise RuntimeError('Previous training child still alive; explicit --adopt required')
    j=lookup[item['job']];assert str(j.config)==item['config']
    running[int(gpu)]={'job':j,'proc':AdoptedProcess(item['pid'],j,item.get('gpu',gpu)),'log':(j.output/'train.log').open('a')};adopted.add(j.name)
    print('ADOPTED',j.name,'GPU',gpu,'PID',item['pid'],flush=True)
  for j in jobs:
   if j.name in adopted:continue
   if completion_ready(j):done.add(j.name)
   elif attempts.get(j.name,0)>=3:failed[j.name]=previous.get('failed',{}).get(j.name,{'error':'retry limit reached'})
   else:
    event=archive_compile_failure(j, OUT)
    if event:recovery.append(event);print('RECOVER_INFRASTRUCTURE_FAILURE',event,flush=True)
    pending.append(j)
  retry_names=set(previous.get('failed',{}));pending.sort(key=lambda j:j.name not in retry_names)
  scratch=Path(environment.get('COT_N64_COMPILER_SCRATCH',OUT/f'runtime_host{a.host}'));scratch.mkdir(exist_ok=True)
  env={**environment,'PYTHONPATH':str(ROOT/'src'),'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','TORCHINDUCTOR_COMPILE_THREADS':'2','TORCHINDUCTOR_CACHE_DIR':str(scratch/'inductor'),'TRITON_CACHE_DIR':str(scratch/'triton')}
  while pending or running:
   for gpu,item in list(running.items()):
    code=item['proc'].poll()
    if code is None:continue
    item['log'].close();j=item['job'];del running[gpu]
    complete=code==0 and completion_ready(j)
    if code and storage_exit is not None and storage_exit(j,item.get('log_offset',0)):
     attempts[j.name]=max(0,attempts[j.name]-1);pending.insert(0,j);print('RETRY_STORAGE',j.name,flush=True);continue
    if complete:done.add(j.name);print('FINISHED',j.name,flush=True)
    elif attempts[j.name]<3 and (j.output/'checkpoints/latest.pt').exists():pending.append(j);print('RETRY_FROM_CHECKPOINT',j.name,code,flush=True)
    else:
     event=archive_compile_failure(j, OUT) if attempts[j.name]<3 else None
     if event:recovery.append(event);pending.insert(0,j);print('RETRY_INFRASTRUCTURE_FAILURE',event,flush=True)
     else:failed[j.name]={'exit_code':code,'log':str(j.output/'train.log')};print('FAILED',j.name,code,flush=True)
   paused=(OUT/'PAUSED_BY_USER.json').exists();disk_free=shutil.disk_usage(OUT).free
   if pending and not paused and disk_free>500*1024**3 and os.statvfs(OUT).f_favail>100000:
    slots=placement.slots(running) if placement else [r['index'] for r in idle_gpus() if available(r) and r['index'] not in running]
    for slot in slots:
     if not pending:break
     gpu=placement.physical(slot) if placement else slot
     index=placement.select(slot,running,pending) if placement else 0
     if index is None:continue
     j=pending.pop(index);checkpoint=j.output/'checkpoints/latest.pt'
     if not checkpoint.exists() and j.output.exists() and any(j.output.iterdir()) and not scheduler.initialization_only(j.output):
      failed[j.name]={'error':'records without checkpoint; manual inspection required'};continue
     inventory=next(r for r in idle_gpus() if r['index']==gpu)
     allowed=placement.allowed(slot,running,j,inventory) if placement else available(inventory)
     if not allowed:pending.insert(index,j);continue
     j.output.mkdir(parents=True,exist_ok=True);log=(j.output/'train.log').open('a')
     log_offset=os.fstat(log.fileno()).st_size
     proc=subprocess.Popen(j.command(checkpoint if checkpoint.exists() else None),cwd=environment.get("COT_ARTIFACT_ROOT", ROOT),env={**env,**({'TORCHINDUCTOR_CACHE_DIR':str(scratch/f'g{gpu}/inductor'),'TRITON_CACHE_DIR':str(scratch/f'g{gpu}/triton')} if environment.get('COT_N64_EVAL_OUTPUT') else {}),'CUDA_VISIBLE_DEVICES':str(gpu)},stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
     with (out/'dispatches.jsonl').open('a') as receipts:
      receipts.write(json.dumps(dict(time=time.time(),hostname=os.uname().nodename,phase=a.phase,job=j.name,config=str(j.config),pid=proc.pid,gpu=inventory,resume_from=str(checkpoint) if checkpoint.exists() else None))+'\n')
     attempts[j.name]=attempts.get(j.name,0)+1;running[slot]={'job':j,'proc':proc,'log':log,'log_offset':log_offset};print('STARTED',j.name,'GPU',gpu,'PID',proc.pid,flush=True)
   write_status(status_path,dict(phase=a.phase,host=a.host,completed=sorted(done),failed=failed,recovery=recovery,attempts=attempts,pending=[j.name for j in pending],running={str(g):dict(job=i['job'].name,pid=i['proc'].pid,config=str(i['job'].config),gpu=placement.physical(g) if placement else g) for g,i in running.items()},paused=paused,disk_free_bytes=disk_free,updated=time.time()))
   if pending or running:time.sleep(10)
  write_status(status_path,dict(phase=a.phase,host=a.host,completed=sorted(done),failed=failed,recovery=recovery,attempts=attempts,pending=[],running={},paused=(OUT/'PAUSED_BY_USER.json').exists(),disk_free_bytes=shutil.disk_usage(OUT).free,updated=time.time()))
  if failed:raise SystemExit(1)

