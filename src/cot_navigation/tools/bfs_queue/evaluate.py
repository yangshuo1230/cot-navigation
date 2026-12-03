"""Two-host resumable evaluation queue, one process per idle GPU, no training."""
import argparse, fcntl, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
from cot_navigation.tools.artifacts import artifact_path

from .jobs import ROOT
def save(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)
def idle_gpus():
    s=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return [int(a) for a,b,c in (l.split(',') for l in s.splitlines()) if int(b)<256 and int(c)<5]
def tasks_for(manifest,plan,host):
    order=[300000,40000,120000,50000,60000,80000,160000,220000]
    return [dict(job=j['name'],step=step,output=j['output']) for step in sorted(plan['base_global_steps'], key=lambda n: (order.index(n) if n in order else len(order), -n)) for j in manifest['jobs'] if j['host']==host]
def task_ready(t):return (artifact_path(t['output'])/'checkpoints'/f"milestone_{t['step']:08d}.pt").exists()
def tid(t):return t['job'].replace('/','__')+f"__{t['step']}"
def panel_count(plan,step):return sum(p['kind']=='basic' or step in plan['structure_global_steps'] for p in plan['panels'])
def main(argv, *, root, cards, ready_to_evaluate, environment):
    OUT=root
    ap=argparse.ArgumentParser();ap.add_argument('--host',type=int,choices=[0,1],required=True);a=ap.parse_args(argv)
    q=OUT/f'test_queue_host{a.host}';q.mkdir(exist_ok=True);(q/'logs').mkdir(exist_ok=True)
    lock=(q/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=json.loads((OUT/'manifest.json').read_text());plan=json.loads((OUT/'evaluation_plan.json').read_text())
    tasks=tasks_for(manifest,plan,a.host)
    identity=hashlib.sha256(json.dumps([tasks,plan],sort_keys=True).encode()).hexdigest()
    state_path=q/'status.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else dict(identity=identity,completed=[],failed={},attempts={})
    assert state['identity']==identity,'queue plan changed'
    # The lock FD is inherited by workers. A scheduler restart cannot overlap its children.
    running={};state['running']={}
    print('QUEUE_START',a.host,len(tasks),flush=True)
    while True:
        for gpu,(p,t,log) in list(running.items()):
            rc=p.poll()
            if rc is None:continue
            log.close();key=tid(t);del running[gpu]
            receipt_dir=OUT/'evaluations'/t['job']/f"step_{t['step']:08d}"
            n=len(list(receipt_dir.glob('receipt_*.json')))
            if rc==0 and n==panel_count(plan,t['step']):
                state['completed'].append(key);print('COMPLETE',key,flush=True)
            else:
                state['failed'][key]=dict(returncode=rc,receipts=n,attempts=state['attempts'][key])
                print('FAILED',key,rc,n,flush=True)
        active={tid(t) for _,t,_ in running.values()}
        pending=[t for t in tasks if tid(t) not in state['completed'] and tid(t) not in active and state['attempts'].get(tid(t),0)<2]
        paused=(q/'PAUSE').exists() or shutil.disk_usage(OUT).free<100*1024**3
        if not paused:
            for gpu in cards():
                if gpu in running:continue
                ready=next((t for t in pending if ready_to_evaluate(t)),None)
                if ready is None:break
                pending.remove(ready);key=tid(ready);state['attempts'][key]=state['attempts'].get(key,0)+1
                state['failed'].pop(key,None)
                log=(q/'logs'/f"{key}.attempt{state['attempts'][key]}.log").open('w')
                env=environment.copy();env.update(NUMPY_MADVISE_HUGEPAGE='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1',CUDA_VISIBLE_DEVICES=str(gpu))
                cache=str(Path(environment["COT_N64_COMPILER_SCRATCH"])/f"eval_g{gpu}") if environment.get("COT_N64_COMPILER_SCRATCH") else f"/tmp/cot_n64_test_h{a.host}_g{gpu}"
                env.update(TORCHINDUCTOR_CACHE_DIR=cache+'/inductor',TRITON_CACHE_DIR=cache+'/triton')
                folder=OUT/'evaluations'/ready['job']/f"step_{ready['step']:08d}"
                cmd=[sys.executable,str(ROOT/'nav.py'),'evaluation','milestone','--queue-root',str(OUT),
                     '--job',ready['job'],'--step',str(ready['step']),'--out',str(folder)]
                if profile := manifest.get('tuning_profiles', {}).get(ready['job']):
                    cmd.extend(['--tuning-profile', str(artifact_path(OUT/profile))])
                p=subprocess.Popen(cmd,cwd=environment.get("COT_ARTIFACT_ROOT", ROOT),env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
                running[gpu]=(p,ready,log);print('LAUNCHED',gpu,p.pid,key,flush=True)
        state.update(updated=time.time(),host=a.host,total=len(tasks),paused=paused,
                     pending=[tid(t) for t in pending],running={str(g):dict(pid=p.pid,**t) for g,(p,t,_) in running.items()},disk_free_bytes=shutil.disk_usage(OUT).free)
        save(state_path,state)
        if not running and not pending:break
        time.sleep(15)
    print('QUEUE_END',len(state['completed']),len(state['failed']),flush=True)

