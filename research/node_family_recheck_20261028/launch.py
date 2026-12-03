from pathlib import Path
import os,sys,json,subprocess,time,fcntl
ROOT=Path('__COT_PRIVATE_TEXT_00000__');HERE=ROOT/'research/node_family_recheck_20261028';OUT=ROOT/'outputs/node_family_recheck_20261028'
def main():
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'.scheduler.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=json.loads((HERE/'manifest.json').read_text())['jobs'];done=set();active={};failed=[];streams=[]
    for j in jobs:
        if (OUT/j['id']/'COMPLETE.json').exists():done.add(j['id'])
    while len(done)<len(jobs):
        for gpu,(j,proc) in list(active.items()):
            code=proc.poll()
            if code is None:continue
            del active[gpu]
            if code==0 and (OUT/j['id']/'COMPLETE.json').exists():done.add(j['id'])
            else:failed.append(dict(id=j['id'],returncode=code))
        status=dict(total=len(jobs),completed=sorted(done),failed=failed,active={str(g):dict(id=j['id'],pid=p.pid) for g,(j,p) in active.items()})
        tmp=OUT/'status.writing';tmp.write_text(json.dumps(status,indent=2));tmp.replace(OUT/'status.json')
        if failed:raise RuntimeError('Worker failed; new dispatch stopped, other running workers untouched')
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        free={int(v[0]) for l in raw.splitlines() if(v:=l.split(',')) and int(v[1])<256 and int(v[2])<5}-set(active)
        busy={j['id'] for j,p in active.values()}
        for gpu in sorted(free):
            j=next((j for j in jobs if j['id'] not in done|busy),None)
            if j is None:break
            stream=(OUT/(j['id'].replace('/','__')+'.log')).open('a');streams.append(stream)
            cmd=[sys.executable,str(HERE/'run.py'),'--gpu',str(gpu),'--job',j['id']]
            if (OUT/j['id']/'checkpoints/latest.pt').exists():cmd.append('--resume')
            env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','TORCHINDUCTOR_COMPILE_THREADS':'2'}
            proc=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,env=env)
            active[gpu]=(j,proc);busy.add(j['id']);print(json.dumps(dict(start=j['id'],gpu=gpu,pid=proc.pid)),flush=True)
        if len(done)<len(jobs):time.sleep(15)
    (OUT/'COMPLETE.json').write_text(json.dumps(dict(jobs=len(done))))
if __name__=='__main__':main()
