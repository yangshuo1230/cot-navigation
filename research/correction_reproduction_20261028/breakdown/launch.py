"""Schedule frozen-model analysis on idle GPUs; no training or checkpoint writes."""
import json,os,subprocess,sys,time
from pathlib import Path
P=Path(__file__).resolve().parent;ROOT=P.parents[2]


def main():
    jobs=[(arm,s) for arm in ['correction','matched_clean','original_clean'] for s in range(4)]
    running={};done=[];failed=[];pending=list(jobs)
    (P/'logs').mkdir(exist_ok=True)
    while pending or running:
        for gpu,(job,proc,log) in list(running.items()):
            code=proc.poll()
            if code is not None:
                log.close();del running[gpu]
                (failed if code else done).append(list(job))
                print('EXIT',job,code,flush=True)
        free=[]
        for row in subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines():
            gpu,mem,util=map(int,row.split(','))
            if gpu not in running and mem<256 and util<10:free.append(gpu)
        for gpu in free:
            if not pending:break
            job=pending.pop(0);arm,seed=job
            dest=P/'results'/f'{arm}_s{seed}.json'
            if dest.exists() and json.loads(dest.read_text()).get('finished'):
                done.append(list(job));continue
            log=(P/'logs'/f'{arm}_s{seed}.log').open('a')
            cmd=[sys.executable,str(P/'run.py'),'--arm',arm,'--seed',str(seed),'--gpu',str(gpu)]
            proc=subprocess.Popen(cmd,cwd=ROOT,env={**os.environ,'PYTHONUNBUFFERED':'1'},stdout=log,stderr=subprocess.STDOUT)
            running[gpu]=(job,proc,log);print('START',job,gpu,proc.pid,flush=True)
        status=dict(completed=done,failed=failed,pending=pending,
            running={gpu:dict(job=list(job),pid=proc.pid) for gpu,(job,proc,_) in running.items()})
        (P/'status.json').write_text(json.dumps(status,indent=2))
        if pending or running:time.sleep(5)
    return int(bool(failed))


if __name__=='__main__':raise SystemExit(main())
