"""Export the bounded before/after throughput and placement observations."""
from pathlib import Path
from statistics import mean
import json

root=Path('outputs/bfs_n64_20261129')
result={}
for h in (0,1):
    host={}
    for tag in ('before','expanded'):
        rows=json.loads((root/f'{tag}_h{h}.json').read_bytes())
        if tag=='expanded':
            rows=[r for r in rows if r['t']>=rows[-1]['t']-60]
        first,last=rows[0],rows[-1]
        dt=last['t']-first['t']
        cards={}
        for g in range(8):
            if h==0 and g==1:continue
            rates={}
            for job,(gpu,step,tokens) in first['jobs'].items():
                if gpu!=g or job not in last['jobs']:continue
                _,s2,t2=last['jobs'][job]
                rates[job]=[(s2-step)/dt,(t2-tokens)/dt]
            samples=[next(r for r in row['cards'] if r[0]==g) for row in rows]
            cards[g]=dict(jobs=rates,steps_s=sum(x[0] for x in rates.values()),
                tokens_s=sum(x[1] for x in rates.values()),gpu_util=mean(r[1] for r in samples),
                max_memory_mib=max(r[2] for r in samples))
        host[tag]=dict(seconds=dt,samples=len(rows),cards=cards)
    st=json.loads((root/f'formal_queue_host{h}/status.json').read_bytes())
    et=json.loads((root/f'test_queue_host{h}/status.json').read_bytes())
    receipt=json.loads((root/f'optimization_handover_h{h}.json').read_bytes())
    running={v['pid']:v['config'] for v in st['running'].values()}
    host['live']=dict(train=len(running),pending=len(st['pending']),train_failed=st['failed'],train_completed=len(st['completed']),
         adopted_pids_still_present=sum(running.get(int(pid))==cfg for pid,cfg in receipt['train_children'].items()),
         eval_total=et['total'],eval_running=len(et['running']),eval_completed=len(et['completed']),eval_failed=et['failed'])
    result[h]=host
print(json.dumps(result))
