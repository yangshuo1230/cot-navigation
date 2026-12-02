"""Queue both milestones as soon as the producing model completes training."""
import os
import sys
from matrix import OUT,ROOT,read,atomic_json
sys.path.insert(0,str(ROOT/'studies/n64_clean'))
import eval_queue

def make_plan():
    source=read(ROOT/'outputs/dfs_n64_short300k_20261122/evaluation_plan.json')
    retained={f'{fam}_n{n}' for fam in ['simple','hard'] for n in [64,80,100]}
    panels=[p for p in source['panels'] if p['name'] in retained]
    panels.extend(read(ROOT/'outputs/dfs_hard_n120_20261129/evaluation_plan.json')['panels'])
    assert len(panels)==7
    for p in panels:assert read(ROOT.joinpath(p['root'],'manifest.json'))['splits']['test']['count']==1024
    atomic_json(OUT/'evaluation_plan.json',dict(source,panels=panels,base_global_steps=[60000,300000],structure_global_steps=[]))

if __name__=='__main__':
    if sys.argv[1]=='plan':
        make_plan()
    else:
        h=int(sys.argv[1]);assert os.uname().nodename==read(OUT/'manifest.json')['hosts'][h]['hostname']
        original=eval_queue.idle_gpus
        from cot_navigation.runtime.launch import idle_gpus as inventory
        from cot_navigation.runtime.envcheck import compute_apps
        from pathlib import Path
        completed=set()
        def released():
            status=OUT/f'formal_queue_host{h}/status.json'
            if not status.exists():return []
            s=read(status)
            completed.clear();completed.update(s['completed'])
            lease=OUT/f'eval_cards_h{h}.json'
            if s['paused'] or (OUT/'PAUSED_BY_USER.json').exists() or not lease.exists() or not completed:return []
            allowed=set(read(lease)['cards'])-({1} if h==0 else set())
            if not allowed:return []
            idle=set(original())
            apps=compute_apps()
            slots=[]
            for row in inventory():
                g=row['index']
                if g not in allowed:continue
                residents=[r for r in s['running'].values() if r['gpu']==g]
                if not residents and g in idle:
                    slots.append(g)
                elif len(residents)==1 and row['memory_free_mb']>=32768:
                    resident=residents[0]
                    proc=Path('/proc')/str(resident['pid'])
                    try:
                        ours=proc.stat().st_uid==os.getuid() and resident['config'].encode() in (proc/'cmdline').read_bytes().split(b'\0')
                    except (FileNotFoundError,ProcessLookupError):
                        ours=False
                    if ours and len([a for a in apps if a['uuid']==row['uuid']])==1:slots.append(g)
            return slots
        select=eval_queue.tasks_for
        eval_queue.tasks_for=lambda m,p,h:[t for t in select(m,p,h) if t['step'] in p['base_global_steps']]
        eval_queue.task_ready=lambda t:t['job'] in completed and (Path(t['output'])/'checkpoints'/f"milestone_{t['step']:08d}.pt").is_file()
        eval_queue.idle_gpus=released
        eval_queue.OUT=OUT
        os.environ.update(COT_N64_EVAL_OUTPUT=str(OUT),COT_N64_COMPILER_SCRATCH=str(OUT/f'compiler_h{h}'),
                          CUBLAS_WORKSPACE_CONFIG=':4096:8',TORCHINDUCTOR_COMPILE_THREADS='1')
        sys.argv=['eval_queue','--host',str(h)]
        eval_queue.main()
