import os
import sys
from collections import Counter
from pathlib import Path
from matrix import ROOT,OUT,read
sys.path.extend([str(ROOT/'studies/n64_node_backtrack'),str(ROOT/'studies/n64_clean'),str(ROOT/'studies/n64_extension')])
import run_queue
import storage_recovery
from dual_queue import Placement

class BFSPlacement(Placement):
    def __init__(self,host):
        super().__init__(host)
        self.cards=set(range(8))-({1} if host==0 else set())
        self.lease_path=OUT/f'eval_cards_h{host}.json'
        self.grants=set(read(self.lease_path)['cards']) if self.lease_path.exists() else set()
        self.previous={}

    def update_grants(self,running,completed,last_wave=False):
        q=OUT/f'test_queue_host{self.host}'
        state=read(q/'status.json') if (q/'status.json').exists() else {}
        wanted={name.replace('/','__')+f'__{step}' for name in completed for step in (60000,300000)}
        active={int(g) for g in state.get('running',{})}
        waiting=wanted-set(state.get('completed',[]))-{k for k,n in state.get('attempts',{}).items() if n>=2}
        counts=Counter(self.physical(slot) for slot in running)
        eligible=self.cards-active
        if last_wave:
            grants={g for g in self.cards if counts[g]<=1}
        elif not waiting or (q/'PAUSE').exists():
            grants=set()
        else:
            grants=set(self.grants)
            recently_freed={self.physical(k) for k in self.previous if k not in running}
            for g in sorted(eligible-grants,key=lambda g:(counts[g],g not in recently_freed,g)):
                if len(grants)>=min(2,len(waiting)):break
                if counts[g]<=1:grants.add(g)
        grants=(grants|active)&self.cards
        if grants!=self.grants or not self.lease_path.exists():
            save_state(self.lease_path,dict(cards=sorted(grants)))
        self.grants=grants

    def released_gpus(self):
        return self.cards-self.grants

    def slots(self,running):
        status=OUT/f'formal_queue_host{self.host}/status.json'
        done=set(read(status)['completed']) if status.exists() else set()
        for slot,job in self.previous.items():
            if slot not in running and run_queue.completion_ready(job):done.add(job.name)
        self.update_grants(running,done)
        self.previous={slot:item['job'] for slot,item in running.items()}
        return [slot for slot in super().slots(running) if self.physical(slot) in self.released_gpus()]

    def select(self,slot,running,pending):
        other=self.resident(slot,running)
        if other is None:return 0
        _,proto,depth,_,_=other['job'].name.split('/')
        def priority(i):
            _,p,d,_,_=pending[i].name.split('/')
            return (p=='bfs_state' and proto=='bfs_state',abs(int(d[1:])-int(depth[1:])),p=='bfs_state',i)
        return min(range(len(pending)),key=priority,default=None)

    def allowed(self,slot,running,job,gpu):
        other=self.resident(slot,running)
        if other and gpu['memory_free_mb']<32768:return False
        return self.physical(slot) in self.released_gpus() and super().allowed(slot,running,job,gpu)

if __name__=='__main__':
    h=int(sys.argv[1])
    assert os.uname().nodename==read(OUT/'manifest.json')['hosts'][h]['hostname']
    run_queue.OUT=storage_recovery.OUT=OUT
    storage_recovery.probe()
    save=run_queue.atomic_json
    save_state=lambda p,v:storage_recovery.retry_write(save,p,v)
    def publish(p,v):
        if p.name=='status.json' and not v['pending']:
            placement.update_grants({int(k):i for k,i in v['running'].items()},v['completed'],last_wave=True)
        save_state(p,v)
    run_queue.atomic_json=publish
    run_queue.storage_exit=storage_recovery.storage_exit
    placement=run_queue.placement=BFSPlacement(h)
    os.environ.update(COT_N64_COMPILER_SCRATCH=str(OUT/f'compiler_h{h}'),NUMPY_MADVISE_HUGEPAGE='0',
                      COT_N64_EVAL_OUTPUT=str(OUT))
    sys.argv=['run_queue','--host',str(h),'--phase','formal','--adopt']
    run_queue.main()
