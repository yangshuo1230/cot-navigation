import json
import os
from collections import Counter
from pathlib import Path
from cot_navigation.data.reachability.shards import atomic_json
from cot_navigation.tools.envcheck import compute_apps
from . import train as run_queue, storage

def read(path):
    return json.loads(path.read_text())

class Placement:
    def __init__(self,host):
        self.host=host

    def physical(self,slot):
        return int(slot)%8

    def resident(self,slot,running):
        return running.get((slot+8)%16)

    def slots(self,running):
        solo=[];pair=[]
        released=self.released_gpus()
        idle={r["index"] for r in run_queue.idle_gpus() if r["index"] in released and run_queue.available(r)} if released else set()
        for gpu in range(8):
            if gpu not in running and gpu+8 not in running:
                if gpu in idle:solo.append(gpu)
            elif gpu not in running or gpu+8 not in running:
                empty=gpu if gpu not in running else gpu+8
                pair.append(empty)
        return solo+pair

    def allowed(self,slot,running,job,gpu):
        if slot in running:return False
        other=self.resident(slot,running)
        if other is None:return gpu['index'] in self.released_gpus() and run_queue.available(gpu)
        meminfo=Path('/proc/meminfo').read_text().splitlines()
        available_kb=int(next(row for row in meminfo if row.startswith('MemAvailable:')).split()[1])
        if available_kb<64*1024**2:return False
        proc=Path('/proc')/str(other['proc'].pid)
        try:
            if proc.stat().st_uid!=os.getuid() or str(other['job'].config).encode() not in (proc/'cmdline').read_bytes().split(b'\0'):return False
            if f"CUDA_VISIBLE_DEVICES={gpu['index']}".encode() not in (proc/'environ').read_bytes().split(b'\0'):return False
            if not (other['job'].output/'metrics.jsonl').is_file():return False
        except (FileNotFoundError,ProcessLookupError):return False
        # GPUs also host pre-existing evaluation and external jobs; any additional
        # compute context vetoes co-location. Container and NVML PID namespaces differ.
        apps=[a for a in compute_apps() if a['uuid']==gpu['uuid']]
        return len(apps)==1 and apps[0]['used_mb']>=800 and gpu['memory_free_mb']>=16384


class BFSPlacement(Placement):
    def __init__(self,host,root):
        super().__init__(host)
        self.root=root
        self.cards=set(range(8))-({1} if host==0 else set())
        self.lease_path=self.root/f'eval_cards_h{host}.json'
        self.grants=set(read(self.lease_path)['cards']) if self.lease_path.exists() else set()
        self.previous={}
        self.steps=read(root/'evaluation_plan.json')['base_global_steps']

    def update_grants(self,running,completed,last_wave=False):
        q=self.root/f'test_queue_host{self.host}'
        state=read(q/'status.json') if (q/'status.json').exists() else {}
        wanted={name.replace('/','__')+f'__{step}' for name in completed for step in self.steps}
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
            storage.retry_write(atomic_json,self.lease_path,dict(cards=sorted(grants)))
        self.grants=grants

    def released_gpus(self):
        return self.cards-self.grants

    def slots(self,running):
        status=self.root/f'formal_queue_host{self.host}/status.json'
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

