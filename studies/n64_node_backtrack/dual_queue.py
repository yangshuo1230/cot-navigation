"""Place compatible Node jobs on the same GPU using the formal training queue."""
import argparse
import contextlib
import fcntl
import os
from pathlib import Path
import signal
import sys
import time
from matrix import ROOT, OUT, read, atomic_json

sys.path[:0]=[str(ROOT/'studies/n64_clean'),str(ROOT/'studies/n64_extension')]
import run_queue
import storage_recovery
from cot_navigation.runtime.envcheck import compute_apps


class Placement:
    def __init__(self,host):
        self.host=host

    def physical(self,slot):
        return int(slot)%8

    def resident(self,slot,running):
        return running.get((slot+8)%16)

    def released_gpus(self):
        q=ROOT/'outputs/dfs_n64_extend_20261124'/f'test_queue_host{self.host}'/'status.json'
        d=read(q)
        if d['pending']:
            return set()
        return set(range(8)).difference(map(int,d['running']))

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

    def select(self,slot,running,pending):
        other=self.resident(slot,running)
        if other is None:return 0
        family,_,depth,_,pool=other['job'].name.split('/')
        def priority(index):
            f,_,d,_,p=pending[index].name.split('/')
            return (d!=depth,f!=family,p!=pool)
        return min(range(len(pending)),key=priority,default=None)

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


def old_dispatchers(h):
    targets={}
    wanted={f'studies/n64_node_backtrack/{s}.py'.encode():s for s in ['train_matrix','complete_settings']}
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid!=os.getuid():continue
            args=(proc/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
            if len(args)==4 and args[1]==b'-u' and args[2] in wanted and args[3]==str(h).encode() and (proc/'cwd').resolve()==ROOT:
                targets[int(proc.name)]=wanted[args[2]]
        except (PermissionError,FileNotFoundError,ProcessLookupError):pass
    return targets


def adopt_old_queue(h):
    state=read(OUT/f'formal_queue_host{h}/status.json')
    assert not (OUT/'PAUSED_BY_USER.json').exists()
    jobs=read(OUT/f'all_host{h}_jobs.json')['jobs']
    configs={j['config'].encode() for j in jobs}
    live={}
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid!=os.getuid():continue
            args=(proc/'cmdline').read_bytes().split(b'\0')
            if b'cot_navigation.cli' in args and b'train' in args:
                matched=configs.intersection(args)
                if matched:live[int(proc.name)]=matched.pop().decode()
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass
    expected={i['pid']:i['config'] for i in state['running'].values()}
    assert expected==live,(expected,live)
    targets=old_dispatchers(h)
    assert sorted(targets.values())==['complete_settings','train_matrix'],targets
    atomic_json(OUT/f'placement_transition_h{h}.json',dict(time=time.time(),training=expected,coordinators=targets))
    # Do not signal process groups: running trainer children are adopted by PID.
    for pid,name in sorted(targets.items(),key=lambda kv:kv[1]!='complete_settings'):
        with contextlib.suppress(ProcessLookupError):os.kill(pid,signal.SIGTERM)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('host',type=int);ap.add_argument('--transition',action='store_true')
    a=ap.parse_args();h=a.host
    assert os.uname().nodename==read(OUT/'manifest_all.json')['hosts'][h]['hostname']
    assert hasattr(run_queue,'placement')
    rules=read(OUT/'placement_policy.json')
    assert rules['scope']=='formal_matrix' and rules['max_jobs_per_gpu']==2
    specs=read(OUT/f'all_host{h}_jobs.json')
    assert len(specs['jobs'])==72 and all(Path(j['config']).is_file() for j in specs['jobs'])
    assert all(j['name'].split('/')[1]=='dfs_nodes_backtrack' for j in specs['jobs'])
    with (OUT/f'placement_h{h}.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.transition:adopt_old_queue(h)
        with (OUT/f'host{h}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            atomic_json(OUT/f'host{h}_jobs.json',specs)
            run_queue.OUT=storage_recovery.OUT=OUT
            save=run_queue.atomic_json
            run_queue.atomic_json=lambda path,v:storage_recovery.retry_write(save,path,v)
            run_queue.storage_exit=storage_recovery.storage_exit
            run_queue.placement=Placement(h)
            os.environ.update(COT_N64_COMPILER_SCRATCH=str(Path('/dev/shm')/f'cot-n64-backtrack-{os.getuid()}-h{h}'),NUMPY_MADVISE_HUGEPAGE='0')
            sys.argv=[__file__,'--host',str(h),'--phase','formal','--adopt']
            run_queue.main()


if __name__=='__main__':main()
