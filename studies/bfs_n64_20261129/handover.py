"""Replace only the two BFS coordinators and adopt all existing training children."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

root=Path.cwd()
out=root/'outputs/bfs_n64_20261129'
h=sys.argv[1]
study='studies/bfs_n64_20261129/'
def read(p):return json.loads(p.read_bytes())

def inspect():
    managers={}
    children={}
    configs={j['config'] for j in read(out/f'host{h}_jobs.json')['jobs']}
    for p in Path('/proc').glob('[0-9]*'):
        try:
            if p.stat().st_uid!=os.getuid():continue
            args=(p/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
            if len(args)==4 and args[1]=='-u' and args[3]==h and (p/'cwd').resolve()==root:
                for role in ['dispatch_bfs','evaluation']:
                    if args[2]==study+role+'.py':
                        assert role not in managers
                        managers[role]=int(p.name)
            if 'cot_navigation.cli' in args and 'train' in args:
                match=set(args)&configs
                if match:children[int(p.name)]=match.pop()
        except (PermissionError,FileNotFoundError,ProcessLookupError,UnicodeDecodeError):continue
    return managers,children

managers,_=inspect()
assert set(managers)=={'dispatch_bfs','evaluation'}
for attempt in range(12):
    for pid in managers.values():os.kill(pid,signal.SIGSTOP)
    time.sleep(.15)
    current,children=inspect()
    train=read(out/f'formal_queue_host{h}/status.json')
    ev=read(out/f'test_queue_host{h}/status.json')
    if current==managers and not ev['running'] and {i['pid']:i['config'] for i in train['running'].values()}==children:break
    for pid in managers.values():os.kill(pid,signal.SIGCONT)
    time.sleep(1)
else:raise RuntimeError('queue dispatch in flight, no handover performed')

for pid in managers.values():
    os.kill(pid,signal.SIGTERM)
    os.kill(pid,signal.SIGCONT)
for pid in managers.values():
    for _ in range(100):
        p=Path('/proc')/str(pid)/'status'
        try:
            if '\nState:\tZ' in p.read_text():break
        except FileNotFoundError:break
        time.sleep(.05)
    else:raise RuntimeError('coordinator did not exit')
new={}
for role,log in [('evaluation','eval_dispatch'),('dispatch_bfs','dispatcher')]:
    with (out/f'{log}_h{h}.log').open('a') as f:
        new[role]=subprocess.Popen([sys.executable,'-u',study+role+'.py',h],cwd=root,
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1'),stdout=f,stderr=f,stdin=subprocess.DEVNULL,
            start_new_session=True).pid
receipt=dict(host=h,old=managers,new=new,train_children=children,time=time.time())
(out/f'optimization_handover_h{h}.json').write_text(json.dumps(receipt))
print(managers,new,len(children))
