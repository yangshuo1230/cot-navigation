"""Share the two N64 hosts with the existing evaluation; resume the standard trainer queue."""
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path
from matrix import OUT, ROOT, PROTOCOL, read

sys.path[:0]=[str(ROOT/'studies/n64_clean'),str(ROOT/'studies/n64_extension')]
import run_queue
import storage_recovery

h=int(sys.argv[1])
old=ROOT/'outputs/dfs_n64_extend_20261124'/f'test_queue_host{h}'
ready_file=OUT/f'handoff_h{h}.json'
pause=old/'PAUSE'
marker=f'{OUT.name} host {h} temporary GPU handoff\n'
gpus=run_queue.idle_gpus
required=[ROOT/'data/n64_short_v1'/f'{f}_n{n}_{pool}'/'prepared'
          for f,pool in [('hard','small'),('hard','medium'),('hard','large'),('simple','large')]
          for n in (16,36,64)]


def cache_ready(paths):
    return all(any(p.glob(f'scale_{PROTOCOL}_*.audit.json')) for p in paths)


def eval_done():
    state=read(old/'status.json')
    return len(state['completed'])==state['total'] and not state['running']


def release():
    if pause.is_file() and pause.read_text()==marker:
        pause.unlink()


def guard():
    # If the parent or queue exits during handoff, restore dispatch on the old queue.
    deadline=time.monotonic()+300
    try:
        while time.monotonic()<deadline:
            if not pause.exists() or pause.read_text()!=marker:return
            if ready_file.exists():
                selected=read(ready_file)['gpus']
                if selected and all(r['memory_used_mb']>=1024 for r in gpus() if r['index'] in selected):
                    return
            time.sleep(2)
    finally:
        release()


def handoff():
    if eval_done() or ready_file.exists():return
    try:
        with pause.open('x') as f:f.write(marker)
    except FileExistsError:return
    subprocess.Popen([sys.executable,__file__,str(h),'guard'],start_new_session=True)
    try:
        while pause.exists() and pause.read_text()==marker:
            state=read(old/'status.json')
            if state['paused']:
                avail=[r['index'] for r in gpus() if run_queue.available(r) and str(r['index']) not in state['running']]
                if avail:
                    run_queue.atomic_json(ready_file,dict(gpus=avail[:2],time=time.time()))
                    return
            time.sleep(2)
    except BaseException:
        release()
        raise


def inventory():
    rows=gpus()
    if eval_done() and cache_ready(required):return rows
    allowed=set()
    if ready_file.exists() and pause.exists() and pause.read_text()==marker and read(old/'status.json')['paused']:
        allowed=set(read(ready_file)['gpus'])
    # The second inventory call in run_queue still expects every GPU index.
    return [dict(r,idle=r['idle'] and r['index'] in allowed) for r in rows]


if __name__=='__main__':
    if sys.argv[2:]==['guard']:
        guard()
    else:
        with (OUT/f'host{h}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert os.uname().nodename==read(OUT/'manifest.json')['hosts'][h]['hostname']
            while not cache_ready(required[:3]):time.sleep(5)
            run_queue.OUT=storage_recovery.OUT=OUT
            storage_recovery.probe()
            # Reuse the existing quota/IO retry and milestone-preserving resume logic.
            save=run_queue.atomic_json
            run_queue.atomic_json=lambda path,value:storage_recovery.retry_write(save,path,value)
            run_queue.storage_exit=storage_recovery.storage_exit
            scratch=Path('/dev/shm')/f'cot-n64-backtrack-{os.getuid()}-h{h}'
            scratch.mkdir(mode=0o700,exist_ok=True)
            assert not scratch.is_symlink() and scratch.stat().st_uid==os.getuid()
            os.environ.update(COT_N64_COMPILER_SCRATCH=str(scratch),NUMPY_MADVISE_HUGEPAGE='0')
            run_queue.atomic_json(OUT/'readiness.json',dict(ready_for_lr_selection=True,paired_lr=True))
            handoff()
            run_queue.idle_gpus=inventory
            sys.argv=[__file__,'--host',str(h),'--phase','formal','--adopt']
            try:run_queue.main()
            finally:release()
