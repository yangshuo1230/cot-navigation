"""Run each host's existing training and evaluation queues, then merge at completion."""
import argparse
import fcntl
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

from setup_matrix import LEGACY, OLD, OUT, ROOT

def read(path):
    return json.loads(path.read_text())

def run(stage,host):
    subprocess.run([sys.executable,__file__,stage,str(host)],check=True,cwd=ROOT)

def collect(host):
    from summarize_test import analyze
    plan=read(OUT/'evaluation_plan.json')
    dest=OUT/f'host{host}_evaluated.jsonl.gz'
    tmp=dest.with_suffix('.tmp')
    count=0
    with gzip.open(tmp,'wt') as w:
        for j in read(OUT/f'host{host}_jobs.json')['jobs']:
            family,protocol,depth,seed,pool=j['name'].split('/')
            for step in plan['base_global_steps']:
                for panel in plan['panels']:
                    if panel['kind']=='structure' and step not in plan['structure_global_steps']: continue
                    receipt=OUT/'evaluations'/j['name']/f'step_{step:08d}'/f"receipt_{panel['name']}.json"
                    result=analyze(receipt)
                    row=dict(job=j['name'],train_family=family,protocol=protocol,depth=int(depth[1:]),seed=int(seed[1:]),
                             pool=pool,step=step,main_iter=step-40000,panel=panel['name'],n_nodes=panel['n'],
                             test_family=panel['family'],kind=panel['kind'],**result)
                    w.write(json.dumps(row,separators=(',',':'))+'\n')
                    count+=1
    assert count==72*136
    tmp.replace(dest)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['all','train','test'])
    ap.add_argument('host',type=int,choices=[0,1])
    args=ap.parse_args()
    h=args.host
    assert os.uname().nodename==read(OUT/'manifest.json')['hosts'][h]['hostname']
    os.environ.update(NUMPY_MADVISE_HUGEPAGE='0',PYTHONUNBUFFERED='1',COT_N64_EVAL_OUTPUT=str(OUT))
    if args.stage in ('train','test'):
        scratch=Path('/dev/shm')/f'cot-n64-extend-{os.getuid()}-h{h}'
        scratch.mkdir(mode=0o700,exist_ok=True)
        assert scratch.is_dir() and not scratch.is_symlink() and scratch.stat().st_uid==os.getuid()
        os.environ['COT_N64_COMPILER_SCRATCH']=str(scratch)
    if args.stage=='train':
        import run_queue
        from storage_recovery import retry_write, storage_exit
        save_status=run_queue.atomic_json
        run_queue.atomic_json=lambda path,value:retry_write(save_status,path,value)
        run_queue.storage_exit=storage_exit
        run_queue.OUT=OUT
        sys.argv=[sys.argv[0],'--phase','formal','--host',str(h),'--adopt']
        run_queue.main()
    elif args.stage=='test':
        import eval_queue
        eval_queue.OUT=OUT
        sys.argv=[sys.argv[0],'--host',str(h)]
        eval_queue.main()
    else:
        with (OUT/f'pipeline_h{h}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            (OUT/f'pipeline_h{h}.pid').write_text(str(os.getpid()))
            from archive_cache import cache_dir
            cache=cache_dir(h)
            cache.mkdir(mode=0o700,exist_ok=True)
            assert not cache.is_symlink() and cache.stat().st_uid==os.getuid()
            with (cache/'.archive.log').open('ab') as log:
                subprocess.Popen([sys.executable,str(Path(__file__).with_name('archive_cache.py')),
                                  '--host',str(h),'--pid',str(os.getpid())],stdout=log,stderr=log,
                                 stdin=subprocess.DEVNULL,start_new_session=True)
            run('train',h)
            state=read(OUT/f'formal_queue_host{h}/status.json')
            assert len(state['completed'])==72 and not state['failed']
            run('test',h)
            state=read(OUT/f'test_queue_host{h}/status.json')
            assert len(state['completed'])==72*8 and not state['failed']
            collect(h)
            with (OUT/'publish.lock').open('a') as publish:
                fcntl.flock(publish,fcntl.LOCK_EX)
                if all((OUT/f'host{i}_evaluated.jsonl.gz').is_file() for i in (0,1)) and not (OUT/'paper_results/COMPLETE.json').exists():
                    subprocess.run([sys.executable,str(Path(__file__).with_name('figures.py'))],check=True)
