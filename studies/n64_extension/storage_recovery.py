"""Checkpoint-preserving recovery for the N64 extension cohort."""
import errno
import fcntl
import json
import os
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

from setup_matrix import OUT
from cot_navigation.data.shards import atomic_json

STORAGE_ERRORS = {errno.ENOSPC, errno.EDQUOT, errno.EIO}

def retry_write(write, *args):
    while True:
        try:
            return write(*args)
        except OSError as e:
            if e.errno not in STORAGE_ERRORS:
                raise
            time.sleep(60)

def probe():
    with tempfile.TemporaryFile(dir=OUT) as f:
        f.write(os.urandom(8*1024*1024))
        f.flush()
        os.fsync(f.fileno())

def storage_exit(job, offset):
    with (job.output/'train.log').open('rb') as f:
        f.seek(max(offset, os.fstat(f.fileno()).st_size-65536))
        tail=f.read()
    if not any(x in tail for x in (b'No space left on device',b'Disk quota exceeded',b'Input/output error',b'PytorchStreamWriter failed writing file')):
        return False
    time.sleep(60)
    retry_write(probe)
    if not (job.output/'checkpoints/latest.pt').exists():
        archive=OUT/'storage_recovery'/'later_failures'/str(time.time_ns())/job.name
        archive.parent.mkdir(parents=True,exist_ok=True)
        job.output.rename(archive)
    return True

def recover(host):
    import torch
    jobs=json.loads((OUT/f'host{host}_jobs.json').read_text())['jobs']
    run_dir=OUT/f'formal_queue_host{host}'
    archive=OUT/'storage_recovery'/f'host{host}_{time.time_ns()}'
    archive.mkdir(parents=True)
    receipts={}
    with (OUT/f'pipeline_h{host}.lock').open('a') as plock,(run_dir/'.lock').open('a') as qlock:
        for lock in (plock,qlock):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        configs={j['config'].encode() for j in jobs}
        for proc in Path('/proc').glob('[0-9]*'):
            try:
                if proc.stat().st_uid==os.getuid():
                    assert not configs.intersection((proc/'cmdline').read_bytes().split(b'\0')),proc
            except (FileNotFoundError,ProcessLookupError):pass
        for j in jobs:
            p=Path(j['output'])
            assert p==OUT/j['name'] and p.resolve().is_relative_to(OUT.resolve())
            a=archive/j['name']
            latest=p/'checkpoints/latest.pt'
            if not latest.is_file():
                assert not list((p/'checkpoints').glob('*.pt'))
                if p.exists():
                    a.parent.mkdir(parents=True,exist_ok=True)
                    p.rename(a)
                receipts[j['name']]=0
                continue
            with zipfile.ZipFile(latest) as z:assert z.testzip() is None,latest
            blob=torch.load(latest,map_location='cpu',weights_only=False)
            assert all(k in blob for k in ('optimizer','schedule','model','rng','step'))
            step=int(blob['step'])
            for t in (20000,40000,50000,60000,80000,120000,160000,220000,300000):
                if t<=step:
                    with zipfile.ZipFile(p/'checkpoints'/f'milestone_{t:08d}.pt') as z: assert z.testzip() is None
            receipts[j['name']]=step
            a.mkdir(parents=True)
            metrics=p/'metrics.jsonl'
            shutil.copyfile(metrics,a/'metrics.jsonl')
            temp=metrics.with_suffix('.recovered')
            with metrics.open('rb') as source,temp.open('wb') as w:
                for line in source:
                    try:r=json.loads(line)
                    except ValueError:continue
                    if r.get('step',0)<=step:w.write(line.rstrip()+b'\n')
            temp.replace(metrics)
        # Retain the entire old status and dispatch ledger. Start a new retry epoch.
        for name in ('status.json','dispatches.jsonl'):
            f=run_dir/name
            if f.exists():f.rename(archive/name)
        atomic_json(archive/'resume_steps.json',receipts)
        # Restore the deepest surviving jobs before starting fresh seeds.
        for j in jobs: j['_resume']=receipts[j['name']]
        jobs.sort(key=lambda j:-j.pop('_resume'))
        hostfile=OUT/f'host{host}_jobs.json'
        original=json.loads(hostfile.read_text())
        shutil.copyfile(hostfile,archive/'host_jobs.json')
        original['jobs']=jobs
        atomic_json(hostfile,original)
    print(host,len(jobs),sum(v>0 for v in receipts.values()),max(receipts.values()),archive,flush=True)

if __name__=='__main__':
    import sys
    recover(int(sys.argv[1]))
