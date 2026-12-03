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
from cot_navigation.tools.artifacts import artifact_path

from cot_navigation.data.reachability.shards import atomic_json

STORAGE_ERRORS = {errno.ENOSPC, errno.EDQUOT, errno.EIO}

def retry_write(write, *args):
    while True:
        try:
            return write(*args)
        except OSError as e:
            if e.errno not in STORAGE_ERRORS:
                raise
            time.sleep(60)

def probe(root):
    with tempfile.TemporaryFile(dir=root) as f:
        f.write(os.urandom(8*1024*1024))
        f.flush()
        os.fsync(f.fileno())

def storage_exit(job, offset, *, root):
    with (job.output/'train.log').open('rb') as f:
        f.seek(max(offset, os.fstat(f.fileno()).st_size-65536))
        tail=f.read()
    if not any(x in tail for x in (b'No space left on device',b'Disk quota exceeded',b'Input/output error',b'PytorchStreamWriter failed writing file')):
        return False
    time.sleep(60)
    retry_write(probe,root)
    if not (job.output/'checkpoints/latest.pt').exists():
        archive=root/'storage_recovery'/'later_failures'/str(time.time_ns())/job.name
        archive.parent.mkdir(parents=True,exist_ok=True)
        job.output.rename(archive)
    return True

def recover(host, root):
    OUT=root
    import torch
    from .jobs import Job
    from .train import completion_ready
    jobs=json.loads((OUT/f'host{host}_jobs.json').read_text())['jobs']
    run_dir=OUT/f'formal_queue_host{host}'
    archive=OUT/'storage_recovery'/f'host{host}_{time.time_ns()}'
    receipts={}
    with (OUT/f'pipeline_h{host}.lock').open('a') as plock,(run_dir/'.lock').open('a') as qlock:
        for lock in (plock,qlock):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        configs={os.fsencode(p) for j in jobs for p in (j['config'], artifact_path(j['config']))}
        for proc in Path('/proc').glob('[0-9]*'):
            try:
                if proc.stat().st_uid==os.getuid():
                    assert not configs.intersection((proc/'cmdline').read_bytes().split(b'\0')),proc
            except (FileNotFoundError,ProcessLookupError):pass
        finished = set()
        for j in jobs:
            p = artifact_path(j['output'])
            if p.resolve() != (OUT / j['name']).resolve() or not p.resolve().is_relative_to(OUT.resolve()):
                raise ValueError(f'job outside this queue: {p}')
            job = Job(j['name'], artifact_path(j['config']), [], p, j['steps'])
            if not (p/'checkpoints/latest.pt').exists() and completion_ready(job):
                finished.add(j['name'])
                receipts[j['name']] = j['steps']
        if len(finished) == len(jobs):
            print(f'Host {host}: all {len(jobs)} jobs complete', flush=True)
            return
        archive.mkdir(parents=True)
        for j in jobs:
            if j['name'] in finished:
                continue
            p=artifact_path(j['output'])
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
            from cot_navigation.config import load_config
            for t in load_config([j["config"]]).train.save_steps:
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

