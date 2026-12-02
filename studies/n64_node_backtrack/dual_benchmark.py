"""ABBA same-GPU throughput test against a live Node trainer. No checkpoint writes."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
OUT=ROOT/'outputs/dfs_node_backtrack_20261127'


def last_metric(path):
    with path.open('rb') as f:
        f.seek(max(0, os.fstat(f.fileno()).st_size-16384))
        lines=f.read().splitlines()
    for line in reversed(lines):
        try:
            rec=json.loads(line)
        except ValueError:
            continue
        if 'optimizer_step' in rec and 'tokens_seen' in rec and 'trace_loss' in rec:
            return rec


def run(host):
    entry=json.loads((OUT/f'formal_queue_host{host}/status.json').read_text())['running']['2']
    gpu=2
    proc=Path('/proc')/str(entry['pid'])
    assert proc.stat().st_uid==os.getuid() and entry['config'].encode() in (proc/'cmdline').read_bytes().split(b'\0')
    actual_env=dict(x.split(b'=',1) for x in (proc/'environ').read_bytes().split(b'\0') if b'=' in x)
    assert actual_env[b'CUDA_VISIBLE_DEVICES']==b'2'
    scratch=Path('/dev/shm')/f'cot-n64-dual-bench-{os.getuid()}'
    for key,v in actual_env.items():
        if key in (b'OMP_NUM_THREADS',b'MKL_NUM_THREADS',b'OPENBLAS_NUM_THREADS',b'TORCHINDUCTOR_COMPILE_THREADS',b'NUMPY_MADVISE_HUGEPAGE'):
            os.environ[os.fsdecode(key)]=os.fsdecode(v)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu),TORCHINDUCTOR_CACHE_DIR=str(scratch/'inductor'),TRITON_CACHE_DIR=str(scratch/'triton'))
    import torch
    from cot_navigation.config import load_config
    from cot_navigation.training.trainer import Trainer
    path=OUT/entry['job']/'metrics.jsonl'
    cfg=load_config([entry['config']])
    cfg.tracking.mode='disabled'
    cfg.train.persist_outputs=False
    cfg.train.model_seed+=1
    cfg.train.exposure_seed+=1
    cfg.output_dir=str(scratch/'scratch_run')
    t=Trainer(cfg)
    t.completed=last_metric(path)['step']
    assert t.completed>40000 and cfg.train.effective_query_batch_size==64
    t.raw.train()
    def update():
        t._update(collect_metrics=(t.completed+1)%100==0)
        t.completed+=1
        t._touch_rng()
    for _ in range(180):update()
    torch.cuda.synchronize()
    results=[]
    for mode in ('single','double','double','single'):
        print('WINDOW',host,mode,flush=True)
        stop=threading.Event()
        samples=[]
        gpu_samples=[]
        def observe():
            prev=None
            while not stop.is_set():
                r=last_metric(path)
                if r is not None and r['step']!=prev:
                    samples.append((time.monotonic(),r['step'],t.completed,r['tokens_seen']))
                    prev=r['step']
                stop.wait(.08)
        def telemetry():
            while not stop.is_set():
                output=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],text=True)
                gpu_samples.append(list(map(float,output.strip().split(','))))
                stop.wait(.8)
        threads=[threading.Thread(target=f) for f in (observe,telemetry)]
        for th in threads:th.start()
        def intervals():
            pairs=zip(samples[1:],samples[2:])
            return [(a,b) for a,b in pairs if a[1]//10000==b[1]//10000 and a[1]%10000]

        end=time.monotonic()+32
        while time.monotonic()<end or sum(b[0]-a[0] for a,b in intervals())<18:
            if time.monotonic()>end+180:raise RuntimeError(f'No sustained training updates in {path}')
            if mode=='double':update()
            else:time.sleep(.05)
        torch.cuda.synchronize()
        stop.set()
        for th in threads:th.join()
        # First timestamp can be stale. Remove intervals crossing a checkpoint/eval.
        good=[(a,b) for a,b in zip(samples[1:],samples[2:]) if a[1]//10000==b[1]//10000 and a[1]%10000]
        secs=sum(b[0]-a[0] for a,b in good)
        assert secs>8 and proc.exists(),(secs,samples)
        rates=[sum(b[i]-a[i] for a,b in good)/secs for i in (1,2,3)]
        out=dict(mode=mode,seconds=secs,live_steps_s=rates[0],helper_steps_s=rates[1],total_steps_s=sum(rates[:2]),
                 live_tokens_s=rates[2],gpu_util=statistics.mean(v[0] for v in gpu_samples),max_mib=max(v[1] for v in gpu_samples),
                 watts=statistics.mean(v[2] for v in gpu_samples),sampled_intervals=len(good))
        results.append(out)
        print(out,flush=True)
        (OUT/f'dual_bench_h{host}.json').write_text(json.dumps(dict(job=entry['job'],windows=results),indent=2))
    t.tracker.finish()


if __name__=='__main__':
    run(int(sys.argv[1]))
