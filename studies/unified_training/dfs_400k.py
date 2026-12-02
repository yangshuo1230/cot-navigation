"""DFS completion plan and queue. All training uses cot_navigation.cli train."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import signal
from types import SimpleNamespace
from recovery import atomic_json, status_json, check_storage, archive_uncheckpointed, assert_no_orphan_workers, safe_log

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
NAME='dfs_clean_capacity400k_20261110'
OUT=ROOT/'outputs'/NAME
GEN=ROOT/'configs/generated'/NAME

def write(path,obj):
    if path.name in ('queue_status.json','status.json'):
        result=status_json(path,obj)
        if path.name=='status.json':
            status_json(path.parent/'queue_status.json',dict(
                phase='training' if obj['pending'] or obj['running'] else 'complete',
                completed=len(obj['completed']),running=len(obj['running']),pending=len(obj['pending'])))
        return result
    return atomic_json(path,obj)

def configure():
    import yaml
    from cot_navigation.config import load_config
    templates={}
    for family in ('simple','hard'):
        templates[family]=yaml.safe_load((ROOT/f'configs/generated/depth_sweep_4096_20261101/{family}__dfs_state__L6__s0.yaml').read_text())
    extras=[f'{family}_n{n}={root}' for family,c in templates.items()
            for n,root in zip([12,16,24,32,36,48,64,80,100],c['train']['scale_roots'])]
    jobs=[];GEN.mkdir(parents=True,exist_ok=True)
    # Finish a complete seed before adding another, with each capacity/family represented.
    for seed in range(4):
        for depth in (3,6,9,12):
            for family in ('simple','hard'):
                for protocol in ('dfs_state','dfs_nodes'):
                    import copy
                    c=copy.deepcopy(templates[family]);name=f'{family}/{protocol}/L{depth}/s{seed}'
                    c['output_dir']=str(OUT/name)
                    c['model']['layers']=depth
                    c['protocol']['name']=protocol
                    roots=[c['train']['scale_roots'][i] for i in (1,4,6,8)]
                    weights=[1,0,0,0, .3,.7,0,0, .15,.15,.7,0, .1,.1,.1,.7]
                    c['train'].update(max_steps=400000,model_seed=seed,exposure_seed=0,
                        scale_roots=roots,scale_stage_ends=[100000,200000,300000,400000],scale_stage_weights=weights,
                        flat_prepared_cache=True,prepared_cache_root=str(ROOT/'outputs/depth_sweep_4096_20261101/derived'),
                        render_cache_limit=2048,semantic_evaluation=True,evaluate_previous_stage=True,
                        compile_model_loss=False,trace_weight_policy='fixed',keep_last=1)
                    c['tracking'].update(group=NAME,name=NAME+'/'+name,variant=f'L{depth}-{family}-{protocol}',
                        tags=['dfs','capacity','clean','400k',family,protocol],
                        notes='Fresh 400k; N16/36/64/100, 100k each, 30% prior-scale replay; fixed lambda=1; shared data/exposure, four initialization seeds. Not equivalent to the first 400k of nine-stage 1M.')
                    c['evaluation'].update(extra_sets=extras,final_checkpoints=['last'],selection_min_step=400001)
                    path=GEN/(name.replace('/','__')+'.yaml')
                    path.write_text(yaml.safe_dump(c,sort_keys=False));load_config([path])
                    jobs.append(dict(name=name,config=str(path),output=c['output_dir'],steps=400000))
    write(OUT/'manifest.json',dict(name=NAME,jobs=jobs,training_nodes=[16,36,64,100],
         checkpoint_steps=[100000,200000,300000,400000],seed_meaning='initialization only; exposure_seed=0 and shared graph datasets',
         legacy_reuse='No equivalent completed four-stage 400k cohort identified; 1M intermediates have a different curriculum.'))
    print(f'Configured {len(jobs)} jobs',flush=True)

def preflight():
    import numpy as np
    from cot_navigation.config import load_config
    from cot_navigation.data.dataset import ContextStore
    from cot_navigation.data.flat_cache import load_flat_cache
    from cot_navigation.protocols.tokenizer import Tokenizer
    from cot_navigation.protocols.trace_audit import validate_trace
    seen=set();receipts=[]
    for job in json.loads((OUT/'manifest.json').read_text())['jobs']:
        cfg=load_config([job['config']]);tok=Tokenizer.from_config(cfg)
        for spec in cfg.evaluation.extra_sets:
            name,root=spec.split('=',1);key=(root,cfg.protocol.name)
            if key in seen:continue
            seen.add(key);store=ContextStore(root);rows=load_flat_cache(store,cfg,tok)
            support={s:{str(k):int(v) for k,v in zip(*np.unique(store.arrays['label'][store.indices(s)],return_counts=True))} for s in ('train','val','test')}
            assert all(set(v)=={'0','1'} for v in support.values()),support
            for split in ('train','val','test'):
                index=int(store.indices(split)[0]);row=rows.row(index,0)
                prompt=row.tokens[:row.prompt_len];q=prompt.index(tok.id('<QUERY>'))
                adj={tok.node_id(i):[] for i in range(tok.n_node_tokens)}
                for at in range(0,q,3):adj[prompt[at+1]].append(prompt[at+2])
                trace=row.tokens[row.prompt_len:row.answer_index]
                if tok.id('<STOP>') not in trace:
                    assert validate_trace(trace,row.label,cfg.protocol.name,adj,prompt[q+1],prompt[q+2],tok)['valid']
            archive=Path(rows.source_path);stat=archive.stat()
            receipts.append(dict(name=name,root=root,protocol=cfg.protocol.name,source_fingerprint=store.fingerprint,
                cache=str(archive),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,support=support,
                max_tokens=int(np.diff(rows.arrays['offsets']).max()),stop_tokens=int(np.count_nonzero(rows.arrays['tokens']==tok.id('<STOP>')))))
            del rows,store
            print('DATA_READY',name,key[1],flush=True)
    write(OUT/'data_ready.json',receipts)

def launch_once(after_pid):
    from cot_navigation.experiments import scheduler
    from cot_navigation.runtime.launch import idle_gpus
    manifest=json.loads((OUT/'manifest.json').read_text())
    receipts=json.loads((OUT/'data_ready.json').read_text())
    assert len(receipts)==36, 'Run --preflight before launch'
    for r in receipts:
        stat=Path(r['cache']).stat()
        assert (stat.st_size,stat.st_mtime_ns)==(r['bytes'],r['mtime_ns']), 'Cache changed; repeat preflight'
    while after_pid and Path(f'/proc/{after_pid}').exists():
        command=Path(f'/proc/{after_pid}/cmdline').read_bytes().decode(errors='replace')
        if 'both_donors_replication.py' not in command:break
        write(OUT/'queue_status.json',dict(phase='waiting_for_existing_queue',after_pid=after_pid,pending=len(manifest['jobs']),updated=time.time()))
        time.sleep(30)
    while True:
        idle=[r['index'] for r in idle_gpus() if r['idle']]
        if idle:break
        write(OUT/'queue_status.json',dict(phase='waiting_for_idle_gpu',pending=len(manifest['jobs']),updated=time.time()))
        time.sleep(30)
    env={**os.environ,'PYTHONPATH':str(ROOT/'src'),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
         'OPENBLAS_NUM_THREADS':'2','TORCHINDUCTOR_COMPILE_THREADS':'2','PYTHONUNBUFFERED':'1'}
    report=OUT/'performance_gate.json'
    write(OUT/'queue_status.json',dict(phase='benchmark',gpu=idle[0],updated=time.time()))
    if not report.exists():
        with (OUT/'benchmark.log').open('a') as handle:
            subprocess.run([sys.executable,str(Path(__file__).with_name('benchmark_unified.py')),'--report',str(report)],
                cwd=ROOT,env={**env,'CUDA_VISIBLE_DEVICES':str(idle[0])},stdout=handle,stderr=subprocess.STDOUT,check=True,timeout=7200)
    gate=json.loads(report.read_text())
    assert gate.get('phase')=='complete' and len(gate['cases'])==4 and gate['baseline_ok'],gate
    import hashlib
    for path,digest in gate.get('source_hashes',{}).items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest, 'Benchmark source changed; rerun gate'
    import yaml
    for job in manifest['jobs']:
        p=Path(job['config']);c=yaml.safe_load(p.read_text());c['train']['compile_model_loss']=gate['enable_fused']
        p.write_text(yaml.safe_dump(c,sort_keys=False))
    jobs=[scheduler.Job(j['name'],Path(j['config']),[],Path(j['output']),j['steps']) for j in manifest['jobs']]
    plan=scheduler.plan_record(jobs)
    if (OUT/'launch_plan.json').exists():
        scheduler.check_resume_plan(json.loads((OUT/'launch_plan.json').read_text()),plan)
    write(OUT/'launch_plan.json',plan)
    write(OUT/'queue_status.json',dict(phase='training',pending=len(jobs),updated=time.time(),performance_gate=gate['enable_fused']))
    scheduler.run_jobs(SimpleNamespace(resume=True,wait=True,share_gpus=[]),jobs,OUT,list(range(8)),env)
    write(OUT/'queue_status.json',dict(phase='complete',updated=time.time()))

def launch(after_pid):
    if (OUT/'PAUSED_BY_USER.json').exists():
        safe_log('Paused by user; explicit resume decision required. No workers started.')
        return
    from cot_navigation.experiments import scheduler
    scratch=ROOT/'outputs/performance/unified_20261122'
    scratch.mkdir(parents=True,exist_ok=True)
    (scratch/'tmp_train').mkdir(exist_ok=True)
    os.environ.update(TMPDIR=str(scratch/'tmp_train'),TORCHINDUCTOR_CACHE_DIR=str(scratch/'inductor_train'),
                      TRITON_CACHE_DIR=str(scratch/'triton_train'))
    manifest=json.loads((OUT/'manifest.json').read_text())
    with scheduler.file_lock(OUT/'.launch.lock',blocking=False):
        original_write=scheduler.write_json
        scheduler.write_json=write
        attempt=0
        try:
            while True:
                try:check_storage(OUT)
                except OSError as exc:
                    write(OUT/'queue_status.json',dict(phase='waiting_for_storage',error=repr(exc),attempt=attempt))
                    safe_log('WAITING_FOR_STORAGE',repr(exc));time.sleep(60);continue
                assert_no_orphan_workers(manifest)
                try:
                    moved=archive_uncheckpointed(manifest,OUT,attempt)
                    if moved:safe_log('ARCHIVED_UNCHECKPOINTED',json.dumps(moved))
                    launch_once(after_pid)
                    return
                except (OSError,RuntimeError,subprocess.SubprocessError) as exc:
                    attempt+=1
                    write(OUT/'queue_status.json',dict(phase='retry_wait',attempt=attempt,error=repr(exc)))
                    safe_log('QUEUE_RETRY',attempt,repr(exc))
                    # Storage errors may recover later; deterministic failures stop after 3 attempts.
                    storage_error=isinstance(exc,OSError) and exc.errno in (28,122,5)
                    if not storage_error:
                        try:check_storage(OUT)
                        except OSError:storage_error=True
                    if attempt>=3 and not storage_error:raise
                    time.sleep(60)
        finally:scheduler.write_json=original_write

def stop_queue(signum,frame):
    raise KeyboardInterrupt('Queue termination requested')

def main():
    p=argparse.ArgumentParser();p.add_argument('--configure',action='store_true');p.add_argument('--preflight',action='store_true')
    p.add_argument('--launch',action='store_true');p.add_argument('--after-pid',type=int,default=1499033);a=p.parse_args()
    os.chdir(ROOT)
    if a.configure:configure()
    if a.preflight:preflight()
    if a.launch:
        signal.signal(signal.SIGTERM,stop_queue)
        try:launch(a.after_pid)
        except BaseException as exc:
            write(OUT/'queue_status.json',dict(phase='failed',error=repr(exc),updated=time.time()))
            raise

if __name__=='__main__':main()
