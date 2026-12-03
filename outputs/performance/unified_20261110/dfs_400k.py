"""DFS completion plan and queue. All training uses cot_navigation.cli train."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
NAME='dfs_clean_capacity400k_20261110'
OUT=ROOT/'outputs'/NAME
GEN=ROOT/'configs/generated'/NAME

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)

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
                        notes='__COT_PRIVATE_TEXT_00000__')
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

def launch(after_pid):
    from cot_navigation.experiments import scheduler
    from cot_navigation.runtime.launch import idle_gpus
    with scheduler.file_lock(OUT/'.launch.lock',blocking=False):
        manifest=json.loads((OUT/'manifest.json').read_text())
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
        with (OUT/'benchmark.log').open('a') as handle:
            subprocess.run([sys.executable,str(Path(__file__).with_name('benchmark_unified.py')),'--report',str(report)],
                cwd=ROOT,env={**env,'CUDA_VISIBLE_DEVICES':str(idle[0])},stdout=handle,stderr=subprocess.STDOUT,check=True,timeout=7200)
        gate=json.loads(report.read_text())
        assert gate['baseline_ok'],gate
        import yaml
        for job in manifest['jobs']:
            p=Path(job['config']);c=yaml.safe_load(p.read_text());c['train']['compile_model_loss']=gate['enable_fused']
            p.write_text(yaml.safe_dump(c,sort_keys=False))
        jobs=[scheduler.Job(j['name'],Path(j['config']),[],Path(j['output']),j['steps']) for j in manifest['jobs']]
        write(OUT/'launch_plan.json',scheduler.plan_record(jobs))
        write(OUT/'queue_status.json',dict(phase='training',pending=len(jobs),updated=time.time(),performance_gate=gate['enable_fused']))
        scheduler.run_jobs(SimpleNamespace(resume=True,wait=True,share_gpus=[]),jobs,OUT,list(range(8)),env)
        write(OUT/'queue_status.json',dict(phase='complete',updated=time.time()))

def main():
    p=argparse.ArgumentParser();p.add_argument('--configure',action='store_true');p.add_argument('--preflight',action='store_true')
    p.add_argument('--launch',action='store_true');p.add_argument('--after-pid',type=int,default=1499033);a=p.parse_args()
    os.chdir(ROOT)
    if a.configure:configure()
    if a.preflight:preflight()
    if a.launch:
        try:launch(a.after_pid)
        except BaseException as exc:
            write(OUT/'queue_status.json',dict(phase='failed',error=repr(exc),updated=time.time()))
            raise

if __name__=='__main__':main()
