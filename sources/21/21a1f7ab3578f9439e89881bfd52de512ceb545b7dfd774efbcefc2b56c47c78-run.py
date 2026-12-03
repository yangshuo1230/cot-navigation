"""Cross training family x evaluation family, including N144/N196 extrapolation.

Only existing clean DFS-state checkpoints at 200k/400k/1M; absent files skipped.
FP32 first-error greedy generation shared with the verified preceding study.
"""
import os,sys,json,gzip,hashlib,time
from pathlib import Path
from collections import Counter,defaultdict
os.environ['CUDA_VISIBLE_DEVICES']='0'
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified')
sys.path.insert(0,str(ROOT/'src'))
import torch,numpy as np
from cot_navigation.config import load_config
from cot_navigation.models.transformer import build_model
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.protocols.trace_audit import validate_trace
from cot_navigation.data.dataset import ContextStore
from cot_navigation.data.generate import _generate_context_row
from cot_navigation.data.splits import iter_sample_plan
import helpers as h
import generation as gen
R=ROOT/'studies/depth_graph_first_errors_20261106';R.mkdir(exist_ok=True)
SOURCE=ROOT/'outputs/depth_sweep_4096_20261101'
OLD=ROOT/'studies/depth_training_first_errors_20261106'
def save(name,obj):(R/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
def gzread(path):return json.load(gzip.open(path,'rt'))
def gzsave(path,x):
    with gzip.open(path,'wt') as f:json.dump(x,f,ensure_ascii=False)
torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
cfgs={f:load_config([SOURCE/f/'dfs_state/L3/s0/resolved_config.yaml']) for f in ['hard','simple']}
tok=Tokenizer.from_config(cfgs['hard']);h.tok=tok;h.bar=tok.id('|');h.semi=tok.id(';');gen.tok=tok;gen.h=h;gen.R=R
models=[]
for family in ['hard','simple']:
    for depth in [3,6,9,12]:
        for seed in [0,1]:
            run=SOURCE/family/'dfs_state'/f'L{depth}'/f's{seed}'
            for step in [200000,400000,1000000]:
                path=run/'checkpoints'/f'stage_{step:08d}.pt'
                if step==1000000 and (run/'checkpoints/step_01000000.pt').exists():path=run/'checkpoints/step_01000000.pt'
                if path.exists():models.append(dict(train_family=family,depth=depth,seed=seed,step=step,model=f'L{depth}_s{seed}',checkpoint=str(path)))
save('model_inventory',models)
worlds={};metadata=[]
def finish_job(index,label,nn,edges,s,t,**extra):
    prompt=[];adj={v:[] for v in nn}
    for u,v in edges:prompt.extend([tok.id('<EDGE>'),nn[u],nn[v]]);adj[nn[u]].append(nn[v])
    prompt.extend([tok.id('<QUERY>'),nn[s],nn[t],h.bar]);seen={nn[s]};queue=[nn[s]]
    for u in queue:
        for v in adj[u]:
            if v not in seen:seen.add(v);queue.append(v)
    assert int(nn[t] in seen)==int(label)
    return dict(index=int(index),label=int(label),prompt=prompt,nodes=list(map(int,nn)),**extra)
for family in ['hard','simple']:
    for n in [16,24,100,144,196]:
        key=f'{family}_N{n}';cache=R/(key+'.jobs.json.gz')
        if cache.exists():jobs=gzread(cache)
        elif n<=100:
            root=next(p for p in cfgs[family].train.scale_roots if f'_n{n}_' in p);store=ContextStore(ROOT/root);ids=store.indices('test');chosen=[]
            for y in [0,1]:
                eligible=sorted(int(ix) for ix in ids if int(store.arrays['label'][ix])==y);assert len(eligible)>=256
                chosen.extend(eligible[int(i)] for i in np.linspace(0,len(eligible)-1,256,dtype=int))
            jobs=[]
            for ix in sorted(chosen):
                nn=store.node_vocab_ids(ix,tok);edges=list(zip(store.arrays['edge_src'][ix].astype(int).tolist(),store.arrays['edge_dst'][ix].astype(int).tolist()))
                jobs.append(finish_job(ix,store.arrays['label'][ix],nn,edges,int(store.arrays['s_topo'][ix]),int(store.arrays['t_topo'][ix]),dataset=str(store.root),fingerprint=store.fingerprint))
            gzsave(cache,jobs)
        else:
            bands=12 if n==144 else 14;m=2*n if family=='hard' else 3*n//2;forbidden=set()
            payload=dict(split='test',n_nodes=n,n_edges=m,graph_family='multiscale_dag_v1' if family=='hard' else 'layered',node_vocab=256,data_seed=20261106+(10000 if family=='hard' else 0)+n,max_attempts=2000,shapes={'main':(bands,bands)},shape_names=['main'],forbidden=forbidden)
            jobs=[]
            for spec in iter_sample_plan(['main'],{'main':bands},512):
                r=_generate_context_row(payload,spec);assert r['struct_hash'] not in forbidden;forbidden.add(r['struct_hash'])
                nn=[tok.node_id(v) for v in r['node_token']];edges=list(zip(r['edge_src'],r['edge_dst']))
                jobs.append(finish_job(r['sample_id'],r['label'],nn,edges,r['s'],r['t'],struct_hash=int(r['struct_hash']),distance=int(r['distance']),reference_tokens=int(r['dfs_trace_tokens']),reference_fits=3*m+4+int(r['dfs_trace_tokens'])+3<=4096,generation_seed=payload['data_seed'],bands=bands))
            gzsave(cache,jobs)
        assert len(jobs)==512 and Counter(j['label'] for j in jobs)=={0:256,1:256}
        sig=hashlib.sha256(json.dumps([(j['index'],j['label'],j['prompt']) for j in jobs]).encode()).hexdigest()
        for j in jobs:
            adj={v:[] for v in j['nodes']}
            for p in range(0,len(j['prompt'])-4,3):adj[j['prompt'][p+1]].append(j['prompt'][p+2])
            j['adj']=adj
        worlds[key]=jobs;metadata.append(dict(test_family=family,nodes=n,edges=(len(jobs[0]['prompt'])-4)//3,prompt_len=len(jobs[0]['prompt']),queries=512,positive=256,negative=256,population_sha256=sig,source=str(cache),reference_fit_count=sum(j.get('reference_fits',False) for j in jobs) if n>100 else None))
        print('DATA '+key+' '+sig,flush=True)
save('plan',dict(models=models,worlds=metadata,scope='Every available clean DFS-state 200k/400k/1M checkpoint from hard/simple training evaluated on both graph families, N16/N24/N100/N144/N196; first CoT errors only',sampling='512 test queries per setting, positive256 negative256, uniformly spaced per-label indices if original split exceeds512; frozen before outputs',precision='FP32 model/cache, TF32 disabled',context=4096,generation='Unrestricted greedy, stop after first illegal sampled token or completed FOUND/EXHAUST; no edits, no forced STOP; clean budget exhaustion separate',extrapolation='Fresh seeded N144/N196, bands12/14, same generators; simple M=1.5N and hard M=2N; no node-count overlap with training; graphs unique within each generated population',skip_absent=True))
old_summary=json.loads((OLD/'summary.json').read_text())
old_map={(c['model'],c['step'],c['nodes']):c for c in old_summary['cohorts']}
summaries=[];started=time.time();total=len(models)*len(worlds)
for spec in models:
    cp=Path(spec['checkpoint']);cfg=load_config([cp.parents[1]/'resolved_config.yaml']);sha=hashlib.sha256(cp.read_bytes()).hexdigest()
    model=None
    for setting in metadata:
        family=setting['test_family'];n=setting['nodes'];key=f'{family}_N{n}';name=f"{spec['train_family']}_{spec['model']}_{spec['step']}_{key}"
        output=R/(name+'.json.gz');sf=R/(name+'.summary.json');context=dict(**spec,test_family=family,nodes=n)
        if sf.exists():summaries.append(json.loads(sf.read_text()));continue
        old=old_map.get((spec['model'],spec['step'],n)) if spec['train_family']=='hard' and family=='hard' and n<=100 else None
        if old:
            assert old['population_sha256']==setting['population_sha256'] and old['sha256']==sha and old['precision']=='FP32'
            source=OLD/f"{spec['model']}_{spec['step']}_N{n}.json.gz"
            summary={**old,**context,'result_source':str(source),'source_reused':True,'checkpoint_sha256':sha}
        else:
            if model is None:
                state=torch.load(cp,map_location='cpu',weights_only=False);assert state['step']==spec['step'];model=build_model(cfg.model,len(tok),tok.pad).eval().cuda();model.requires_grad_(False);model.load_state_dict(state['model']);del state
            jobs=worlds[key];t0=time.time();traces,reasons=gen.generate_first(model,jobs,dict(**context,completed=len(summaries),total=total))
            risk=defaultdict(lambda:Counter(n=0,errors=0));rows=[]
            for j,trace,reason in zip(jobs,traces,reasons):
                e,complete=h.replay(j['prompt'],trace,j['nodes'],risk,j['label']);assert (e is not None)==(reason=='error') and complete==(reason=='terminal')
                if e:assert e['p']==len(j['prompt'])+len(trace)-1
                check=validate_trace(trace,j['label'],'dfs_state',j['adj'],j['prompt'][-3],j['prompt'][-2],tok);assert bool(check['valid'])==complete
                rows.append(dict(index=j['index'],label=j['label'],prompt=j['prompt'],trace=trace,first_error=e,complete=complete,budget=reason=='budget',forced_stop=False,reference_fits=j.get('reference_fits')))
            ids=list(dict.fromkeys([next(i for i,j in enumerate(jobs) if j['label']==y) for y in [0,1]]+[max(range(len(rows)),key=lambda i:len(rows[i]['trace']))]));forward=[]
            for i in ids:
                r=rows[i];seq=r['prompt']+r['trace'][:-1]
                with torch.inference_mode():logits=model(torch.tensor(seq,device='cuda')[None])[0]
                preds=logits[len(r['prompt'])-1:].argmax(-1).cpu().tolist();bad=[p for p,(a,b) in enumerate(zip(preds,r['trace'])) if a!=b];assert not bad,(name,i,bad)
                forward.append(dict(index=r['index'],tokens=len(preds),argmax_mismatches=bad));del logits
            summary=dict(**context,population_sha256=setting['population_sha256'],checkpoint_sha256=sha,precision='FP32',slices=h.summarize(rows),risks=[dict(axis=a,key=k,label=y,**v) for (a,k,y),v in risk.items()],seconds=time.time()-t0,full_prefix_checks=forward,result_source=str(output),source_reused=False)
            gzsave(output,dict(summary=summary,rows=rows))
        sf.write_text(json.dumps(summary,ensure_ascii=False));summaries.append(summary)
        save('summary',dict(scope='Cross training/evaluation graph families and node-count generalization; local first CoT errors, not final-answer classification',cohorts=summaries))
        print(json.dumps(dict(train=spec['train_family'],model=spec['model'],step=spec['step'],test=family,nodes=n,errors=summary['slices'][0]['first_errors'],reused=summary['source_reused'],done=len(summaries),total=total,seconds=time.time()-started)),flush=True)
    if model is not None:del model;torch.cuda.empty_cache()
save('COMPLETE',dict(cohorts=len(summaries),checkpoints=len(models),graph_settings=len(worlds),queries_per_cohort=512,trajectories=512*len(summaries),positive=256,negative=256,seconds=time.time()-started,precision='FP32',skip_absent=True))
