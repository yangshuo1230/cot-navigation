"""Independent provenance/label audit and held-out re-score, without fitting."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='0'
os.environ['WANDB_MODE']='disabled'
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from cot_navigation.analysis.common import AnalysisModel
from cot_navigation.analysis.dfs_probe.extract import prepare, extract_table
from cot_navigation.analysis.dfs_probe.sample import prompt_row
from cot_navigation.analysis.dfs_probe.train import iter_specs, population, load_fitted, _forward, _decide, score_rows
from cot_navigation.data.dataset import ContextStore

OUT=Path(__file__).resolve().parent


def read(p):return json.loads(p.read_text())


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def main():
    started=time.time();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True;torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(.15)
    cfg=read(OUT/'config.json');launch=read(OUT/'launch.json');result={'settings':{},'rescored':{},'limitations':[]}
    result['source_matches']={p:digest(ROOT/p)==h for p,h in launch['source_sha256'].items()}
    assert all(ok for p,ok in result['source_matches'].items() if not p.endswith('/report.py'))
    ckpt=ROOT/cfg['run']/'checkpoints'/cfg['checkpoint_name']
    assert digest(ckpt)==cfg['checkpoint_sha256'];result['checkpoint_sha256']=cfg['checkpoint_sha256']
    for setting in cfg['settings']:
        name=setting['name'];store=ContextStore(ROOT/setting['root'])
        with np.load(OUT/'features'/name/'meta.npz') as saved:table={k:saved[k] for k in saved.files}
        selected=read(OUT/'selected'/f'{name}.json')['indices']
        rows=[json.loads(line) for line in (OUT/'trajectories'/f'{name}.jsonl').read_text().splitlines() if line]
        lookup={(r['split'],int(r['index'])):r for r in rows};assert len(lookup)==len(rows)
        splitsets={s:set(int(v) for v in store.indices(s)) for s in ['train','val','test']}
        selected_hashes={};info={'queries':len(rows),'sampled_positions':len(table['query']),'splits':{},'all_masks_correct':True,'weights_checked':0}
        for code,s in enumerate(['train','val','test']):
            ids=selected.get(s,[]);assert set(ids)<=splitsets[s]
            selected_hashes[s]=set(int(v) for v in store.arrays['struct_hash'][ids])
            ix=table['split']==code;assert set(table['query'][ix])<=set(ids)
            assert np.array_equal(table['graph'][ix],store.arrays['struct_hash'][table['query'][ix]])
            assert np.array_equal(table['reach'][ix],store.arrays['label'][table['query'][ix]])
            info['splits'][s]={'queries':len(ids),'positive':int(sum(store.arrays['label'][i]==1 for i in ids)),'positions':int(ix.sum())}
        for a,b in [('train','val'),('train','test'),('val','test')]:assert not selected_hashes[a]&selected_hashes[b]
        # Independently audit displayed-id masks and natural next-token offsets.
        for s,ids in selected.items():
            for q in ids:
                r=lookup[s,q];raw=store.arrays['node_token'][q].astype(int)
                mask=np.zeros(256,bool);mask[raw]=True
                ix=np.flatnonzero((table['query']==q)&(table['split']==['train','val','test'].index(s)))
                assert (table['node_mask'][ix]==mask).all()
                ts=table['t'][ix]
                tokens=np.asarray(r['tokens']);assert np.array_equal(tokens[ts],table['token'][ix])
                assert np.array_equal(tokens[ts+1],table['next'][ix])
                assert r['label']==int(store.arrays['label'][q])
        for k,v in table.items():
            if k.endswith('_ok'):continue
            if k.startswith(('true_','printed_')) and v.ndim==2:assert not (v&~table['node_mask']).any()
        metrics=read(OUT/'metrics'/f'{name}.json');assert len(metrics['tasks'])==62
        test=table['split']==2
        # printed_unsucc is graph-derived from the printed stack/visited. It
        # is NOT the actual candidate list. Audit the actual list separately.
        paired=test & (table['field']==2) & table['true_unsucc_ok'] & table['printed_candidates_ok']
        different=(table['true_unsucc']!=table['printed_candidates']).any(1)
        info['actual_candidate_agreement']={'n':int(paired.sum()),'different':int((paired&different).sum()),
            'queries':int(len(np.unique(table['query'][paired]))),
            'different_queries':int(len(np.unique(table['query'][paired&different])))}
        raw_counts=read(OUT/'audit'/f'{name}.json')['counts']['test']['before_sampling']
        info['true_state_coverage_raw']={k:raw_counts[k] for k in ['queries','positions','true_defined','illegal_queries']}
        info['tasks']=len(metrics['tasks']);info['missing_tasks']=[k for k,v in metrics['tasks'].items() if v['status']!='ok']
        if setting['role']=='ordinary':
            info['selection_first']=0;info['selection_last']=0;info['selection_total']=0
            info['last_by_target']={}
            for key,task in metrics['tasks'].items():
                if task['status']!='ok':continue
                hist={h['step']:h for h in task['history']}
                assert set([1,5,10,20,50,100,800])<=set(hist)
                for l,step in enumerate(task['steps']):
                    loss=np.array([h['val_loss'][l] for h in task['history']]);assert np.isfinite(loss).all()
                    assert np.isclose(task['validation_loss'][l],min(loss))
                    assert np.isclose(hist[step]['val_loss'][l],min(loss))
                    info['selection_first']+=step==1;info['selection_last']+=step==800;info['selection_total']+=1
                target=key.rsplit('/',1)[-1]
                v=info['last_by_target'].setdefault(target,{'last':0,'total':0})
                v['last']+=sum(s==800 for s in task['steps']);v['total']+=len(task['steps'])
                for suffix in ['', '.shuffle','.token']:
                    path=OUT/'weights'/name/(key.replace('/','__')+suffix+'.npz')
                    with np.load(path) as w:
                        assert all(np.isfinite(w[k]).all() for k in ['w','b','mean','scale','val_loss'])
                        if suffix=='':assert list(w['steps'])==task['steps']
                    info['weights_checked']+=1
        result['settings'][name]=info
        print('AUDITED',name,info['queries'],info['sampled_positions'],flush=True)
        del table,store;gc.collect()

    # Re-extract the full N100 held-out test set, keeping original sorted groups
    # of four and precision. Read frozen weights; no optimizer is constructed.
    am=AnalysisModel({'run':cfg['run'],'checkpoint_name':cfg['checkpoint_name'],'checkpoint_step':200000},ROOT,device='cuda:0')
    rows=[json.loads(line) for line in (OUT/'trajectories/n100.jsonl').read_text().splitlines() if line]
    tests=[r for r in rows if r['split']=='test'];assert len(tests)==512
    # Canonical prompts are checked for all 512 held-out trajectories.
    for r in tests:
        p=prompt_row(am.store,am.tok,r['index'],'test')['prompt']
        assert list(r['tokens'][:r['prompt_len']])==list(p)
    prepared,_,_=prepare(am.store,am.tok,tests,seed=cfg['seed'],cap_field=8,cap_shared=24)
    x,table=extract_table(am.model,prepared,am.tok.pad,256,4)
    with np.load(OUT/'features/n100/meta.npz') as old:
        ids=np.flatnonzero(old['split']==2)
        assert all(np.array_equal(table[k],old[k][ids]) for k in ['query','t','token','next','node_mask','true_top','true_stack','printed_stack'])
    want=['shared/next_token','shared/field','true/frontier/top','true/frontier/stack','true/visited/visited','true/candidates/unsucc','true/action/top','true/action/prev_op']
    saved_metrics=read(OUT/'metrics/n100.json')['tasks']
    for spec in iter_specs():
        key=spec['name']
        if key not in want:continue
        idx=population(table,spec,2,'inside');fitted=load_fitted(OUT/'weights/n100'/(key.replace('/','__')+'.npz'))
        z=_forward(fitted,x[idx].astype(np.float32));layer_results=[]
        for l in range(7):
            p=_decide(z[:,l],spec['kind'],.5)
            score=score_rows(spec,table,idx,p,256,detail=False)
            original=saved_metrics[key]['layers'][l]['primary_0.5']
            metric='accuracy' if spec['kind']=='class' else 'f1'
            delta=score[metric]-original[metric]
            assert abs(delta)<.003,(key,l,delta)
            layer_results.append({'layer':l,'score':score[metric],'original':original[metric],'delta':delta,'n':len(idx)})
        result['rescored'][key]=layer_results;print('RESCORED',key,flush=True)
        del fitted,z;gc.collect()
    # A causal mask check: future-token changes must not change h[t].
    from cot_navigation.analysis.dfs_probe.extract import capture_positions
    r=tests[0];a=list(r['tokens']);t=r['prompt_len']+2;b=a.copy()
    for j in range(t+1,len(b)):b[j]=am.tok.node_id(j%am.tok.n_node_tokens)
    feats,_=capture_positions(am.model,[a,b],[[t],[t]],am.tok.pad)
    result['future_token_max_abs']=float(np.abs(feats[0].astype(float)-feats[1].astype(float)).max())
    assert result['future_token_max_abs']==0
    expected=am.model.embed.weight[torch.tensor(a[t],device='cuda:0')].detach().cpu().numpy().astype(np.float16)
    assert np.array_equal(feats[0][0,0],expected)
    result['embedding_matches_lookup']=True
    result['seconds']=time.time()-started;result['complete']=True
    (OUT/'RELIABILITY_AUDIT_20261105.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print('AUDIT COMPLETE',round(result['seconds']),flush=True)


if __name__=='__main__':main()
