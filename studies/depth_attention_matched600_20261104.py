import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,time,hashlib,zipfile,importlib.util
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified');sys.path.insert(0,str(ROOT/'src'))
spec=importlib.util.spec_from_file_location('prior',ROOT/'studies/cross_seed_attention_20261101.py');prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
from cot_navigation.config import load_config
from cot_navigation.models.transformer import build_model
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.data.dataset import ContextStore
from cot_navigation.evaluation.rollout import generate
from cot_navigation.protocols.search_replay import replay_nodes
OUT=ROOT/'studies/depth_attention_matched600_20261104'

def agg(rows):
    if not rows:return dict(n=0,layers=[])
    return dict(n=len(rows),layers=[{k:float(np.mean([r['layers'][l][k]for r in rows]))for k in rows[0]['layers'][l]}for l in range(len(rows[0]['layers']))])

def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2);start=time.time();models=[];skipped=[];examples=[];allrows=[];allcases=[];allinputs=[]
    previous=json.loads((ROOT/'studies/dfs_nodes_attention_generalization_20261030/summary.json').read_text())
    for family in ['simple']:
        stores={};selected={}
        for n in [12,16,24]:
            c=load_config([ROOT/f'configs/generated/depth_sweep_4096_20261101/data_{family}_n{n}.yaml']);store=ContextStore(ROOT/c.data.root);stores[n]=(store,str(ROOT/c.data.root))
            if family=='simple':chosen=[x['index']for x in previous['cases']if x['n_nodes']==n]
            else:
                rng=np.random.default_rng(20261104+n);chosen=[]
                for label in [0,1]:
                    ids=[int(i)for i in store.indices('test')if int(store.arrays['label'][i])==label];chosen+=rng.choice(ids,16,replace=False).tolist()
            selected[n]=chosen
        for depth in [3,6,9,12]:
            for seed in [0]:
                run=ROOT/f'outputs/depth_sweep_4096_20261101/{family}/dfs_nodes/L{depth}/s{seed}';cp=run/'checkpoints/stage_00600000.pt';name=f'{family}_L{depth}_s{seed}'
                if not cp.exists():skipped.append(dict(model=name,reason='checkpoint missing'));continue
                cfg=load_config([run/'resolved_config.yaml']);tok=Tokenizer.from_config(cfg);state=torch.load(cp,map_location='cpu',weights_only=False)
                # Include available latest snapshots; record optimizer step explicitly.
                assert cfg.model.layers==depth and cfg.protocol.name=='dfs_nodes' and cfg.data.knowledge=='context_graph'
                model=build_model(cfg.model,len(tok),tok.pad).eval();model.load_state_dict(state['model']);model.requires_grad_(False)
                cases=[];rows=[];inputs=[];maxdiff=0;matched=0
                for n,chosen in selected.items():
                    store,data=stores[n]
                    for ci,ix in enumerate(chosen):
                        row=store.render(ix,'dfs_nodes',tok);p=row.prompt_len;nt=store.node_vocab_ids(ix,tok);inv={v:i for i,v in enumerate(nt)}
                        edges=list(zip(store.arrays['edge_src'][ix].astype(int).tolist(),store.arrays['edge_dst'][ix].astype(int).tolist()));adj=store.adj(ix);s=int(store.arrays['s_topo'][ix]);t=int(store.arrays['t_topo'][ix])
                        with torch.inference_mode():out=generate(model,[row.tokens[:p]],'dfs_nodes',tok,'fp32',max_new_tokens=n+4)[0]
                        rep=replay_nodes(adj,s,t,out['trace_tokens'],inv);case=dict(model=name,n_nodes=n,index=ix,label=row.label,pred=out['pred'],correct=out['pred']==row.label,valid=rep['valid'],error=rep['error'],limit=out['generation_limit_reached']);cases.append(case)
                        for mode,tokens in [('free',out['tokens']),('reference',row.tokens[:-1])]:
                            with torch.inference_mode():
                                ids=torch.tensor(tokens)[None];normal=model(ids);logits,weights=model(ids,return_attn=True)
                            if mode=='free':
                                choices=normal[0,p-1:-1].argmax(-1).tolist();assert choices==tokens[p:];matched+=1
                            maxdiff=max(maxdiff,float((normal-logits).abs().max()));att=np.stack([w[0,0].numpy()for w in weights]);assert np.allclose(att.sum(-1),1,atol=3e-6) and np.max(np.triu(att,1))==0
                            rr=prior.measurements(att,tokens,p,nt,edges,adj,s,t,seed,n,ix,mode,rep['valid']if mode=='free'else True)
                            for r in rr:r['model']=name
                            rows+=rr
                            if mode=='free':
                                layers=[]
                                for l in range(depth):
                                    z={}
                                    for key,recv,src in [('relay_src',3,1),('relay_dst',3,2),('dst_src',2,1)]:
                                        z[key]=float(np.mean([att[l,3*j+recv,3*j+src]for j in range(len(edges)-1)]))
                                    z['bar_target']=float(att[l,p-1,p-2]);layers.append(z)
                                inputs.append(dict(model=name,n_nodes=n,index=ix,layers=layers))
                                if n==16 and ci==16:
                                    aliases={v:chr(65+i)for i,v in enumerate(nt)}
                                    ex=dict(seed=seed,depth=depth,family=family,checkpoint=str(cp),checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),step=int(state['step']),dataset=data,index=ix,sample_id=int(store.arrays['sample_id'][ix]),source=chr(65+s),target=chr(65+t),edges=edges,node_tokens=nt,labels=[aliases.get(v,tok.name(v).strip('<>'))for v in tokens],tokens=tokens,prompt_len=p,attention=np.round(att,8).tolist(),strict_replay=rep,case=case,full_forward_greedy_match=True,max_math_sdpa_logit_difference=maxdiff)
                                    (OUT/(name+'.json')).write_text(json.dumps(ex,separators=(',',':')));examples.append(name)
                groups={}
                for mode in ['free','reference']:
                    groups[mode]={split:{kind:agg([r for r in rows if r['mode']==mode and r['n_nodes']in ns and r['kind']==kind])for kind in ['down','backtrack','found','exhaust']}for split,ns in [('discovery',[12,16]),('heldout',[24]),('all',[12,16,24])]}
                item=dict(name=name,family=family,depth=depth,seed=seed,step=int(state['step']),sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),cases=cases,greedy_checks=matched,maxdiff=maxdiff,groups=groups,input={sp:agg([r for r in inputs if r['n_nodes']in ns])for sp,ns in [('discovery',[12,16]),('heldout',[24]),('all',[12,16,24])]})
                models.append(item);allrows+=rows;allcases+=cases;allinputs+=inputs
                (OUT/'summary.json').write_text(json.dumps(dict(models=models,skipped=skipped,examples=examples,selected=selected,elapsed=time.time()-start),indent=2))
                print(name,'correct',sum(c['correct']for c in cases),'valid',sum(c['valid']for c in cases),'elapsed',round(time.time()-start,1),flush=True)
                del state,model
    (OUT/'rows.json').write_text(json.dumps(allrows,separators=(',',':')))
    with zipfile.ZipFile('/tmp/depth_attention_matched600_20261104.zip','w',zipfile.ZIP_DEFLATED)as z:
        for f in OUT.glob('*.json'):z.write(f,f.name)
    print('DONE',len(models),'models',len(allcases),'queries',flush=True)
if __name__=='__main__':main()
