"""Matched graph-size x dead-end prefix RL, evaluated on common held-out panels."""
import argparse
import hashlib
import json
import pickle
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from frontier_rl import (DATA, SOURCE, ContextStore, FrontierEpisode, Sampler,
                         Tokenizer, TransformerLM, atomic_json, episodes, eval_questions, evaluate,
                         full_backward, local_backward, nodes_only, reference_probe, summarize, terminal_reward)
from dfs_warm_rl import probe_logp
from frontier_scale_data import DATA32,ROOT,prepare_data

PRIOR=Path('outputs/n16_frontier_reachable_l6_8k/run')
PANEL=ROOT/'panels.pkl'
STEPS=8000
SEED=9117
EVAL_STEPS=(0,100,250,500,1000,2000,3000,4000,5000,6000,7000,8000)


class TrainEpisode(FrontierEpisode):
    def take(self,action,tok):
        super().take(action,tok)
        if len(self.actions)==16 and not (self.error or self.success):
            self.error='budget'


def is_dead(probe):
    q,h,legal,_=probe
    return bool(h and legal and not (q.adj[h[-1]]-set(h)))


def training_probes(qs,train,tok,quota):
    probes=[(q,[],{q.src},'copy') if j<4 else reference_probe(q,train.rng,tok,max_expansions=15)
            for j,q in enumerate(qs)]
    need=quota-sum(map(is_dead,probes))
    if need>0:
        # Keep all existing dead ends; only replace non-dead expansion rows.
        slots=[j for j in range(4,32) if not is_dead(probes[j])]
        for j in train.rng.choice(slots,need,replace=False):
            q=qs[j]
            while True:
                row=reference_probe(q,train.rng,tok,dead_only=True,max_expansions=15)
                if row is not None:
                    probes[j]=row
                    break
                q=nodes_only(train.question(1))
    return probes


def random_mc(q,seed):
    # All 512 independent walks choose uniformly over DISTINCT legal nodes.
    n=len(q.actions); draws=512
    rng=np.random.default_rng([seed,q.index])
    adj=np.array([[v in q.adj[u] for v in q.actions] for u in q.actions])
    seen=np.zeros((draws,n),bool)
    src=q.actions.index(q.src); dst=q.actions.index(q.dst)
    seen[:,src]=True
    frontier=np.broadcast_to(adj[src],seen.shape).copy()
    times=np.zeros(draws,int)
    active=np.arange(draws) if src!=dst else np.array([],int)
    for t in range(1,n):
        if not len(active): break
        legal=frontier[active] & ~seen[active]
        assert legal.any(axis=1).all()
        pick=np.where(legal,rng.random(legal.shape),-1).argmax(1)
        seen[active,pick]=True
        frontier[active]|=adj[pick]
        times[active[pick==dst]]=t
        active=active[pick!=dst]
    assert not len(active)
    return np.bincount(times,minlength=n)/draws


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True)
    prepare_data()
    tok=Tokenizer(256,enable_stop=True)
    panels={};meta={}
    for n,path in ((16,DATA),(32,DATA32)):
        store=ContextStore(path)
        if n==16:
            assert store.fingerprint==json.loads((PRIOR/'config.json').read_text())['dataset']
        for split in ('val','test'):
            qs=eval_questions(store,split,tok)
            assert len(qs)==(256 if split=='val' else 512)
            prefix=[]
            for q in qs:
                if q.dst in q.adj[q.src] or q.dst==q.src: continue
                rng=np.random.default_rng([48723,n,q.index])
                for _ in range(24):
                    row=reference_probe(q,rng,tok,dead_only=True,max_expansions=15)
                    if row is not None:
                        assert is_dead(row)
                        prefix.append(row)
                        break
            if n==16:
                ref=np.load(PRIOR/f'random_{split}.npz')
                assert np.array_equal(ref['ids'],[q.index for q in qs])
                arrival=ref['arrival']
            else:
                arrival=np.stack([random_mc(q,14921) for q in qs])
            key=f'n{n}_{split}'
            panels[key]=(qs,prefix)
            meta[key]=dict(dataset=store.fingerprint,n=len(qs),dead_prefixes=len(prefix),
                           random_method='exact' if n==16 else '512 uniform walks per query',
                           random_legal=summarize(qs,arrival))
    tmp=PANEL.with_suffix('.tmp')
    tmp.write_bytes(pickle.dumps(panels,protocol=4));tmp.replace(PANEL)
    atomic_json(ROOT/'panels.json',dict(sha=hashlib.sha256(PANEL.read_bytes()).hexdigest(),panels=meta))


@torch.no_grad()
def cross_eval(model,panels,split,tok):
    out={}
    for n in (16,32):
        qs,probes=panels[f'n{n}_{split}']
        metrics,rows=evaluate(model,qs,tok)
        hits=[]
        for j in range(0,len(probes),32):
            lp,mask=probe_logp(model,probes[j:j+32],tok)
            hits.extend(mask.gather(1,lp.argmax(1,keepdim=True)).flatten().tolist())
        out[str(n)]=dict(metrics=metrics,dead=dict(correct=sum(hits),n=len(hits),rate=sum(hits)/len(hits)),
                         dead_hits=hits,rows=rows)
    return out


def run(arm):
    out=ROOT/arm
    out.mkdir(exist_ok=False)
    tok=Tokenizer(256,enable_stop=True)
    torch.set_num_threads(2);torch.manual_seed(SEED)
    meta=json.loads((ROOT/'panels.json').read_text())
    panel_bytes=PANEL.read_bytes()
    assert meta['sha']==hashlib.sha256(panel_bytes).hexdigest()
    panels=pickle.loads(panel_bytes)
    n=16 if arm.startswith('n16') else 32
    quota=14 if arm.endswith('dead') else 0
    model=TransformerLM(len(tok),6,1,128,512,4096,dropout=0).cuda()
    saved=torch.load(SOURCE,map_location='cpu',weights_only=False)
    assert saved['updates']==20000
    model.load_state_dict(saved['model']);del saved
    orig=json.loads((PRIOR/'config.json').read_text())
    assert orig['source_sha']==hashlib.sha256(SOURCE.read_bytes()).hexdigest() and orig['seed']==SEED
    cfg={**orig,'arm':arm,'train_size':n,'quota_in_28':quota,'train_expansion_cap':15,
         'panel_sha':meta['sha'],'dataset':meta['panels'][f'n{n}_test']['dataset'],
         'git':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
         'reused':str(PRIOR) if arm=='n16_original' else None}
    cfg['evaluation_budgets']={'16':[1,2,4,8,15],'32':[1,2,4,8,15,31]}
    atomic_json(out/'config.json',cfg)
    if arm=='n16_original':
        for step in (0,2000,4000,6000,8000):
            if step:
                model.load_state_dict(torch.load(PRIOR/f'step_{step}.pt',map_location='cpu',weights_only=False)['model'])
            val=cross_eval(model,panels,'val',tok)
            assert val['16']['metrics']==normalize_metrics(json.loads((PRIOR/f'val_{step}.json').read_text())['metrics'])
            atomic_json(out/f'val_{step}.json',dict(step=step,eval=val))
    else:
        store=ContextStore(DATA if n==16 else DATA32)
        assert store.fingerprint==cfg['dataset']
        train=Sampler(store,'train',tok,SEED,True)
        opt=torch.optim.AdamW(model.parameters(),lr=orig['lr'],weight_decay=0)
        ndead=0;wins=0;t0=time.monotonic()
        for step in range(STEPS+1):
            if step:
                train.rng=np.random.default_rng([SEED,step])
                qs=[nodes_only(train.question(1)) for _ in range(32)]
                eps=episodes(model,qs,8,tok,False,TrainEpisode,16)
                opt.zero_grad(set_to_none=True)
                full_backward(model,qs,eps,tok,8,rewards=[terminal_reward(ep) for ep in eps])
                probes=training_probes(qs,train,tok,quota)
                ndead+=sum(map(is_dead,probes)); wins+=sum(ep.success for ep in eps)
                local_backward(model,probes,tok)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            if step in EVAL_STEPS:
                val=cross_eval(model,panels,'val',tok)
                atomic_json(out/f'val_{step}.json',dict(step=step,eval=val,elapsed=time.monotonic()-t0,
                            rollout_hits=wins,rollouts=256*step,dead_probes=ndead,expand_slots=28*step))
                print(step,{k:v['dead']['rate'] for k,v in val.items()},flush=True)
            if step and step%2000==0:
                tmp=out/'writing.pt'
                torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,
                                torch_rng=torch.cuda.get_rng_state(),config=cfg),tmp)
                tmp.replace(out/f'step_{step}.pt')
    test=cross_eval(model,panels,'test',tok)
    if arm=='n16_original':
        assert test['16']['rows']==json.loads((PRIOR/'test_8000.json').read_text())['rows']
    atomic_json(out/'complete.json',dict(step=8000,panel_sha=meta['sha'],test=test))


def normalize_metrics(metrics):
    return {k:({**v,'reach':{int(b):rate for b,rate in v['reach'].items()}} if isinstance(v,dict) and 'reach' in v else v)
            for k,v in metrics.items()}


def compare():
    meta=json.loads((ROOT/'panels.json').read_text())
    summary={}
    for arm in ('n16_original','n16_dead','n32_original','n32_dead'):
        data=json.loads((ROOT/arm/'complete.json').read_text())
        assert data['step']==8000 and data['panel_sha']==meta['sha']
        summary[arm]={}
        for n,result in data['test'].items():
            panel=meta['panels'][f'n{n}_test']
            assert result['dead']['n']==panel['dead_prefixes']
            assert result['metrics']['multi_hop']['n']==panel['random_legal']['multi_hop']['n']
            summary[arm][n]=dict(dead=result['dead'],multi_hop=result['metrics']['multi_hop'],
                                 expansion_legal_rate=result['metrics']['legal_rate'])
    atomic_json(ROOT/'comparison.json',dict(panel_sha=meta['sha'],results=summary,panels=meta['panels']))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=['prepare','compare','n16_original','n16_dead','n32_original','n32_dead'])
    args=parser.parse_args()
    if args.arm=='prepare':prepare()
    elif args.arm=='compare':compare()
    else:run(args.arm)
