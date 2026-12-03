"""Paired first-discovery SFT for global frontier and explicit local navigation."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import random
from cot_navigation.tools.envcheck import _source_fingerprint

import numpy as np
import torch
import torch.nn.functional as F

from cot_navigation.data.reachability.frontier import Sampler, query, demonstration, parents_of, allowed, frontier_at
from cot_navigation.data.reachability.dataset import ContextStore
from cot_navigation.data.reachability.shards import atomic_json
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.models.transformer import TransformerLM


def device_rows(rows, device):
    return torch.tensor(rows, device=device, dtype=torch.long)


def probe_logp(model, probes, tok):
    device = next(model.parameters()).device
    rows = [q.prompt+h for q,h,_,_ in probes]
    last = device_rows([len(r)-1 for r in rows], device)
    width = max(map(len,rows))
    x = device_rows([r+[tok.pad]*(width-len(r)) for r in rows], device)
    logits = model(x)[torch.arange(len(x),device=device),last].float()
    opts = device_rows([q.actions for q,_,_,_ in probes], device)
    mask = torch.tensor([[v in legal for v in q.actions] for q,_,legal,_ in probes], device=device)
    return logits.gather(1,opts).log_softmax(1), mask


def teacher_loss(model,qs,traces,tok):
    device = next(model.parameters()).device
    width=max(map(len,traces))
    n=len(qs[0].prompt)
    x=device_rows([q.prompt+h[:-1]+[tok.pad]*(width-len(h)) for q,h in zip(qs,traces)], device)
    opts=device_rows([q.actions for q in qs], device)
    y=device_rows([[q.actions.index(v) for v in h]+[-100]*(width-len(h)) for q,h in zip(qs,traces)], device)
    logits=model(x)[:,n-1:].float().gather(2,opts[:,None,:].expand(-1,width,-1))
    return F.cross_entropy(logits.transpose(1,2),y,reduction='sum'),sum(map(len,traces))


def greedy(model,rows,tok,explicit,limit):
    # Rows may begin with a supplied legal prefix. Stop at the first error.
    histories=[list(h) for _,h in rows]
    parents=[parents_of(q) for q,_ in rows]
    statuses=['budget']*len(rows)
    live=list(range(len(rows)))
    for _ in range(limit):
        if not live:break
        probes=[]
        for j in live:
            q=rows[j][0];h=histories[j]
            probes.append((q,h,allowed(q,h,tok,explicit,parents[j]),''))
        lp,mask=probe_logp(model,probes,tok)
        choices=lp.argmax(1)
        valid=mask.gather(1,choices[:,None]).flatten().tolist()
        remaining=[]
        for j,pick,ok in zip(live,choices.tolist(),valid):
            q,initial=rows[j];h=histories[j];v=q.actions[pick]
            h.append(v)
            if not ok:statuses[j]='invalid'
            elif v in (tok.yes,tok.no):statuses[j]='complete'
            elif initial and v not in initial:statuses[j]='recovered'
            else:remaining.append(j)
        live=remaining
    return statuses,histories


@torch.no_grad()
def evaluate(model,qs,tok,explicit):
    counts=Counter()
    ce=tokens=0
    for off in range(0,len(qs),32):
        group=qs[off:off+32]
        demos=[demonstration(q,tok,random.Random(q.index),random.Random(321+q.index),explicit) for q in group]
        s,n=teacher_loss(model,group,demos,tok);ce+=s.item();tokens+=n
        status,hs=greedy(model,[(q,[]) for q in group],tok,explicit,128)
        dead=[];pairs=[]
        for q,h,st,ref in zip(group,hs,status,demos):
            counts['queries']+=1;counts['start_correct']+=h[0]==q.src
            counts['joint_correct']+=st=='complete'
            counts['rollout_limit']+=st=='budget'
            counts['positive' if q.label else 'negative']+=st=='complete'
            children=sorted(q.adj[q.src]-{q.src})
            if len(children)>=2:
                for g in random.Random(q.index).sample(children,2):
                    twin=replace(q,dst=g,prompt=q.prompt[:-2]+[g,q.prompt[-1]])
                    pairs.append((twin,[q.src],{g},''))
            for i in range(1,len(ref)-1):
                hist=ref[:i];seen=set(hist);fr=frontier_at(q,seen)
                if not fr or q.dst in fr or q.dst in seen:continue
                if not(q.adj[hist[-1]]-seen):
                    dead.append((q,hist))
                    break
        if dead:
            sts,_=greedy(model,dead,tok,explicit,128)
            counts['dead_queries']+=len(dead)
            counts['dead_recovered']+=sts.count('recovered')
        if pairs:
            lp,mask=probe_logp(model,pairs,tok)
            wins=mask.gather(1,lp.argmax(1,keepdim=True)).reshape(-1,2).all(1)
            counts['goal_pairs']+=len(wins);counts['goal_both']+=int(wins.sum())
    return dict(counts,loss=ce/tokens)


def train(depth, protocol, data, out, resume=None, end=20000):
    explicit=protocol=='explicit'
    torch.manual_seed(0);torch.set_num_threads(2)
    tok=Tokenizer(256,enable_stop=True)
    model=TransformerLM(len(tok),depth,1,128,512,4096,dropout=0).cuda()
    store=ContextStore(data)
    sampler=Sampler(store,'train',tok,9117,True)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=0.)
    start=0
    if resume:
        ck=torch.load(resume,map_location='cpu',weights_only=False)
        start=ck['updates']
        assert 0<start<end
        assert (ck['config']['depth'],ck['config']['protocol'],ck['config']['data'])==(depth,protocol,store.fingerprint)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
    out.mkdir(parents=True,exist_ok=False)
    atomic_json(out/'config.json',dict(protocol=protocol,depth=depth,seed=0,sampling_seed=9117,
                n=16,batch=64,steps=end,parent=str(resume) if resume else None,start=start,lr=.0003,warmup=100,weight_decay=0,
                data=store.fingerprint,source_sha256=_source_fingerprint(Path(__file__).resolve().parents[4])))
    panels={name:[query(store,int(i),tok) for i in store.indices(name)] for name in ('val','test')}
    loss_sum=0.;token_count=0
    for step in range(start+1 if resume else 0,end+1):
        if step:
            sampler.rng=np.random.default_rng([9117,step])
            rng=random.Random(2*step);nav_rng=random.Random(2*step+1)
            qs=[sampler.question(j%2) for j in range(64)]
            traces=[demonstration(q,tok,rng,nav_rng,explicit) for q in qs]
            opt.zero_grad(set_to_none=True)
            loss,tokens=teacher_loss(model,qs,traces,tok)
            (loss/tokens).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.param_groups[0]['lr']=3e-4*min(1.,step/100)
            opt.step()
            loss_sum+=loss.detach().item();token_count+=tokens
            if step==start+1 or step%100==0:print('update',step,'token_ce',loss_sum/token_count,flush=True)
        if step in (0,100,500) or step%1000==0:
            metrics=evaluate(model,panels['val'],tok,explicit)
            metrics['train_loss']=loss_sum/token_count if token_count else None
            loss_sum=0.;token_count=0
            atomic_json(out/f'val_{step}.json',metrics)
            print('val',step,metrics,flush=True)
        if step==2000 or step==end or (step and step%5000==0):
            temp=out/'writing.pt'
            torch.save(dict(updates=step,model=model.state_dict(),optimizer=opt.state_dict(),
                            config=json.loads((out/'config.json').read_text())),temp)
            temp.replace(out/f'milestone_{step}.pt')
    atomic_json(out/'final_test.json',evaluate(model,panels['test'],tok,explicit))


def cli(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('depth',type=int,choices=(6,12))
    p.add_argument('protocol',choices=('implicit','explicit'))
    p.add_argument('--resume',type=Path)
    p.add_argument('--end',type=int,default=20000)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a=p.parse_args(argv)
    train(a.depth, a.protocol, a.data, a.out, a.resume, a.end)
