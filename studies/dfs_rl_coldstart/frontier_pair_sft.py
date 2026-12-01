"""Paired first-discovery SFT for global frontier and explicit local navigation."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import random
import subprocess

import numpy as np
import torch
import torch.nn.functional as F

from dfs_warm_rl import Sampler, device_rows, probe_logp, query
from frontier_rl import ContextStore, Tokenizer, TransformerLM, atomic_json


def parents_of(q):
    parents={v:set() for v in q.adj}
    for u,children in q.adj.items():
        for v in children:
            parents[v].add(u)
    return parents


def moves(q,parents,seen,u):
    parents_seen=parents[u]&seen
    options=q.adj[u]|parents_seen
    for p in parents_seen:
        options=options|q.adj[p]
    return options-{u}


def route(q,parents,seen,u,dst,rng):
    # BFS over visited waypoints only. Random queue order breaks shortest-path ties.
    queue=[u]
    previous={u:None}
    for here in queue:
        legal=moves(q,parents,seen,here)
        if dst in legal:
            path=[dst]
            while here!=u:
                path.append(here)
                here=previous[here]
            return path[::-1]
        new=sorted((legal & seen)-previous.keys())
        rng.shuffle(new)
        for v in new:
            previous[v]=here
        queue.extend(new)
    raise AssertionError('frontier node unreachable by local navigation')


def demonstration(q,tok,rng,nav_rng,explicit):
    parents=parents_of(q) if explicit else None
    seen={q.src}
    frontier=q.adj[q.src]-seen
    h=[q.src]
    while q.dst not in seen and frontier:
        v=q.dst if q.dst in frontier else rng.choice(sorted(frontier))
        h.extend(route(q,parents,seen,h[-1],v,nav_rng) if explicit else [v])
        seen.add(v)
        frontier=(frontier|q.adj[v])-seen
    assert (q.dst in seen)==bool(q.label)
    return h+[tok.yes if q.dst in seen else tok.no]


def teacher_loss(model,qs,traces,tok):
    width=max(map(len,traces))
    n=len(qs[0].prompt)
    x=device_rows([q.prompt+h[:-1]+[tok.pad]*(width-len(h)) for q,h in zip(qs,traces)])
    opts=device_rows([q.actions for q in qs])
    y=device_rows([[q.actions.index(v) for v in h]+[-100]*(width-len(h)) for q,h in zip(qs,traces)])
    logits=model(x)[:,n-1:].float().gather(2,opts[:,None,:].expand(-1,width,-1))
    return F.cross_entropy(logits.transpose(1,2),y,reduction='sum'),sum(map(len,traces))


def frontier_at(q,seen):
    return set().union(*(q.adj[v] for v in seen))-seen


def allowed(q,h,tok,explicit,parents):
    if not h:return {q.src}
    if h[-1]==q.dst:return {tok.yes}
    seen=set(h)
    frontier=frontier_at(q,seen)
    if not frontier:return {tok.no}
    opts=moves(q,parents,seen,h[-1]) if explicit else frontier
    return {q.dst} if q.dst in opts else opts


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


def main(depth,protocol,resume=None,end=20000):
    explicit=protocol=='explicit'
    torch.manual_seed(0);torch.set_num_threads(2)
    tok=Tokenizer(256,enable_stop=True)
    model=TransformerLM(len(tok),depth,1,128,512,4096,dropout=0).cuda()
    store=ContextStore(Path('../cot-navigation-unified/data/n64_short_v1/hard_n16_large'))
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
    out=Path(f'outputs/n16_paired_frontier_sft_{end//1000}k')/f'L{depth}_{protocol}'
    out.mkdir(parents=True,exist_ok=False)
    atomic_json(out/'config.json',dict(protocol=protocol,depth=depth,seed=0,sampling_seed=9117,
                n=16,batch=64,steps=end,parent=str(resume) if resume else None,start=start,lr=.0003,warmup=100,weight_decay=0,
                data=store.fingerprint,git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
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


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('depth',type=int,choices=(6,12))
    p.add_argument('protocol',choices=('implicit','explicit'))
    p.add_argument('--resume',type=Path)
    p.add_argument('--end',type=int,default=20000)
    a=p.parse_args();main(a.depth,a.protocol,a.resume,a.end)
