"""Matched autonomous N64 frontier training and direct supervised reference."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from frontier_rl import (SOURCE, ContextStore, Sampler, Tokenizer, TransformerLM, atomic_json,
                         eval_questions, evaluate, nodes_only, episodes, full_backward,
                         terminal_reward, local_backward, reference_probe)
from frontier_factorial import TrainEpisode
from dfs_warm_rl import device_rows

ROOT=Path('outputs/frontier_n64_goal')


def validation_history(run):
    while True:
        yield from run.glob('val_*.json')
        cfg=json.loads((run/'config.json').read_text())
        if 'parent' not in cfg:
            return
        run=Path(cfg['parent'])


def paired_goal_probes(probes, rng):
    eligible=[]
    for i,(q,h,legal,_) in enumerate(probes):
        if h and q.dst not in legal and len(q.adj[h[-1]] & legal)>=2:
            eligible.append(i)
    count=min(6,len(eligible))
    selected=rng.choice(eligible,count,replace=False).tolist()
    # Preserve the original (reachable but currently unavailable) goal in every
    # selected row. Use two other expansion slots for the two legal goals.
    slots=[i for i,(_,h,_,_) in enumerate(probes) if h and i not in selected]
    slots=iter(rng.choice(slots,2*count,replace=False).tolist())
    result=probes.copy()
    for i in selected:
        q,h,legal,kind=probes[i]
        assert q.prompt[-2]==q.dst and q.dst not in h
        for goal in rng.choice(sorted(q.adj[h[-1]] & legal),2,replace=False):
            goal=int(goal)
            changed=replace(q,dst=goal,prompt=q.prompt[:-2]+[goal,q.prompt[-1]])
            result[next(slots)]=(changed,h,legal,kind)
    return result


def shortest_trace(q,rng):
    back={v:[] for v in q.adj}
    for u,children in q.adj.items():
        for v in children:
            back[v].append(u)
    distance={q.dst:0}
    queue=[q.dst]
    for u in queue:
        for v in back[u]:
            if v not in distance:
                distance[v]=distance[u]+1
                queue.append(v)
    trace=[q.src]
    while trace[-1]!=q.dst:
        u=trace[-1]
        options=sorted(v for v in q.adj[u] if distance.get(v)==distance[u]-1)
        trace.append(int(rng.choice(options)))
    return trace


def supervised(model,qs,rng):
    traces=[shortest_trace(q,rng) for q in qs]
    width=max(map(len,traces))
    x=device_rows([q.prompt+h[:-1]+[0]*(width-len(h)) for q,h in zip(qs,traces)])
    opts=device_rows([q.actions for q in qs])
    logits=model(x)[:,-width:].float().gather(2,opts[:,None].expand(-1,width,-1))
    y=device_rows([[q.actions.index(v) for v in h]+[-100]*(width-len(h)) for q,h in zip(qs,traces)])
    torch.nn.functional.cross_entropy(logits.transpose(1,2),y).backward()


def main(arm,steps,resume_step=0):
    if not 0<=resume_step<steps:
        raise ValueError('resume step must precede the requested endpoint')
    parent=ROOT/arm
    if resume_step and (ROOT/f'{arm}_{resume_step}'/'config.json').is_file():
        parent=ROOT/f'{arm}_{resume_step}'
    out=ROOT/f'{arm}_{steps}' if resume_step else parent
    out.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(9117)
    tok=Tokenizer(256,enable_stop=True)
    store=ContextStore(ROOT/'hard_n64')
    model=TransformerLM(len(tok),6,1,128,512,4096,dropout=0).cuda()
    saved=torch.load(SOURCE,map_location='cpu',weights_only=False)
    assert saved['updates']==20000
    model.load_state_dict(saved['model'])
    opt=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=0)
    train=Sampler(store,'train',tok,9117,True)
    val=eval_questions(store,'val',tok)
    atomic_json(out/'config.json',dict(arm=arm,steps=steps,n=64,train_expansion_budget=15,seed=9117,
                source_sha=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),dataset=store.fingerprint))
    best=-1
    if resume_step:
        prev=json.loads((parent/'config.json').read_text())
        cfg=json.loads((out/'config.json').read_text())
        if {k:v for k,v in prev.items() if k not in ('parent','resume_step')}!={**cfg,'steps':resume_step}:
            raise ValueError('continuation settings differ from the parent run')
        ck=torch.load(parent/f'step_{resume_step}.pt',map_location='cpu',weights_only=False)
        assert ck['step']==resume_step
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        torch.cuda.set_rng_state(ck['rng'])
        shutil.copyfile(parent/'best.pt',out/'best.pt')
        best=max(json.loads(p.read_text())['metrics']['multi_hop']['reach']['15']
                 for p in validation_history(parent))
        atomic_json(out/'config.json',{**cfg,'resume_step':resume_step,'parent':str(parent)})
    t0=time.monotonic()
    for step in range(resume_step+1 if resume_step else 0,steps+1):
        if step:
            rng=train.rng=np.random.default_rng([9117,step])
            qs=[nodes_only(train.question(1)) for _ in range(32)]
            opt.zero_grad(set_to_none=True)
            if arm=='direct_sft':
                supervised(model,qs,rng)
            else:
                eps=episodes(model,qs,8,tok,False,TrainEpisode,16)
                full_backward(model,qs,eps,tok,8,rewards=[terminal_reward(e) for e in eps])
                probes=[(q,[],{q.src},'copy') if j<4 else reference_probe(q,rng,tok,max_expansions=15)
                        for j,q in enumerate(qs)]
                if arm=='rl_paired_goals':
                    probes=paired_goal_probes(probes,rng)
                pair=arm in ('rl_goal_pair','rl_paired_goals')
                local_backward(model,probes,tok,normalize_success=arm in ('rl_normalized','rl_best_reward'),
                               credit_arrival=arm in ('rl_local_arrival','rl_best_reward') or pair,goal_pair=pair)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        if step in (0,100,500,steps) or step%1000==0:
            metrics,_=evaluate(model,val,tok)
            score=metrics['multi_hop']['reach'][15]
            atomic_json(out/f'val_{step}.json',dict(step=step,metrics=metrics,elapsed=time.monotonic()-t0))
            print(step,metrics['start_correct'],metrics['legal_rate'],score,flush=True)
            if score>best or step%4000==0 or step==steps:
                payload=dict(step=step,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state())
                for name in (['best'] if score>best else [])+([f'step_{step}'] if step and (step%4000==0 or step==steps) else []):
                    tmp=out/'writing.pt'
                    torch.save(payload,tmp)
                    tmp.replace(out/(name+'.pt'))
                best=max(best,score)
    test=eval_questions(store,'test',tok)
    for name in ('final','best'):
        chosen=steps
        if name=='best':
            ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
            model.load_state_dict(ck['model']);chosen=ck['step']
        metrics,rows=evaluate(model,test,tok)
        atomic_json(out/(name+'_test.json'),dict(step=chosen,metrics=metrics,rows=rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=('direct_sft','rl_original','rl_normalized','rl_local_arrival','rl_goal_pair','rl_paired_goals','rl_best_reward'))
    parser.add_argument('--steps',type=int,default=24000)
    parser.add_argument('--resume-step',type=int,default=0)
    args=parser.parse_args()
    main(args.arm,args.steps,args.resume_step)
