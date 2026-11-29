"""N64 continuation with undiscounted arrival and dead-end recovery rewards."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from dfs_warm_rl import probe_logp
from frontier_factorial import TrainEpisode
from frontier_n64_goal import ROOT
from frontier_rl import (ContextStore, FrontierEpisode, Sampler, Tokenizer, TransformerLM,
                         atomic_json, episodes, eval_questions, evaluate, full_backward,
                         nodes_only, reference_probe)


def dead(q,h,legal):
    return bool(h and legal and not (q.adj[h[-1]]-set(h)))


def terminal(ep):
    if ep.success:
        return 3
    if ep.error=='budget':
        return 0
    if ep.actions[-1]==ep.q.dst:
        return -3
    return -2 if dead(ep.q,ep.actions[:-1],ep.legal) else -1


def probes_for(qs,eps,rng,tok):
    probes=[(q,[],{q.src},'copy') for q in qs[:4]]
    failures={}
    for ep in eps:
        if ep.error=='illegal_expansion':
            history=tuple(ep.actions[:-1])
            failures.setdefault(id(ep.q),{})[history]=(ep.q,list(history),ep.legal,'expand')
    groups=list(failures.values())
    for i in rng.permutation(len(groups))[:14]:
        choices=list(groups[i].values())
        probes.append(choices[rng.integers(len(choices))])
    replay=len(probes)-4
    for i in rng.choice(len(qs),32-len(probes),replace=False):
        probes.append(reference_probe(qs[i],rng,tok,max_expansions=15))
    return probes,replay


def local_rewards(valid,goal,dead_end,copy):
    score=torch.where(valid,2*dead_end.long(),-1-dead_end.long())
    score=torch.where(copy,2*valid.long()-1,score)
    return torch.where(goal & ~copy,torch.where(valid,3,-3),score).float()


def local_update(model,probes,tok):
    lp,legal=probe_logp(model,probes,tok)
    with torch.no_grad():
        proposal=.5*lp.exp()+.5/lp.size(1)
        a=proposal.multinomial(64,replacement=True)
        valid=legal.gather(1,a)
        goals=a.new_tensor([q.actions.index(q.dst) for q,_,_,_ in probes])[:,None]
        at_dead=legal.new_tensor([dead(q,h,L) for q,h,L,_ in probes])[:,None]
        copy=legal.new_tensor([not h for _,h,_,_ in probes])[:,None]
        score=local_rewards(valid,a==goals,at_dead,copy)
        ratio=(lp-proposal.log()).gather(1,a)
        weights=ratio.exp()*(score-score.mean(1,keepdim=True))*(64/63)
        # Preserve the normalized start-copy objective from the parent.
        copy_rows=copy[:,0]
        weights[copy_rows]=0
        hit=copy_rows & valid.any(1)
        weights[hit]=64*ratio[hit].masked_fill(~valid[hit],-torch.inf).softmax(1)
    (-.5*(weights*lp.gather(1,a)).mean()).backward()
    return valid.any(1)


def diagnostics(model,qs,rows,tok,fixed=None):
    panel=[];correct=premature=0
    for q,(index,actions,_,_) in zip(qs,rows,strict=True):
        assert q.index==index
        if q.dst==q.src or q.dst in q.adj[q.src]:
            continue
        ep=FrontierEpisode(q)
        for a in actions[:16]:
            if ep.seen and q.dst in ep.legal:
                break
            if dead(q,ep.actions,ep.legal):
                panel.append((q,ep.actions.copy(),ep.legal,'expand'))
                correct+=a in ep.legal
                premature+=a==q.dst
                break
            ep.take(a,tok)
    fixed=panel if fixed is None else fixed
    fixed_hits=0
    with torch.no_grad():
        for j in range(0,len(fixed),64):
            lp,mask=probe_logp(model,fixed[j:j+64],tok)
            fixed_hits+=mask.gather(1,lp.argmax(1,keepdim=True)).sum().item()
    return dict(own=len(panel),switched=correct,premature=premature,
                fixed=len(fixed),fixed_switched=fixed_hits),fixed


def main(out,end):
    start=48000
    assert end>start
    parent=ROOT/'rl_normalized_48000'
    cfg=json.loads((parent/'config.json').read_text())
    src=parent/'step_48000.pt'
    ck=torch.load(src,map_location='cpu',weights_only=False)
    store=ContextStore(ROOT/'hard_n64')
    assert cfg['dataset']==store.fingerprint and ck['step']==start
    out.mkdir(parents=True,exist_ok=False)
    tok=Tokenizer(256,enable_stop=True)
    model=TransformerLM(len(tok),6,1,128,512,4096,dropout=0).cuda()
    model.load_state_dict(ck['model'])
    opt=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=0)
    opt.load_state_dict(ck['optimizer'])
    torch.cuda.set_rng_state(ck['rng'])
    atomic_json(out/'config.json',dict(parent=str(src),sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        dataset=store.fingerprint,git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        start=start,end=end,seed=cfg['seed'],queries=32,rollouts=8,local_draws=64,budget=15,
        copy_slots=4,max_failure_slots=14,ordinary=0,dead_end=2,goal=3,discount=1))
    train=Sampler(store,'train',tok,cfg['seed'],True)
    val=eval_questions(store,'val',tok)
    fixed=None;best=-1;replays=0;with_legal=0
    for step in range(start,end+1):
        if step>start:
            rng=train.rng=np.random.default_rng([cfg['seed'],step])
            qs=[nodes_only(train.question(1)) for _ in range(32)]
            eps=episodes(model,qs,8,tok,False,TrainEpisode,16)
            opt.zero_grad(set_to_none=True)
            full_backward(model,qs,eps,tok,8,rewards=[terminal(e) for e in eps])
            probes,n=probes_for(qs,eps,rng,tok)
            hits=local_update(model,probes,tok)
            replays+=n;with_legal+=hits[4:4+n].sum().item()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step==start+1:
                print('first update',step,'failure probes',n,flush=True)
        if step%1000==0 or step in (start+100,end):
            metrics,rows=evaluate(model,val,tok)
            diag,fixed=diagnostics(model,val,rows,tok,fixed)
            score=metrics['multi_hop']['reach'][15]
            atomic_json(out/f'val_{step}.json',dict(step=step,metrics=metrics,dead=diag,
                        replay_rows=replays,replay_with_legal=with_legal))
            print(step,score,diag,flush=True)
            names=['best'] if score>best else []
            best=max(best,score)
            if step>start and (step%4000==0 or step==end):
                names.append(f'step_{step}')
            for name in names:
                tmp=out/'writing.pt'
                torch.save(dict(step=step,model=model.state_dict(),optimizer=opt.state_dict(),
                                rng=torch.cuda.get_rng_state()),tmp)
                tmp.replace(out/(name+'.pt'))
    qs=eval_questions(store,'test',tok)
    for name in ('final','best'):
        chosen=end
        if name=='best':
            ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
            model.load_state_dict(ck['model']);chosen=ck['step']
        metrics,rows=evaluate(model,qs,tok)
        diag,_=diagnostics(model,qs,rows,tok)
        atomic_json(out/f'{name}_test.json',dict(step=chosen,metrics=metrics,dead=diag,rows=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'tiered_dead_72k')
    p.add_argument('--end',type=int,default=72000)
    args=p.parse_args()
    main(args.out,args.end)
