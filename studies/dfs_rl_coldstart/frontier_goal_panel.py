"""Freeze validation prefixes from the original full_0 runs for matched scoring."""
from dataclasses import replace
import json

import numpy as np
import torch

from frontier_n64_goal import ROOT
from frontier_rl import (ContextStore, FrontierEpisode, Tokenizer, TransformerLM,
                         atomic_json, eval_questions, evaluate, probe_logp)

PANEL=ROOT/'full_0_goal_panel.json'


def read_panel(questions):
    by_id={q.index:q for q in questions}
    panels={}
    for kind,records in json.loads(PANEL.read_text()).items():
        probes=[]
        for index,history,goal in records:
            q=by_id[index]
            if q.dst!=goal:
                assert q.prompt[-2]==q.dst
                q=replace(q,dst=goal,prompt=q.prompt[:-2]+[goal,q.prompt[-1]])
            legal=set().union(*(q.adj[v] for v in history))-set(history)
            assert (goal in legal)==(kind!='dead')
            probes.append((q,history,legal,'expand'))
        panels[kind]=probes
    return panels


@torch.no_grad()
def score_panel(model,panels,tok):
    stats={}
    for kind,probes in panels.items():
        probabilities=[]
        top=legal_top=0
        for i in range(0,len(probes),64):
            chunk=probes[i:i+64]
            lp,legal=probe_logp(model,chunk,tok)
            goals=lp.new_tensor([q.actions.index(q.dst) for q,_,_,_ in chunk],dtype=torch.long)[:,None]
            chosen=lp.argmax(1,keepdim=True)
            probabilities.extend(lp.gather(1,goals).exp().flatten().tolist())
            top+=(chosen==goals).sum().item()
            legal_top+=legal.gather(1,chosen).sum().item()
        stats[kind]=dict(n=len(probes),mean_goal_probability=float(np.mean(probabilities)),
                         median_goal_probability=float(np.median(probabilities)),
                         goal_top=top,legal_top=legal_top)
    return stats


def prepare():
    from frontier_tiered import dead
    tok=Tokenizer(256,enable_stop=True)
    questions=eval_questions(ContextStore(ROOT/'hard_n64'),'val',tok)
    model=TransformerLM(len(tok),6,1,128,512,4096,dropout=0).cuda().eval()
    def load(step):
        folder='rl_normalized_48000' if step==48000 else 'full_0'
        ck=torch.load(ROOT/folder/f'step_{step}.pt',map_location='cpu',weights_only=False)
        assert ck['step']==step
        model.load_state_dict(ck['model'])
    available={}
    blocked={}
    for step in (48000,64000,72000):
        load(step)
        _,rows=evaluate(model,questions,tok)
        for q,(index,actions,_,_) in zip(questions,rows,strict=True):
            if q.src==q.dst or q.dst in q.adj[q.src]:
                continue
            ep=FrontierEpisode(q)
            first_dead=True
            for action in actions:
                key=(index,tuple(ep.actions))
                if ep.seen and q.dst in ep.legal:
                    available[key]=q.dst
                    break
                if first_dead and dead(q,ep.actions,ep.legal):
                    blocked[key]=(q.dst,sorted(ep.legal))
                    first_dead=False
                ep.take(action,tok)
    rng=np.random.default_rng(251129)
    assert (len(available),len(blocked))==(170,301)
    atomic_json(PANEL,dict(available=[[i,h,g] for (i,h),g in available.items()],
                           dead=[[i,h,g] for (i,h),(g,_) in blocked.items()],
                           twin=[[i,h,int(rng.choice(opts))] for (i,h),(_,opts) in blocked.items()]))
    panels=read_panel(questions)
    for step in range(48000,72001,4000):
        load(step)
        atomic_json(ROOT/f'full_0_goal_scores_{step}.json',score_panel(model,panels,tok))


if __name__=='__main__':
    prepare()
