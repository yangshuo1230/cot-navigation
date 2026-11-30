"""N64 frontier RL and matched N16/N32/N64 curricula, with optional parent returns."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from dfs_warm_rl import device_rows, next_logp
from frontier_n64_goal import ROOT
from frontier_rl import (ContextStore, Sampler, Tokenizer, TransformerLM, atomic_json,
                         episodes, eval_questions, evaluate, full_backward, nodes_only)
from frontier_tiered import ExpansionBonusEpisode, diagnostics

SEED = 9117
POOLS = {16: Path('../cot-navigation-unified/data/n64_short_v1/hard_n16_large'),
         32: Path('outputs/frontier_size_sampling_8k/hard_n32'), 64: ROOT/'hard_n64'}


class ParentEpisode:
    def __init__(self, q):
        self.q = q
        self.actions = []
        self.rewards = []
        self.stack = []
        self.seen = set()
        self.success = False
        self.error = ''
        self.retreat = None

    def take(self, action, tok):
        stack = self.stack
        children = self.q.adj[stack[-1]] - self.seen if stack else {self.q.src}
        self.actions.append(action)
        if len(stack) >= 2 and action == stack[-2]:
            if self.retreat is None:
                self.retreat = not children
            stack.pop()
            self.rewards.append(0.)
            return
        if self.retreat:
            self.rewards[-1] = 2.
        self.retreat = None
        if action not in children:
            self.error = 'invalid'
            self.rewards.append(-3.)
            return
        self.success = action == self.q.dst
        self.rewards.append(3. if self.success else .1 if stack else 1.)
        stack.append(action)
        self.seen.add(action)

    def returns(self):
        return np.cumsum(self.rewards[::-1])[::-1]


def paired_history(q, history):
    """Return an explicit prefix only if each first visit has an unambiguous parent."""
    ep = ParentEpisode(q)
    for node in history:
        if ep.stack:
            parents = [u for u in ep.seen if node in q.adj[u]]
            if len(parents) != 1 or parents[0] not in ep.stack:
                return None
            while ep.stack[-1] != parents[0]:
                ep.take(ep.stack[-2], None)
        ep.take(node, None)
        assert not ep.error
    return ep


@torch.no_grad()
def fixed_score(model, panel, explicit):
    c = Counter(total=len(panel))
    live = []
    for q,h,legal,_ in panel:
        ep = paired_history(q,h)
        if ep is None:
            continue
        c['paired'] += 1
        live.append((q,ep,list(ep.actions if explicit else h),legal))
    while live:
        by_length = defaultdict(list)
        for row in live:
            by_length[len(row[2])].append(row)
        live = []
        for group in by_length.values():
            for start in range(0,len(group),64):
                part = group[start:start+64]
                x = device_rows([q.prompt+h for q,_,h,_ in part])
                opts = device_rows([q.actions for q,_,_,_ in part])
                choices = opts.gather(1,next_logp(model,x,opts).argmax(1,keepdim=True)).flatten().tolist()
                for (q,ep,h,legal),a in zip(part,choices):
                    if not explicit:
                        c['recovered'] += int(a in legal)
                        continue
                    back = len(ep.stack)>=2 and a==ep.stack[-2]
                    if len(h)==len(ep.actions) and ep.retreat is None:
                        c['first_parent'] += int(back)
                    if back and q.adj[ep.stack[-1]]-ep.seen:
                        c['passed_branch'] += 1
                    ep.take(a,None)
                    if back:
                        live.append((q,ep,ep.actions.copy(),legal))
                    elif not ep.error:
                        c['recovered'] += 1
    return dict(c)


@torch.no_grad()
def score(model, qs, tok, cls):
    c = Counter()
    rows = []
    for off in range(0,len(qs),32):
        batch = episodes(model,qs[off:off+32],1,tok,True,cls,2*len(qs[0].actions))
        for ep in batch:
            q = ep.q
            rows.append([int(q.index),ep.actions,bool(ep.success)])
            if q.dst in q.adj[q.src] or q.src==q.dst:
                continue
            c['multi'] += 1
            c['reach'] += int(ep.success)
            seen=set()
            frontier={q.src}
            stack=[]
            needed=False
            recovered=False
            for a in ep.actions:
                back=cls is ParentEpisode and len(stack)>=2 and a==stack[-2]
                children=q.adj[stack[-1]]-seen if stack else {q.src}
                if stack and not children and frontier and q.dst not in frontier:
                    needed=True
                if back:
                    stack.pop()
                    continue
                if a not in (children if cls is ParentEpisode else frontier):
                    break
                if needed and a!=q.dst:
                    recovered=True
                needed=False
                stack.append(a)
                seen.add(a)
                frontier=(frontier|q.adj[a])-seen
            c['recovered_then_reached'] += int(recovered and ep.success)
    return dict(c),rows


def main(depth,protocol,schedule,entropy_beta=0.):
    explicit = protocol=='explicit'
    curriculum = schedule=='course'
    cls = ParentEpisode if explicit else ExpansionBonusEpisode
    out=ROOT/f'matrix40k_L{depth}_{protocol}_{schedule}'
    if entropy_beta:
        out=out.with_name(f'{out.name}_entropy{entropy_beta:g}')
    tok=Tokenizer(256,enable_stop=True)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    stores={n:ContextStore(path) for n,path in POOLS.items()}
    samplers={n:Sampler(s,'train',tok,SEED,True) for n,s in stores.items()}
    val={n:eval_questions(stores[n],'val',tok) for n in (16,64)}
    reference=TransformerLM(len(tok),6,1,128,512,4096,dropout=0).cuda()
    panel_ck=torch.load(ROOT/'rl_normalized_48000/step_48000.pt',map_location='cpu',weights_only=False)
    reference.load_state_dict(panel_ck['model'])
    direct_rng=panel_ck['rng']
    del panel_ck
    _,rows=evaluate(reference,val[64],tok)
    _,panel=diagnostics(reference,val[64],rows,tok)
    assert len(panel)==140
    del reference
    start=20000 if not explicit and not curriculum and not entropy_beta else 0
    src=(ROOT/f'rtg_sft20k_L{depth}_bonus01_k16_T2_20k/step_20000.pt' if start
         else Path(f'outputs/n16_lookup_sft_20k/L{depth}/milestone_20000.pt'))
    model=TransformerLM(len(tok),depth,1,128,512,4096,dropout=0).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=0)
    ck=torch.load(src,map_location='cpu',weights_only=False)
    assert ck['step' if start else 'updates']==20000
    model.load_state_dict(ck['model'])
    if start:
        opt.load_state_dict(ck['optimizer'])
        torch.cuda.set_rng_state(ck['rng'])
    elif not explicit and not curriculum:
        torch.cuda.set_rng_state(direct_rng)
    else:
        torch.cuda.manual_seed(SEED)
    del ck
    out.mkdir(exist_ok=False)
    atomic_json(out/'config.json',dict(depth=depth,protocol=protocol,schedule=schedule,start=start,end=40000,
        parent=str(src),sha256=hashlib.sha256(src.read_bytes()).hexdigest(),temperature=2,rollouts=16,queries=32,
        seed=SEED,entropy_beta=entropy_beta,git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        pools={n:s.fingerprint for n,s in stores.items()}))
    exposure=Counter()
    for step in range(start,40001):
        if step>start:
            rng=np.random.default_rng([SEED,48000+step])
            sizes=[64]*32
            if curriculum:
                proportions=(1,0,0) if step<=10000 else (.3,.7,0) if step<=20000 else (.15,.15,.70)
                sizes=np.random.default_rng([SEED,step,32]).choice([16,32,64],32,p=proportions)
            opt.zero_grad(set_to_none=True)
            for n,count in sorted(Counter(sizes).items()):
                sampler=samplers[n]
                sampler.rng=rng
                qs=[nodes_only(sampler.question(1)) for _ in range(count)]
                eps=episodes(model,qs,16,tok,False,cls,int(n)*(2 if explicit else 1),2.)
                full_backward(model,qs,eps,tok,16,step_returns=[e.returns() for e in eps],
                              temperature=2.,batch_episodes=512,entropy_beta=entropy_beta)
                exposure[int(n)]+=count
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step==start+1 or step%100==0:
                print('update',step,dict(exposure),flush=True)
        if step==start or step%1000==0:
            result={}
            for n,qs in val.items():
                metrics,rows=score(model,qs,tok,cls)
                result[str(n)]=dict(metrics=metrics,rows=rows)
            result['fixed']=fixed_score(model,panel,explicit)
            if not explicit:
                _,rows=evaluate(model,val[64],tok)
                result['legacy'],_=diagnostics(model,val[64],rows,tok,panel)
            atomic_json(out/f'val_{step}.json',result)
            print('eval',step,result['64']['metrics'],result['fixed'],flush=True)
        if step>start and step%5000==0:
            tmp=out/'writing.pt'
            torch.save(dict(step=step,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state()),tmp)
            tmp.replace(out/f'step_{step}.pt')
    test=eval_questions(stores[64],'test',tok)
    metrics,rows=score(model,test,tok,cls)
    atomic_json(out/'final_test.json',dict(metrics=metrics,rows=rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('depth',type=int,choices=(6,12))
    parser.add_argument('protocol',choices=('implicit','explicit'))
    parser.add_argument('schedule',choices=('direct','course'))
    parser.add_argument('--entropy-beta',type=float,choices=(0.,.01),default=0.)
    args=parser.parse_args()
    main(args.depth,args.protocol,args.schedule,args.entropy_beta)
