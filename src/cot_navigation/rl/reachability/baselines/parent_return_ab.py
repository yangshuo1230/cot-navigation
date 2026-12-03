"""Matched RL comparison: compressed DFS vs emitting each immediate parent on return."""
import argparse
import gzip
import hashlib
import json
import subprocess
import time
from collections import Counter
from pathlib import Path
from .parent_history import pair_metrics, sample_pairs

import numpy as np
import torch

from .dfs_warm_rl import (DATA, LOOKUP, ContextStore, Episode, Graphs, Sampler, Tokenizer,
                         TransformerLM, action_logp, atomic_json, branching_negative, episodes,
                         full_backward, lookup_eval, make_eval, probe_logp, query, state, validate_nodes)


SOURCE = Path('outputs/n16_lookup_sft_20k/L6/milestone_20000.pt')
KINDS = ('copy','edge','yes','no','return_first','return_deep','after_return','exhaust_return')


def parent_state(e,tok):
    if not e.actions:
        return 'copy',{e.q.src}
    u=e.stack[-1]
    if u==e.q.dst:
        return 'yes',{tok.yes}
    legal=e.q.adj[u]-e.seen
    if legal:
        return 'edge',legal
    if len(e.stack)>1:
        return 'return',{e.stack[-2]}
    return 'no',{tok.no}


class ParentEpisode(Episode):
    def take(self,token,tok):
        kind,legal=parent_state(self,tok)
        self.actions.append(token)
        if token in (tok.yes,tok.no):
            self.pred=int(token==tok.yes)
        if token not in legal:
            self.error='invalid_'+kind
            return
        if kind=='copy':
            self.start_correct=True
            self.prefix=1
        elif kind=='edge':
            self.stack.append(token)
            self.seen.add(token)
            self.prefix+=1
        elif kind=='return':
            self.stack.pop()
        else:
            assert self.pred==self.q.label
            self.success=True


def expand(q,visits,no):
    """Render returns from a compressed first-visit order, independent of ParentEpisode."""
    history=[q.src]; stack=[q.src];seen={q.src}
    for child in visits[1:]:
        while len(stack)>1 and not (q.adj[stack[-1]]-seen):
            stack.pop();history.append(stack[-1])
        if child not in q.adj[stack[-1]]-seen:
            raise ValueError('invalid first visits')
        history.append(child);stack.append(child);seen.add(child)
    if no:
        history.extend(reversed(stack[:-1]))
    return history


def audited(q,actions,parent,tok):
    if not actions or actions[-1] not in (tok.yes,tok.no) or (actions[-1]==tok.yes)!=q.label:
        return False
    nodes=actions[:-1]
    visits=list(dict.fromkeys(nodes)) if parent else nodes
    if not validate_nodes(visits,q.label,q.adj,q.src,q.dst,tok,False)['valid']:
        return False
    return not parent or nodes==expand(q,visits,not q.label)


def collect_cases(q,tok,rng):
    # Both arms use one common legal traversal. A return run is one decision in
    # the compressed arm and one or more parent tokens in the other arm.
    choices={k:[] for k in KINDS}
    imp=[]; explicit=[]; stack=[q.src]; seen={q.src}
    def put(kind,il,el):
        choices[kind].append((q,list(imp),list(explicit),il,el,kind))
    put('copy',{q.src},{q.src})
    imp.append(q.src);explicit.append(q.src)
    while True:
        if stack[-1]==q.dst:
            put('yes',{tok.yes},{tok.yes});break
        active=next((j for j in reversed(range(len(stack))) if q.adj[stack[j]]-seen),None)
        legal={tok.no} if active is None else q.adj[stack[active]]-seen
        cut=0 if active is None else active
        returns=0
        while len(stack)-1>cut:
            parent=stack[-2]
            if active is None:
                put('exhaust_return',legal,{parent})
            else:
                put('return_deep' if returns else 'return_first',legal,{parent})
            explicit.append(parent);stack.pop();returns+=1
        if active is None:
            put('no',legal,legal);break
        put('after_return' if returns else 'edge',legal,legal)
        nxt=int(rng.choice(sorted(legal)))
        stack.append(nxt);seen.add(nxt);imp.append(nxt);explicit.append(nxt)
    return choices


def sample_cases(sampler,n):
    buckets={k:[] for k in KINDS}
    while any(len(v)<n for v in buckets.values()):
        q=sampler.question(int(sampler.rng.integers(2)))
        cases=collect_cases(q,sampler.tok,sampler.rng)
        for kind,b in buckets.items():
            if len(b)<n and cases[kind]:
                b.append(cases[kind][int(sampler.rng.integers(len(cases[kind])))])
    return [v for b in buckets.values() for v in b]


def render_cases(cases,parent):
    return [(q,e if parent else h,el if parent else il,k) for q,h,e,il,el,k in cases]


def single_child_returns(q,tok,rng):
    cases=collect_cases(q,tok,rng)
    result=[]
    for row in render_cases(cases['return_deep']+cases['exhaust_return'],True):
        _,history,legal,_=row
        # On a DAG the preceding token is the child exactly when we just popped it.
        if len(history)>=2 and q.adj[history[-1]]=={history[-2]}:
            result.append((q,history,legal,'single_child_return'))
    return result


def replace_return_rows(pairs,sampler,count):
    result=list(pairs)
    for i in range(count):
        candidates=[]
        while not candidates:
            q=sampler.question(int(sampler.rng.integers(2)))
            candidates=single_child_returns(q,sampler.tok,sampler.rng)
        result[i]=(pairs[i][0],candidates[int(sampler.rng.integers(len(candidates)))])
    return result


def fixed_return_panel(directories,split,store,tok):
    # Both new policies see the same union of prefixes from the old policies.
    cases={}
    for directory in directories:
        step=json.loads((directory/'complete.json').read_text())['step']
        name=f'val_{step}' if split=='val' else 'test'
        with gzip.open(directory/(name+'.jsonl.gz'),'rt') as trace:
            for line in trace:
                i,_,actions,_,_=json.loads(line)
                q=query(store,i,tok)
                if not branching_negative(q):
                    continue
                ep=ParentEpisode(q)
                popped=False
                for a in actions:
                    kind,legal=parent_state(ep,tok)
                    names=[]
                    if popped and kind=='return' and ep.stack[-2]!=q.src:
                        names.append('fixed_repeat_internal')
                        if len(q.adj[ep.stack[-1]])==1:
                            names.append('fixed_single_internal')
                    if popped and kind=='edge':
                        names.append('fixed_after_return')
                    for key in names:
                        cases[i,tuple(ep.actions),key]=(q,ep.actions.copy(),legal,key)
                    popped=kind=='return' and a in legal
                    ep.take(a,tok)
    return list(cases.values())


@torch.no_grad()
def score_probes(model,probs,tok):
    total=Counter();correct=Counter()
    for j in range(0,len(probs),48):
        part=probs[j:j+48];lp,mask=probe_logp(model,part,tok)
        hits=mask.gather(1,lp.argmax(1,keepdim=True)).flatten().tolist()
        for probe,hit in zip(part,hits):
            key='probe_'+probe[-1]
            total[key]+=1;correct[key]+=int(hit)
    return {k:dict(n=n,correct=correct[k],rate=correct[k]/n) for k,n in total.items()}


@torch.no_grad()
def evaluate(model,qs,cases,tok,parent,out,fixed_cases=()):
    cls=ParentEpisode if parent else Episode
    metric=Counter();good=Counter()
    def record(name,ok):
        metric[name]+=1;good[name]+=int(ok)
    with gzip.open(str(out)+'.jsonl.gz','wt') as f:
        for offset in range(0,len(qs),32):
            batch=episodes(model,qs[offset:offset+32],1,tok,True,cls,32 if parent else 17)
            for e in batch:
                q=e.q
                assert audited(q,e.actions,parent,tok)==e.success
                record('joint',e.success);record('reachable' if q.label else 'unreachable',e.success)
                if branching_negative(q):record('forced',e.success)
                replay=cls(q);run=0
                for a in e.actions:
                    kind,legal=(parent_state if parent else state)(replay,tok)
                    ok=a in legal
                    record(kind,ok)
                    if parent and kind=='return':
                        record('parent_root' if replay.stack[-2]==q.src else 'parent_internal',ok)
                        record('repeat_return' if run else 'first_return',ok)
                    if parent and kind=='edge' and run:
                        record('unseen_after_return',ok)
                    if parent and kind=='edge' and len(replay.stack)>1:
                        record('premature_return',a==replay.stack[-2])
                    run=run+1 if parent and kind=='return' and ok else 0
                    replay.take(a,tok)
                f.write(json.dumps([q.index,q.label,e.actions,e.error,e.success])+'\n')
    metrics={k:dict(n=n,correct=good[k],rate=good[k]/n) for k,n in metric.items()}
    metrics.update(score_probes(model,render_cases(cases,parent),tok))
    metrics.update(score_probes(model,fixed_cases,tok))
    return metrics


def run(args):
    out=args.out;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(args.seed)
    parent=args.protocol=='parent'
    cls=ParentEpisode if parent else Episode
    tok=Tokenizer(256,enable_stop=True);store=ContextStore(DATA)
    assert store.fingerprint==json.loads((LOOKUP/'manifest.json').read_text())['n16_graph_source']
    ck=torch.load(SOURCE,map_location='cpu',weights_only=False)
    assert ck['updates']==20000
    model=TransformerLM(len(tok),6,1,128,512,4096,dropout=0).cuda()
    teacher=TransformerLM(len(tok),6,1,128,512,4096,dropout=0).cuda().eval()
    for m in (model,teacher):m.load_state_dict(ck['model'])
    teacher.requires_grad_(False);del ck
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=0)
    assert not opt.state
    initial_step=0
    if args.resume_from:
        saved=torch.load(args.resume_from,map_location='cpu',weights_only=False)
        old=saved['config']
        assert parent and old['protocol']=='parent' and old['seed']==args.seed
        assert old['dataset']==store.fingerprint and old['start_sha']==hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        initial_step=saved['step']
        assert initial_step<args.steps and {int(s['step']) for s in opt.state.values()}=={initial_step}
        torch.cuda.set_rng_state(saved['torch_rng'])
        del saved
    if args.history_pairs and not (parent and args.resume_from):
        raise ValueError('History pairs require a resumed direct-parent run')
    if args.single_child_returns and not args.history_pairs:
        raise ValueError('Single-child replacements require history pairs')
    train=Sampler(store,'train',tok,args.seed,True)
    pair_train=Sampler(store,'train',tok,args.seed,True) if args.history_pairs else None
    graphs=Graphs(LOOKUP/'n16_train.npz',tok)
    def panel(split):
        sampler=Sampler(store,split,tok,981+(split=='test'),False)
        return [query(store,int(i),tok) for i in store.indices(split)],sample_cases(sampler,96)
    val=panel('val'); digest=hashlib.sha256()
    fixed_val=fixed_test=()
    if args.reference_runs:
        if not (parent and args.resume_from):
            raise ValueError('The fixed return panels require a resumed parent run')
        fixed_val,fixed_test=[fixed_return_panel(args.reference_runs,split,store,tok) for split in ('val','test')]
        atomic_json(out/'initial_fixed_test.json',score_probes(model,fixed_test,tok))
    if args.resume_from:
        pair_val,pair_test=[sample_pairs(Sampler(store,split,tok,seed,False),256)
                            for split,seed in [('val',7161),('test',7162)]]
        atomic_json(out/'initial_pair_test.json',pair_metrics(model,pair_test,tok))
    cfg=dict(protocol=args.protocol,seed=args.seed,steps=args.steps,start=str(SOURCE),
             start_sha=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),optimizer='fresh AdamW',
             lr=1e-4,batch_full=32,full_samples=8,probe_count=32,probe_draws=64,
             anchor_kl=.35,full_reward_alpha=.2,shape_counts='first visits including source',
             probe_names=KINDS,probe_temperature=1.35,uniform_fraction=.5,max_actions=32 if parent else 17,
             dataset=store.fingerprint,git=subprocess.check_output(['git','-C',str(Path(__file__).resolve().parents[5]),'rev-parse','HEAD'],text=True).strip())
    if args.resume_from:
        cfg.update(resume_from=str(args.resume_from),resume_sha=hashlib.sha256(args.resume_from.read_bytes()).hexdigest(),
                   initial_step=initial_step,optimizer='restored AdamW',history_pairs_per_update=8 if args.history_pairs else 0)
        cfg.update(single_child_replacements=args.single_child_returns,
                   intact_pairs_per_update=cfg['history_pairs_per_update']-args.single_child_returns,
                   reference_runs=[str(d) for d in args.reference_runs or ()])
    atomic_json(out/'config.json',cfg)
    start=time.monotonic();n_tokens=0;success_sum=0
    for step in range(initial_step,args.steps+1):
        if step>initial_step:
            train.rng=np.random.default_rng([args.seed,step])
            qs=[train.question(label) for label in (0,1) for _ in range(16)]
            cases=sample_cases(train,4)
            digest.update(np.asarray([q.index for q in qs]+[q.index for q,*_ in cases],dtype='<i8').tobytes())
            for q in qs:digest.update(bytes(np.asarray(q.prompt,dtype='<i2')))
            for q,h,e,il,el,k in cases:
                digest.update(np.asarray(q.prompt+h+[-1]+e+[-2]+sorted(il)+[-3]+sorted(el),dtype='<i2').tobytes())
            eps=episodes(model,qs,8,tok,False,cls,cfg['max_actions'])
            opt.zero_grad(set_to_none=True);full_backward(model,qs,eps,tok,8)
            p=render_cases(cases,parent)
            if pair_train is not None:
                pair_train.rng=np.random.default_rng([args.seed,step,7160])
                matched=sample_pairs(pair_train,8)
                if args.single_child_returns:
                    matched=replace_return_rows(matched,pair_train,args.single_child_returns)
                p=[probe for i,probe in enumerate(p) if i%4<2]+[row for pair in matched for row in pair]
            lp,mask=probe_logp(model,p,tok)
            with torch.no_grad():
                mu=.5*(lp/1.35).softmax(1)+.5/18
                a=mu.multinomial(64,replacement=True)
                hits=mask.gather(1,a);valid=hits.any(1)
                weights=(lp-mu.log()).gather(1,a).masked_fill(~hits,-torch.inf)
                w=torch.zeros_like(weights);w[valid]=weights[valid].softmax(1)
            (-.5*(w*lp.gather(1,a)).sum(1).mean()).backward()
            rng=train.rng
            hops=int(rng.choice([0,0,0,1,2,3]))
            ids=rng.choice(graphs.pools[hops],32,replace=False)
            x,nodes,_=graphs.batch(ids,hops,rng,True)
            with torch.no_grad():ref=action_logp(teacher,x,nodes,tok)
            cur=action_logp(model,x,nodes,tok)
            (.35*(ref.exp()*(ref-cur)).sum(1).mean()).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step();n_tokens+=sum(len(e.actions) for e in eps)
            success_sum+=sum(e.success for e in eps)
        if step-initial_step in (0,250,500) or step%1000==0 or step==args.steps:
            metrics=evaluate(model,*val,tok,parent,out/f'val_{step}',fixed_val)
            if args.resume_from:
                metrics.update(pair_metrics(model,pair_val,tok))
            atomic_json(out/f'val_{step}.json',dict(metrics=metrics,step=step,elapsed=time.monotonic()-start,
                        data_hash=digest.hexdigest(),sampled_tokens=n_tokens,sampled_successes=success_sum))
            print(step,metrics['joint'],metrics['forced'],flush=True)
            if step>initial_step and (step%2000==0 or step==args.steps):
                tmp=out/'writing.pt'
                torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,
                                torch_rng=torch.cuda.get_rng_state(),config=cfg),tmp)
                tmp.replace(out/f'step_{step}.pt')
    test=evaluate(model,*panel('test'),tok,parent,out/'test',fixed_test)
    if args.resume_from:
        test.update(pair_metrics(model,pair_test,tok))
    lookup=lookup_eval(model,make_eval(LOOKUP,'test',tok,20261202),tok)
    atomic_json(out/'complete.json',dict(step=step,test=test,lookup=lookup,data_hash=digest.hexdigest(),
                                         tokens=n_tokens,elapsed=time.monotonic()-start))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--protocol',choices=('implicit','parent'),required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=8000)
    parser.add_argument('--seed',type=int,default=9117)
    parser.add_argument('--resume-from',type=Path)
    parser.add_argument('--history-pairs',action='store_true')
    parser.add_argument('--single-child-returns',type=int,choices=range(9),default=0)
    parser.add_argument('--reference-runs',type=Path,nargs=2)
    run(parser.parse_args())
