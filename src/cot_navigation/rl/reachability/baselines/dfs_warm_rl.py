"""Sampled N16 DFS RL with full episodes and verifier-scored prefix probes."""
import argparse
import gzip
import hashlib
import json
import subprocess
import time
from collections import Counter
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
import torch

from .continue_rl import atomic_json, next_logp, objective
from .lookup_sft import Graphs, action_logp, evaluate as lookup_eval, make_eval
from .pilot import ContextStore, Episode, Query, Tokenizer, TransformerLM, query, validate_nodes


KINDS = ('copy', 'backtrack', 'yes', 'no')
DATA = Path(os.environ.get('COT_N16_DATA','data/n64_short_v1/hard_n16_large'))
LOOKUP = Path('outputs/n8_n16_one_edge/data')


def state(e, tok):
    if not e.actions:
        return 'copy', {e.q.src}
    if e.stack[-1] == e.q.dst:
        return 'yes', {tok.yes}
    for i, node in enumerate(reversed(e.stack)):
        choices = e.q.adj[node] - e.seen
        if choices:
            return ('backtrack' if i else 'edge'), choices
    return 'no', {tok.no}


class Sampler:
    def __init__(self, store, split, tok, seed, rename):
        self.store, self.tok, self.rename = store, tok, rename
        self.rng = np.random.default_rng(seed)
        ids = store.indices(split)
        self.pools = [ids[store.arrays['label'][ids] == label] for label in (0, 1)]

    def question(self, label):
        q = query(self.store, int(self.rng.choice(self.pools[label])), self.tok)
        if not self.rename:
            return q
        return relabel(q,self.rng.permutation(q.actions[:-2]).tolist())

    def probe(self, kind):
        while True:
            label = int(self.rng.integers(2)) if kind not in ('yes','no') else int(kind=='yes')
            e = Episode(self.question(label))
            candidates=[]
            while True:
                where, legal = state(e,self.tok)
                if where == kind:
                    item=e.q, list(e.actions), legal, kind
                    if kind!='edge':
                        return item
                    candidates.append(item)
                if where in ('yes','no'):
                    break
                action = int(self.rng.choice(sorted(legal)))
                e.take(action,self.tok)
                assert not e.error
            if candidates:
                return candidates[int(self.rng.integers(len(candidates)))]

    def target_pair(self,kind):
        while True:
            q,h,legal,_=self.probe(kind)
            if len(h)>1:
                break
        # A fresh target at the last visited node leaves all earlier moves valid.
        prompt=q.prompt.copy()
        assert prompt[-2]==q.dst and h[-1]!=q.dst
        prompt[-2]=h[-1]
        alt=Query(q.index,prompt,q.actions,q.adj,q.src,h[-1],1)
        return [(q,h,legal,kind),(alt,h,{self.tok.yes},'yes')]

    def exhaustion_pair(self):
        while True:
            e=Episode(self.question(0))
            branches=[]
            while True:
                kind,legal=state(e,self.tok)
                if kind=='no':
                    break
                if kind=='backtrack':
                    branches.append((e.q,e.actions.copy(),legal,kind))
                e.take(int(self.rng.choice(sorted(legal))),self.tok)
            if branches:
                return [branches[int(self.rng.integers(len(branches)))],(e.q,e.actions,legal,'no')]

    def return_cases(self):
        # Same fully explored subtree and final token, different pending parents.
        # The next valid sets are disjoint. Removing the parent gives exhaustion.
        while True:
            q=self.question(int(self.rng.integers(2)))
            adj=q.adj
            for v in self.rng.permutation(q.actions[:-2]).tolist():
                parents=[p for p in adj if v in adj[p] and len(adj[p])>=2]
                if len(parents)<2:
                    continue
                history=[]
                seen=set()
                def visit(u):
                    seen.add(u)
                    history.append(u)
                    for nxt in self.rng.permutation(sorted(adj[u])).tolist():
                        if nxt not in seen:
                            visit(nxt)
                visit(v)
                pairs=[(a,b) for j,a in enumerate(parents) for b in parents[j+1:]
                       if (adj[a]-seen) and (adj[b]-seen) and not ((adj[a]-seen)&(adj[b]-seen))]
                if not pairs:
                    continue
                a,b=pairs[int(self.rng.integers(len(pairs)))]
                targets=sorted(set(adj)-seen-{a,b})
                if not targets:
                    continue
                goal=int(self.rng.choice(targets))
                def shifted(src):
                    prompt=q.prompt.copy()
                    prompt[-3:-1]=[src,goal]
                    todo=[src]; reached={src}
                    while todo:
                        new=adj[todo.pop()]-reached
                        reached.update(new)
                        todo.extend(new)
                    return Query(q.index,prompt,q.actions,adj,src,goal,int(goal in reached))
                qa,qb,empty=shifted(a),shifted(b),shifted(v)
                leaf=shifted(int(self.rng.choice(sorted(u for u in seen if not adj[u]))))
                return [(qa,[a]+history,adj[a]-seen,'backtrack'),
                        (qb,[b]+history,adj[b]-seen,'backtrack'),
                        (empty,history,{self.tok.no},'no'),
                        (leaf,[],{leaf.src},'copy')]

    def sibling_pair(self,max_size):
        while True:
            q=self.question(int(self.rng.integers(2)))
            adj=q.adj
            parents=[p for p in adj if len(adj[p])==2]
            for p in self.rng.permutation(parents).tolist():
                a,b=sorted(adj[p])
                def traverse(v):
                    seq=[]; seen=set()
                    def visit(u):
                        seq.append(u);seen.add(u)
                        for w in self.rng.permutation(sorted(adj[u])).tolist():
                            if w not in seen:
                                visit(w)
                    visit(v)
                    return seq
                left,right=traverse(a),traverse(b)
                if max(len(left),len(right))>max_size or b in left or a in right:
                    continue
                chain=[p]
                for _ in range(int(self.rng.integers(4))):
                    preds=[u for u in adj if chain[0] in adj[u]]
                    if not preds:
                        break
                    chain.insert(0,int(self.rng.choice(preds)))
                targets=sorted(set(adj)-set(left+right+chain))
                if not targets:
                    continue
                goal=int(self.rng.choice(targets))
                prompt=q.prompt.copy()
                prompt[-3:-1]=[chain[0],goal]
                query_pair=Query(q.index,prompt,q.actions,adj,chain[0],goal,int(goal in traverse(chain[0])))
                return [(query_pair,chain+left,{b},'backtrack'),(query_pair,chain+right,{a},'backtrack')]


def relabel(q,names):
    mapping=dict(zip(q.actions[:-2],names))
    return Query(q.index,[mapping.get(v,v) for v in q.prompt],q.actions,
                 {mapping[u]:{mapping[v] for v in vs} for u,vs in q.adj.items()},
                 mapping[q.src],mapping[q.dst],q.label)


def device_rows(rows):
    return torch.tensor(rows, device='cuda', dtype=torch.long)


def probe_logp(model, probes, tok):
    rows = [q.prompt+h for q,h,_,_ in probes]
    last = device_rows([len(r)-1 for r in rows])
    width = max(map(len,rows))
    x = device_rows([r+[tok.pad]*(width-len(r)) for r in rows])
    logits = model(x)[torch.arange(len(x),device='cuda'),last].float()
    opts = device_rows([q.actions for q,_,_,_ in probes])
    mask = torch.tensor([[v in legal for v in q.actions] for q,_,legal,_ in probes], device='cuda')
    return logits.gather(1,opts).log_softmax(1), mask


@torch.no_grad()
def episodes(model, qs, k, tok, greedy=False, episode_type=Episode, max_actions=17, temperature=1.):
    eps = [episode_type(q) for q in qs for _ in range(k)]
    live = list(range(len(eps)))
    for _ in range(max_actions):
        if not live:
            break
        groups = {}
        inverse = []
        for j in live:
            key=(j//k,tuple(eps[j].actions))
            inverse.append(groups.setdefault(key,len(groups)))
        keys=list(groups)
        x = device_rows([qs[row].prompt+list(history) for row,history in keys])
        opts = device_rows([qs[row].actions for row,_ in keys])
        lp = torch.cat([next_logp(model,x[i:i+64],opts[i:i+64]) for i in range(0,len(x),64)])
        if temperature!=1.:
            lp=(lp/temperature).log_softmax(1)
        idx=device_rows(inverse)
        pick = lp.argmax(1)[idx,None] if greedy else lp.exp()[idx].multinomial(1)
        tokens = opts[idx].gather(1,pick).flatten().tolist()
        remaining=[]
        for j,token in zip(live,tokens):
            e=eps[j]
            e.take(token,tok)
            if not e.error and not e.success:
                remaining.append(j)
        live=remaining
    assert not live
    return eps


def full_backward(model, qs, eps, tok, k, rewards=None, step_returns=None, temperature=1., batch_episodes=None, entropy_beta=0.):
    if step_returns is None:
        if rewards is None:
            rewards = [e.reward('B',.2) for e in eps]
        rewards = np.asarray(rewards).reshape(len(qs),k,1)
    else:
        assert rewards is None
        width=max(map(len,step_returns))
        rewards=np.zeros((len(eps),width))
        for i,(ep,returns) in enumerate(zip(eps,step_returns,strict=True)):
            assert len(ep.actions)==len(returns)
            rewards[i,:len(returns)]=returns
        rewards=rewards.reshape(len(qs),k,width)
    # Other rollouts have zero remaining return after they terminate.
    adv = (rewards-rewards.mean(1,keepdims=True))*k/(k-1)
    weights = Counter()
    multiplicity = Counter()
    for i,(e,a) in enumerate(zip(eps,adv.reshape(len(eps),-1))):
        a=a[:len(e.actions)]
        if entropy_beta or np.any(np.abs(a)>1e-10):
            key = (i//k,tuple(e.actions))
            weights[key] += a
            if entropy_beta:
                multiplicity[key] += 1
    keys=list(weights)
    for offset in range(0,len(keys),32):
        chunk=keys[offset:offset+32]
        width=max(len(a) for _,a in chunk)
        x=device_rows([qs[j].prompt+list(a[:-1])+[tok.pad]*(width-len(a)) for j,a in chunk])
        opts=device_rows([qs[j].actions for j,_ in chunk])
        logits=model(x)[:,-width:].float().gather(2,opts[:,None].expand(-1,width,-1))
        if temperature!=1.:
            logits=logits/temperature
        logits=logits.log_softmax(2)
        actions=device_rows([[qs[j].actions.index(v) for v in a]+[0]*(width-len(a)) for j,a in chunk])
        valid=torch.arange(width,device='cuda')[None]<device_rows([len(a) for _,a in chunk])[:,None]
        lp=logits.gather(2,actions[:,:,None]).squeeze(2)*valid
        w=np.zeros((len(chunk),width))
        for row,key in enumerate(chunk):
            w[row,:len(key[1])]=weights[key]
        objective = (lp*torch.as_tensor(w,device=lp.device,dtype=lp.dtype)).sum()
        if entropy_beta:
            entropy = -(logits.exp()*logits).sum(2)
            copies = lp.new_tensor([multiplicity[key] for key in chunk])
            objective = objective + entropy_beta*(entropy*valid*copies[:,None]).sum()
        (-.5*objective/(batch_episodes or len(eps))).backward()
    return float((np.ptp(rewards,axis=1)>0).mean())


def resample_errors(eps, n, tok, rng):
    unique={}
    for e in eps:
        if e.error:
            prefix=tuple(e.actions[:-1])
            unique[e.q.index,tuple(e.q.prompt),prefix]=e
    if not unique:
        return []
    failures=list(unique.values())
    chosen=rng.choice(len(failures),min(n,len(failures)),replace=False)
    result=[]
    for i in chosen:
        e=failures[i]
        replay=Episode(e.q)
        for a in e.actions[:-1]:
            replay.take(a,tok)
        kind,legal=state(replay,tok)
        assert not replay.error and e.actions[-1] not in legal
        result.append((e.q,replay.actions,legal,kind))
    return result


@torch.no_grad()
def probe_metrics(model, probes, tok, k):
    result={}
    for kind in KINDS:
        pool=[p for p in probes if p[-1]==kind]
        masses=[]; hits=[]
        for i in range(0,len(pool),48):
            lp,mask=probe_logp(model,pool[i:i+48],tok)
            masses.extend((lp.double().exp()*mask).sum(1).clamp(0,1).tolist())
            hits.extend(mask.gather(1,lp.argmax(1,keepdim=True)).flatten().tolist())
        p=np.array(masses)
        result[kind]=dict(n=len(p),greedy=float(np.mean(hits)),mass=float(p.mean()),
                          all_wrong=float(np.mean((1-p)**k)),mixed=float(np.mean(1-p**k-(1-p)**k)))
    return result


def branching_negative(q):
    if q.label:
        return False
    reached=set()
    @lru_cache(None)
    def longest(u):
        reached.add(u)
        return 1+max((longest(v) for v in q.adj[u]),default=0)
    length=longest(q.src)
    # In a DAG, visiting more reachable nodes than fit on any one path
    # requires at least one implicit pop and a move into another branch.
    return length<len(reached)


def natural_metrics(eps,tok):
    out={}
    for label,rows in [('all',eps),('positive',[e for e in eps if e.q.label]),
                       ('negative',[e for e in eps if not e.q.label]),
                       ('forced_backtrack_negative',[e for e in eps if branching_negative(e.q)])]:
        if not rows:
            continue
        reach=Counter(); good=Counter(); errors=Counter()
        for e in rows:
            replay=Episode(e.q)
            for action in e.actions:
                kind,legal=state(replay,tok)
                reach[kind]+=1
                good[kind]+=int(action in legal)
                replay.take(action,tok)
            if e.error:
                errors[kind+'/'+e.error]+=1
            answer=e.actions[-1]
            audited=answer in (tok.yes,tok.no) and int(answer==tok.yes)==e.q.label and validate_nodes(
                e.actions[:-1],e.q.label,e.q.adj,e.q.src,e.q.dst,tok,False)['valid']
            assert bool(audited)==e.success
        n=len(rows); success=sum(e.success for e in rows); copied=sum(e.start_correct for e in rows)
        out[label]=dict(n=n,success=success,rate=success/n,copy=copied/n,
                        given_copy=success/copied if copied else None,opportunities=reach,correct=good,errors=errors)
    return out


def assess(model,qs,probes,lookup,tok,k,output):
    eps=[]
    for i in range(0,len(qs),32):
        eps.extend(episodes(model,qs[i:i+32],1,tok,True))
    with gzip.open(str(output)+'.jsonl.gz','wt') as f:
        for e in eps:
            f.write(json.dumps([e.q.index,e.q.label,e.actions,e.error,e.success])+'\n')
    metrics=dict(natural=natural_metrics(eps,tok), probes=probe_metrics(model,probes,tok,k),
                 lookup=lookup_eval(model,lookup,tok))
    atomic_json(output.with_suffix('.json'),metrics)
    print(output.name,metrics['natural']['all']['rate'],metrics['natural']['all']['errors'],flush=True)
    return metrics


def main(args):
    path=args.out
    path.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    tok=Tokenizer(256,enable_stop=True)
    store=ContextStore(DATA)
    meta=json.loads((LOOKUP/'manifest.json').read_text())
    assert store.fingerprint==meta['n16_graph_source']
    model=TransformerLM(len(tok),6,1,128,512,4096,dropout=0).cuda()
    ck=torch.load(args.source,map_location='cpu',weights_only=False)
    model.load_state_dict(ck['model'])
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=0)
    if not args.fresh_opt and 'round' in ck:
        opt.load_state_dict(ck['optimizer'])
        opt.param_groups[0]['lr']=args.lr
    train=Sampler(store,'train',tok,args.seed,True)
    counts=dict(zip(KINDS,(8,8,8,8))) if not args.edge_probes else dict(copy=6,backtrack=8,yes=5,no=5,edge=8)
    if args.anchor:
        teacher=TransformerLM(len(tok),6,1,128,512,4096,dropout=0).cuda().eval()
        teacher.load_state_dict(torch.load(args.anchor,map_location='cpu',weights_only=False)['model'])
        teacher.requires_grad_(False)
        anchor_graphs=Graphs(LOOKUP/'n16_train.npz',tok)
        anchor_rng=np.random.default_rng(args.seed+1)
    split='test' if args.test else 'val'
    panel=Sampler(store,split,tok,517+int(args.test),False)
    probes=[panel.probe(kind) for kind in KINDS for _ in range(128)]
    qs=[query(store,int(i),tok) for i in store.indices(split)]
    lookup=make_eval(LOOKUP,split,tok,20261202 if args.test else 20261201)
    base=assess(model,qs,probes,lookup,tok,args.k,path/'step_0')
    if args.test:
        # One full node derangement per graph, shared across that graph's queries.
        rng=np.random.default_rng(914)
        graph_maps={}
        renamed=[]
        for q in qs:
            gid=int(store.arrays['graph_id'][q.index])
            if gid not in graph_maps:
                order=rng.permutation(16)
                p=np.empty(16,dtype=int)
                p[order]=np.roll(order,1)
                graph_maps[gid]=p
            renamed.append(relabel(q,[q.actions[j] for j in graph_maps[gid]]))
        alt=[]
        for i in range(0,len(qs),32):
            alt.extend(episodes(model,renamed[i:i+32],1,tok,True))
        with gzip.open(str(path/'step_0.jsonl.gz'),'rt') as f:
            original=[json.loads(line) for line in f]
        assert all(e.q.index==r[0] for e,r in zip(alt,original))
        counterfactual=dict(natural=natural_metrics(alt,tok),both=sum(e.success and r[-1] for e,r in zip(alt,original)),
                            n=len(qs),seed=914,source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest())
        atomic_json(path/'renamed_test.json',counterfactual)
        return
    mix_kinds=list((*KINDS,'edge')) if args.all_probe_exploration else [
        kind for kind in KINDS if base['probes'][kind]['all_wrong']>.95]
    config=dict(vars(args),data_fingerprint=store.fingerprint,source_hash=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                git=subprocess.check_output(['git','-C',str(Path(__file__).resolve().parents[5]),'rev-parse','HEAD'],text=True).strip(),mix_kinds=mix_kinds)
    atomic_json(path/'config.json',json.loads(json.dumps(config,default=str)))
    updates=batches=0
    best=-1
    ticks=time.monotonic()
    hist=Counter()
    while updates<args.steps:
        batches+=1
        full=[train.question(label) for label in (0,1) for _ in range(16)]
        eps=episodes(model,full,args.k,tok)
        opt.zero_grad(set_to_none=True)
        mixed=full_backward(model,full,eps,tok,args.k)
        if args.paired_probes:
            p=[]
            for j in range(8):
                p.extend(train.target_pair('edge' if j<4 else 'backtrack'))
            for _ in range(4):
                p.extend(train.exhaustion_pair())
            p.extend(resample_errors(eps,8,tok,train.rng))
            while len(p)<32:
                p.append(train.probe('copy'))
        elif args.error_probes:
            p=resample_errors(eps,16,tok,train.rng)
            # Keep coverage of critical events even if full rollouts fail upstream.
            for j in range(32-len(p)):
                p.append(train.probe(('copy','backtrack','yes','no','edge')[j%5]))
        else:
            p=[train.probe(kind) for kind,n in counts.items() for _ in range(n)]
        for _ in range(args.return_pairs):
            p.extend(train.return_cases())
        if args.sibling_pairs:
            max_size=1 if updates<2000 else (3 if updates<4000 else 16)
            for _ in range(args.sibling_pairs):
                p.extend(train.sibling_pair(max_size))
        lp,mask=probe_logp(model,p,tok)
        mix=torch.tensor([args.epsilon if z[-1] in mix_kinds else 0. for z in p],device='cuda')[:,None]
        if args.probe_temperature != 1 or args.answer_bias:
            # The prior treats YES and NO identically, without consulting the target.
            # Applied to every probe (including copy and backtrack), never to full DFS.
            prior=lp.new_zeros(18)
            prior[-2:]=args.answer_bias*max(0.,1-updates/max(1,args.bias_decay))
            proposal=(lp/args.probe_temperature+prior).log_softmax(1)
        else:
            proposal=lp
        behavior=((1-mix)*proposal.exp()+mix/18).log()
        choices=behavior.detach().exp().multinomial(args.probe_draws or args.k,replacement=True)
        r=mask.gather(1,choices).float()
        if args.log_success:
            # Self-normalized importance estimate of grad log E_pi[verifier reward].
            # Only sampled binary rewards enter; unsampled legal actions are not targets.
            selected=lp.gather(1,choices)
            with torch.no_grad():
                log_w=(selected-behavior.gather(1,choices)).masked_fill(r==0,-torch.inf)
                informative=r.bool().any(1)
                w=torch.zeros_like(log_w)
                w[informative]=log_w[informative].softmax(1)
            loss=-(w*selected).sum(1).mean()
        else:
            loss,informative=objective(behavior.gather(1,choices).flatten(),r)
        (.5*loss).backward()
        if args.anchor:
            hops=int(anchor_rng.choice([0,0,0,1,2,3]))
            ids=anchor_rng.choice(anchor_graphs.pools[hops],32,replace=False)
            x,nodes,_=anchor_graphs.batch(ids,hops,anchor_rng,True)
            with torch.no_grad():
                ref=action_logp(teacher,x,nodes,tok)
            cur=action_logp(model,x,nodes,tok)
            kl=(ref.exp()*(ref-cur)).sum(1).mean()
            (args.anchor_weight*kl).backward()
            hist['anchor_kl']+=float(kl.detach())
        if not (args.anchor or mixed or informative.any()):
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        updates+=1
        hist['mixed_full']+=mixed
        hist['sample_full_success']+=sum(e.success for e in eps)/len(eps)
        for kind in (*KINDS,'edge'):
            indices=[i for i,z in enumerate(p) if z[-1]==kind]
            if indices:
                hist['mixed_'+kind]+=float((r[indices].amax(1)!=r[indices].amin(1)).float().mean())
                hist['any_hit_'+kind]+=float(r[indices].amax(1).mean())
                hist['queries_'+kind]+=len(indices)
        if updates%100==0:
            with (path/'training.jsonl').open('a') as f:
                f.write(json.dumps(dict(updates=updates,batches=batches,elapsed=time.monotonic()-ticks,
                                       **{k:v/100 for k,v in hist.items()}))+'\n')
            hist.clear()
        if updates in (250,500) or updates%1000==0 or updates==args.steps:
            m=assess(model,qs,probes,lookup,tok,args.k,path/f'step_{updates}')
            score=m['natural']['all']['rate']
            temp=path/'writing.pt'
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),updates=updates,
                            batches=batches,round=path.name,numpy_rng=train.rng.bit_generator.state,
                            torch_rng=torch.cuda.get_rng_state()),temp)
            dest=path/f'step_{updates}.pt'
            temp.replace(dest)
            if score>best:
                best=score
                atomic_json(path/'best.json',dict(updates=updates,score=score))
    atomic_json(path/'complete.json',dict(updates=updates,batches=batches,best=best))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=2000)
    parser.add_argument('--seed',type=int,default=3117)
    parser.add_argument('--lr',type=float,default=3e-5)
    parser.add_argument('--epsilon',type=float,default=.1)
    parser.add_argument('--probe-temperature',type=float,default=1.)
    parser.add_argument('--answer-bias',type=float,default=0.)
    parser.add_argument('--bias-decay',type=int,default=1500)
    parser.add_argument('--edge-probes',action='store_true')
    parser.add_argument('--error-probes',action='store_true')
    parser.add_argument('--paired-probes',action='store_true')
    parser.add_argument('--return-pairs',type=int,default=0)
    parser.add_argument('--sibling-pairs',type=int,default=0)
    parser.add_argument('--probe-draws',type=int)
    parser.add_argument('--log-success',action='store_true')
    parser.add_argument('--all-probe-exploration',action='store_true')
    parser.add_argument('--anchor',type=Path)
    parser.add_argument('--anchor-weight',type=float,default=.35)
    parser.add_argument('--k',type=int,default=8)
    parser.add_argument('--fresh-opt',action='store_true')
    parser.add_argument('--test',action='store_true')
    main(parser.parse_args())
