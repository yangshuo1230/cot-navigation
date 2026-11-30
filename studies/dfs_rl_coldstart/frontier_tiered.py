"""N64 continuation with undiscounted arrival and dead-end recovery rewards."""
import argparse
from dataclasses import replace
from collections import Counter
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from dfs_warm_rl import probe_logp
from frontier_n64_goal import ROOT
from frontier_rl import (ContextStore, FrontierEpisode, Sampler, Tokenizer, TransformerLM,
                         atomic_json, episodes, eval_questions, evaluate, full_backward,
                         nodes_only, reference_probe)


def dead(q,h,legal):
    return bool(h and legal and not (q.adj[h[-1]]-set(h)))


class StepEpisode(FrontierEpisode):
    uniform_illegal=False
    ordinary_reward=0
    def __init__(self,q):
        super().__init__(q)
        self.rewards=[]

    def take(self,action,tok):
        valid=action in self.legal
        if self.uniform_illegal and not valid:
            reward=-3
        elif not self.actions:
            reward=1 if valid else -1
        elif action==self.q.dst:
            reward=3 if valid else -3
        elif dead(self.q,self.actions,self.legal):
            reward=2 if valid else -2
        else:
            reward=self.ordinary_reward if valid else -1
        self.rewards.append(reward)
        super().take(action,tok)

    def returns(self):
        return np.cumsum(self.rewards[::-1])[::-1]


class UniformPenaltyEpisode(StepEpisode):
    uniform_illegal=True


class ExpansionBonusEpisode(UniformPenaltyEpisode):
    ordinary_reward=0.1


@torch.no_grad()
def first_expansion_audit(model,qs,eps,returns,tok,k,temperature=1.):
    probes=[(q,[q.src],q.adj[q.src]-{q.src},'expand') for q in qs]
    lp,legal=probe_logp(model,probes,tok)
    p=lp.exp() if temperature==1. else (lp/temperature).softmax(1)
    sources=torch.tensor([q.actions.index(q.src) for q in qs],device=p.device)
    repeat_p=p.gather(1,sources[:,None]).flatten().tolist()
    legal_p=(p*legal).sum(1).tolist()
    audit={}
    for j,q in enumerate(qs):
        if q.src==q.dst:
            continue
        start=j*k
        # Match full_backward's zero padding for a sibling that missed the start.
        G=[r[1].item() if len(r)>1 else 0 for r in returns[start:start+k]]
        total=sum(G)
        for group in ('all','one' if q.dst in q.adj[q.src] else 'multi'):
            row=audit.setdefault(group,dict(groups=0,tied=0,sampled=0))
            row['groups']+=1
            row['tied']+=min(G)==max(G)
            for label,prob in [('repeat',repeat_p[j]),('legal',legal_p[j])]:
                rec=row.setdefault(label,dict(prob_sum=0.,n=0,return_sum=0.,adv_sum=0.,positive=0,zero=0))
                rec['prob_sum']+=prob
                for ep,g in zip(eps[start:start+k],G):
                    if len(ep.actions)<2:
                        continue
                    a=ep.actions[1]
                    keep=a==q.src if label=='repeat' else a in probes[j][2]
                    if keep:
                        advantage=(k*g-total)/(k-1)
                        rec['n']+=1
                        rec['return_sum']+=g
                        rec['adv_sum']+=advantage
                        rec['positive']+=advantage>0
                        rec['zero']+=advantage==0
            row['sampled']+=sum(len(ep.actions)>1 for ep in eps[start:start+k])
    for row in audit.values():
        row['tie_rate']=row['tied']/row['groups']
    return audit


def behavior(qs,rows,tok,episode_type=StepEpisode):
    stats=dict(after_switch=0,next_legal=0,skipped_then_success=0,skipped_then_failed=0,
               success_extra_steps=0,success_dead_switches=0)
    for q,(_,actions,_,success) in zip(qs,rows,strict=True):
        if q.dst==q.src or q.dst in q.adj[q.src]:
            continue
        ep=episode_type(q)
        skipped=False
        for a in actions:
            if ep.rewards and ep.rewards[-1]==2:
                stats['after_switch']+=1
                stats['next_legal']+=a in ep.legal
            skipped |= bool(ep.seen and q.dst in ep.legal and a!=q.dst)
            ep.take(a,tok)
        if skipped:
            stats['skipped_then_success' if success else 'skipped_then_failed']+=1
        if success:
            frontier={q.src}
            visited=set(frontier)
            distance=0
            while q.dst not in frontier:
                frontier=set().union(*(q.adj[v] for v in frontier))-visited
                assert frontier
                visited.update(frontier)
                distance+=1
            stats['success_extra_steps']+=len(actions)-1-distance
            stats['success_dead_switches']+=ep.rewards.count(2)
        key='success' if success else 'failure'
        stats[key+'_count']=stats.get(key+'_count',0)+1
        stats[key+'_return_sum']=stats.get(key+'_return_sum',0)+sum(ep.rewards)
    return stats

def terminal(ep,state_penalty=False):
    if ep.success:
        return 3
    if ep.error=='budget':
        return 0
    if not state_penalty and ep.actions[-1]==ep.q.dst:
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
        probes.append(reference_probe(qs[i],rng,tok))
    return probes,replay


def local_rewards(valid,goal,dead_end,copy,state_penalty=False):
    score=torch.where(valid,2*dead_end.long(),-1-dead_end.long())
    score=torch.where(copy,2*valid.long()-1,score)
    if state_penalty:
        return torch.where(goal & valid & ~copy,3,score).float()
    return torch.where(goal & ~copy,torch.where(valid,3,-3),score).float()


def pair_available_goals(probes,replay,rng):
    # Keep the original failed prefix and spend a reference slot on its twin.
    slots=list(range(4+replay,len(probes)))
    rng.shuffle(slots)
    count=0
    for i in rng.permutation(replay):
        q,h,legal,kind=probes[4+i]
        if q.dst in legal or not legal:
            continue
        goal=int(rng.choice(sorted(legal)))
        assert q.prompt[-2]==q.dst and goal not in h
        twin=replace(q,dst=goal,prompt=q.prompt[:-2]+[goal,q.prompt[-1]])
        probes[slots.pop()]=(twin,h,legal,kind)
        count+=1
        if count==7 or not slots:
            break
    return count


def local_update(model,probes,tok,normalize_dead=False,state_penalty=False):
    lp,legal=probe_logp(model,probes,tok)
    with torch.no_grad():
        proposal=.5*lp.exp()+.5/lp.size(1)
        a=proposal.multinomial(64,replacement=True)
        valid=legal.gather(1,a)
        goals=a.new_tensor([q.actions.index(q.dst) for q,_,_,_ in probes])[:,None]
        at_dead=legal.new_tensor([dead(q,h,L) for q,h,L,_ in probes])[:,None]
        copy=legal.new_tensor([not h for _,h,_,_ in probes])[:,None]
        score=local_rewards(valid,a==goals,at_dead,copy,state_penalty)
        ratio=(lp-proposal.log()).gather(1,a)
        weights=ratio.exp()*(score-score.mean(1,keepdim=True))*(64/63)
        # Preserve the normalized start-copy objective from the parent.
        copy_rows=copy[:,0]
        weights[copy_rows]=0
        hit=copy_rows & valid.any(1)
        weights[hit]=64*ratio[hit].masked_fill(~valid[hit],-torch.inf).softmax(1)
        if normalize_dead:
            # Preserve the tiered gradient and mix in the parent's sampled
            # log-success update only when a legal switch was actually drawn.
            rows=(at_dead & ~legal.gather(1,goals))[:,0] & valid.any(1)
            positive=64*ratio[rows].masked_fill(~valid[rows],-torch.inf).softmax(1)
            weights[rows]=.5*(weights[rows]+positive)
    (-.5*(weights*lp.gather(1,a)).mean()).backward()
    return valid.any(1)


def diagnostics(model,qs,rows,tok,fixed=None):
    panel=[];correct=premature=0
    for q,(index,actions,_,_) in zip(qs,rows,strict=True):
        assert q.index==index
        if q.dst==q.src or q.dst in q.adj[q.src]:
            continue
        ep=FrontierEpisode(q)
        for pos,a in enumerate(actions):
            if ep.seen and q.dst in ep.legal:
                break
            if dead(q,ep.actions,ep.legal):
                panel.append((q,ep.actions.copy(),ep.legal,'expand',pos))
                correct+=a in ep.legal
                premature+=a==q.dst
                break
            ep.take(a,tok)
    # Preserve the original 48k panel while measuring self-generated traces in full.
    fixed=[row[:4] for row in panel if row[4]<16] if fixed is None else fixed
    fixed_hits=fixed_early=available=selected=0
    for q,(_,actions,_,_) in zip(qs,rows,strict=True):
        if q.dst==q.src or q.dst in q.adj[q.src]:
            continue
        ep=FrontierEpisode(q)
        for a in actions:
            if ep.seen and q.dst in ep.legal:
                available+=1
                selected+=a==q.dst
                break
            ep.take(a,tok)
    with torch.no_grad():
        for j in range(0,len(fixed),64):
            lp,mask=probe_logp(model,fixed[j:j+64],tok)
            chosen=lp.argmax(1,keepdim=True)
            fixed_hits+=mask.gather(1,chosen).sum().item()
            fixed_early+=sum(q.actions[k]==q.dst for (q,_,_,_),k in
                             zip(fixed[j:j+64],chosen.flatten().tolist()))
    return dict(own=len(panel),switched=correct,premature=premature,
                fixed=len(fixed),fixed_switched=fixed_hits,fixed_premature=fixed_early,
                goal_available=available,goal_selected=selected),fixed


@torch.no_grad()
def first_hop_validation(model,qs,tok):
    qs=[q for q in qs if q.dst!=q.src and q.dst not in q.adj[q.src]]
    legal_hits=repeats=0
    legal_mass=0.
    for i in range(0,len(qs),64):
        probes=[(q,[q.src],q.adj[q.src]-{q.src},'expand') for q in qs[i:i+64]]
        lp,legal=probe_logp(model,probes,tok)
        chosen=lp.argmax(1,keepdim=True)
        legal_hits+=legal.gather(1,chosen).sum().item()
        legal_mass+=(lp.exp()*legal).sum().item()
        repeats+=sum(q.actions[k]==q.src for (q,*_),k in zip(probes,chosen.flatten().tolist()))
    return dict(n=len(qs),legal_hits=legal_hits,repeat_hits=repeats,legal_probability=legal_mass/len(qs))


def dead_sampling_counts(eps,k):
    counts=Counter()
    for offset in range(0,len(eps),k):
        q=eps[offset].q
        if q.dst==q.src or q.dst in q.adj[q.src]:
            continue
        prefixes={}
        for ep in eps[offset:offset+k]:
            seen=set()
            legal={q.src}
            for pos,action in enumerate(ep.actions):
                if seen and q.dst not in legal and not (q.adj[ep.actions[pos-1]]-seen) and legal:
                    h=tuple(ep.actions[:pos])
                    valid=action in legal
                    prefixes[h]=prefixes.get(h,0) | (1 if valid else 2)
                    counts['visits']+=1
                    counts['legal']+=valid
                if action not in legal:
                    break
                seen.add(action)
                legal=(legal|q.adj[action])-seen
        counts['multi_questions']+=1
        counts['prefixes']+=len(prefixes)
        counts['mixed']+=sum(mask==3 for mask in prefixes.values())
    return counts


def main(out,end,normalize_dead=False,paired=False,lr_scale=1.,state_penalty=False,rtg=None,uniform_illegal=False,resume_step=None,from_lookup=False,expansion_bonus=False,depth=6,rollouts=8,temperature=1.):
    start=0 if from_lookup else 48000
    assert end>start
    parent=ROOT/'rl_normalized_48000'
    cfg=json.loads((parent/'config.json').read_text())
    src=parent/'step_48000.pt'
    ck=torch.load(src,map_location='cpu',weights_only=False)
    store=ContextStore(ROOT/'hard_n64')
    assert cfg['dataset']==store.fingerprint and ck['step']==48000
    if resume_step is None:
        out.mkdir(parents=True,exist_ok=False)
    tok=Tokenizer(256,enable_stop=True)
    model=TransformerLM(len(tok),6,1,128,512,4096,dropout=0).cuda()
    model.load_state_dict(ck['model'])
    val=eval_questions(store,'val',tok)
    fixed=None
    if from_lookup:
        # Define the fixed panel using the comparison arm before replacing weights.
        _,rows=evaluate(model,val,tok)
        _,fixed=diagnostics(model,val,rows,tok)
        assert len(fixed)==140
        from frontier_rl import SOURCE
        src=SOURCE.parent.parent/f'L{depth}'/SOURCE.name
        lookup=torch.load(src,map_location='cpu',weights_only=False)
        assert lookup['updates']==20000 and lookup['config']['depth']==depth
        if depth==6:
            assert hashlib.sha256(src.read_bytes()).hexdigest()==cfg['source_sha']
        else:
            model=TransformerLM(len(tok),depth,1,128,512,4096,dropout=0).cuda()
        model.load_state_dict(lookup['model'])
    opt=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=0)
    if not from_lookup:
        opt.load_state_dict(ck['optimizer'])
    for group in opt.param_groups:
        group['lr']*=lr_scale
    torch.cuda.set_rng_state(ck['rng'])
    config=dict(parent=str(src),sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        dataset=store.fingerprint,git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        start=start,end=end,seed=cfg['seed'],queries=32,rollouts=rollouts,local_draws=64,budget=None,
        best_metric='multi_hop_full_reach',state_penalty=state_penalty,
        rtg=rtg,uniform_illegal=uniform_illegal,local_probes=0 if rtg=='only' else 32,
        copy_slots=0 if rtg=='only' else 4,max_failure_slots=0 if rtg=='only' else 14,ordinary=ExpansionBonusEpisode.ordinary_reward if expansion_bonus else 0,dead_end=2,goal=3,discount=1,
        normalize_dead=normalize_dead,paired=paired,lr=opt.param_groups[0]['lr'])
    if from_lookup:
        config.update(fresh_optimizer=True,data_step_offset=48000,sft_updates=20000)
        if depth!=6:
            config['depth']=depth
    if temperature!=1.:
        config['train_temperature']=temperature
    if resume_step is None:
        atomic_json(out/'config.json',config)
    else:
        saved=json.loads((out/'config.json').read_text())
        if any(saved.get(key)!=value for key,value in config.items() if key!='git'):
            raise ValueError('Resume configuration differs from saved run')
    train=Sampler(store,'train',tok,cfg['seed'],True)
    if state_penalty or rtg:
        from frontier_goal_panel import read_panel, score_panel
        panel=read_panel(val)
    best=-1;replays=0;with_legal=0;pairs=0
    episode_type=UniformPenaltyEpisode if uniform_illegal else StepEpisode if rtg else FrontierEpisode
    if expansion_bonus:
        episode_type=ExpansionBonusEpisode
    first=start
    sampled_dead=Counter()
    if resume_step is not None:
        assert start+1000<=resume_step<end
        history=sorted((json.loads(p.read_text()) for p in out.glob('val_*.json')),key=lambda x:x['step'])
        assert history[-1]['step']==resume_step
        _,rows=evaluate(model,val,tok)
        _,fixed=diagnostics(model,val,rows,tok,fixed)
        best=max(x['metrics']['multi_hop']['reach']['63'] for x in history)
        last=history[-1]
        replays,with_legal,pairs=(last[key] for key in ('replay_rows','replay_with_legal','paired_rows'))
        ck=torch.load(out/f'step_{resume_step}.pt',map_location='cpu',weights_only=False)
        assert ck['step']==resume_step
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        torch.cuda.set_rng_state(ck['rng'])
        first=resume_step+1
    for step in range(first,end+1):
        if step>start:
            rng=train.rng=np.random.default_rng([cfg['seed'],step+48000-start])
            qs=[nodes_only(train.question(1)) for _ in range(32)]
            # Each legal action consumes a distinct node. A reachable goal must
            # be reached by the Nth action or the trajectory has already failed.
            eps=episodes(model,qs,rollouts,tok,False,episode_type,len(qs[0].actions),temperature)
            opt.zero_grad(set_to_none=True)
            if rtg:
                returns=[e.returns() for e in eps]
                if uniform_illegal and step<=start+1000:
                    audit=first_expansion_audit(model,qs,eps,returns,tok,rollouts,temperature)
                    with (out/'first_expansion.jsonl').open('a') as stream:
                        print(json.dumps(dict(step=step,groups=audit)),file=stream)
                full_backward(model,qs,eps,tok,rollouts,step_returns=returns,temperature=temperature)
                if temperature!=1.:
                    sampled_dead.update(dead_sampling_counts(eps,rollouts))
            else:
                full_backward(model,qs,eps,tok,rollouts,rewards=[terminal(e,state_penalty) for e in eps],temperature=temperature)
            n=0
            if rtg!='only':
                probes,n=probes_for(qs,eps,rng,tok)
                if paired:
                    pairs+=pair_available_goals(probes,n,rng)
                hits=local_update(model,probes,tok,normalize_dead,state_penalty)
                replays+=n;with_legal+=hits[4:4+n].sum().item()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step==start+1 or step==first:
                print('first update',step,'failure probes',n,flush=True)
        if step%1000==0 or step in (start+100,end):
            metrics,rows=evaluate(model,val,tok)
            diag,fixed=diagnostics(model,val,rows,tok,fixed)
            if temperature!=1.:
                diag['training_dead_since_last_eval']=dict(sampled_dead)
                sampled_dead.clear()
            if from_lookup:
                diag['first_hop']=first_hop_validation(model,val,tok)
            if rtg:
                diag['behavior']=behavior(val,rows,tok,episode_type)
            if state_penalty or rtg:
                atomic_json(out/f'goal_panel_{step}.json',score_panel(model,panel,tok))
            reach=metrics['multi_hop']['reach']
            score=reach[max(reach)]
            atomic_json(out/f'val_{step}.json',dict(step=step,metrics=metrics,dead=diag,
                        replay_rows=replays,replay_with_legal=with_legal,paired_rows=pairs))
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
        if rtg:
            diag['behavior']=behavior(qs,rows,tok,episode_type)
        atomic_json(out/f'{name}_test.json',dict(step=chosen,metrics=metrics,dead=diag,rows=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'tiered_dead_72k')
    p.add_argument('--end',type=int,default=72000)
    p.add_argument('--normalize-dead',action='store_true')
    p.add_argument('--paired',action='store_true')
    p.add_argument('--state-penalty',action='store_true')
    p.add_argument('--rtg',choices=('only','with-local'))
    p.add_argument('--uniform-illegal',action='store_true')
    p.add_argument('--resume-step',type=int)
    p.add_argument('--from-lookup',action='store_true')
    p.add_argument('--depth',type=int,choices=(6,12),default=6)
    p.add_argument('--expansion-bonus',action='store_true')
    p.add_argument('--rollouts',type=int,choices=(8,16),default=8)
    p.add_argument('--temperature',type=float,choices=(1.,2.,4.),default=1.)
    p.add_argument('--lr-scale',type=float,choices=(1.,.25),default=1.)
    args=p.parse_args()
    if args.rtg and args.state_penalty:
        p.error('RTG uses the -3 premature goal penalty')
    if args.uniform_illegal and args.rtg!='only':
        p.error('uniform illegal penalty is implemented for pure rollout')
    if args.from_lookup and not args.uniform_illegal:
        p.error('lookup comparison uses uniform illegal penalties')
    if args.expansion_bonus and not args.uniform_illegal:
        p.error('expansion bonus requires uniform illegal penalties')
    if args.depth!=6 and not args.from_lookup:
        p.error('L12 requires an L12 lookup checkpoint')
    main(args.out,args.end,args.normalize_dead,args.paired,args.lr_scale,args.state_penalty,args.rtg,args.uniform_illegal,args.resume_step,args.from_lookup,args.expansion_bonus,args.depth,args.rollouts,args.temperature)
