"""Sampled RL for reaching the target by expanding any visited node's outgoing edge."""
import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from .dfs_warm_rl import (DATA, LOOKUP, ContextStore, Sampler, Tokenizer, TransformerLM,
                         atomic_json, episodes, full_backward, probe_logp, query)

SOURCE = Path('outputs/n16_lookup_sft_20k/L6/milestone_20000.pt')
BUDGETS = (1, 2, 4, 8, 15)
DISCOUNT = .9


def nodes_only(q):
    assert q.label == 1 and len(q.actions) == len(q.adj) + 2
    return replace(q, actions=q.actions[:-2])


class FrontierEpisode:
    def __init__(self, q):
        self.q = q
        self.actions = []
        self.seen = set()
        self.legal = {q.src}
        self.success = False
        self.error = ''
        self.start_correct = False

    def take(self, action, tok):
        self.actions.append(action)
        if action not in self.legal:
            self.error = 'wrong_start' if not self.seen else 'illegal_expansion'
            return
        self.start_correct = True
        self.seen.add(action)
        self.legal = (self.legal | self.q.adj[action]) - self.seen
        self.success = action == self.q.dst


def terminal_reward(ep):
    # Copying the start uses no expansion budget.
    return 2 * DISCOUNT ** max(0, len(ep.actions) - 2) if ep.success else 0.


def reference_probe(q, rng, tok, dead_only=False, max_expansions=None):
    ep = FrontierEpisode(q)
    ep.take(q.src, tok)
    choices = []
    while not ep.success and (max_expansions is None or len(ep.actions)<=max_expansions):
        if not dead_only or not (q.adj[ep.actions[-1]] - ep.seen):
            choices.append((q, ep.actions.copy(), ep.legal, 'expand'))
        ep.take(int(rng.choice(sorted(ep.legal))), tok)
    if not choices:
        if dead_only:
            return None
        return q, [], {q.src}, 'copy'
    return choices[int(rng.integers(len(choices)))]


def goal_pair_loss(lp, legal, goals, bonuses, draws):
    # Draw a competitor without consulting legality. A warm two-action policy
    # can still explore the goal when the full policy gives it tiny probability.
    with torch.no_grad():
        competitors = lp.detach().scatter(1, goals[:, None], -torch.inf).softmax(1)
        other = competitors.multinomial(1)
    pair = torch.cat((goals[:, None], other), dim=1)
    pair_lp = (lp.gather(1, pair) / 8).log_softmax(1)
    with torch.no_grad():
        choices = pair_lp.exp().multinomial(draws, replacement=True)
        valid = legal.gather(1, pair.gather(1, choices))
        reward = 2 * valid.float() - 1 + (valid & (choices == 0)) * bonuses[:, None]
        advantage = (reward - reward.mean(1, keepdim=True)) * draws / (draws - 1)
    return -(advantage * pair_lp.gather(1, choices)).mean()


def local_backward(model, probes, tok, normalize_success=False, credit_arrival=False, goal_pair=False):
    lp, legal = probe_logp(model, probes, tok)
    draws = 32 if goal_pair else 64
    with torch.no_grad():
        proposal = .5 * lp.exp() + .5 / lp.size(1)
        actions = proposal.multinomial(draws, replacement=True)
        reward = 2 * legal.gather(1, actions).float() - 1
        if credit_arrival:
            # Apply the trajectory's existing arrival reward to sampled probe
            # actions that immediately finish a legal expansion.
            goals = actions.new_tensor([q.actions.index(q.dst) for q, _, _, _ in probes])
            bonuses = lp.new_tensor([2 * DISCOUNT ** (len(h)-1) if h else 0
                                     for _, h, _, _ in probes])
            arrived = (actions == goals[:, None]) & legal.gather(1, actions)
            reward = reward + arrived * bonuses[:, None]
        log_ratio = (lp - proposal.log()).gather(1, actions)
        if normalize_success:
            # Sampled estimator for grad log P(positive reward). No successful
            # proposal means no local update for that row.
            positive = reward > 0
            if credit_arrival:
                # If the rollout sample contains a successful arrival, its
                # terminal bonus ranks it ahead of every ordinary legal move.
                positive &= reward == reward.max(1, keepdim=True).values
            active = positive.any(1)
            weights = torch.zeros_like(log_ratio)
            weights[active] = log_ratio[active].masked_fill(~positive[active], -torch.inf).softmax(1)
            weights *= actions.size(1)
        else:
            advantage = (reward - reward.mean(1, keepdim=True)) * (draws / (draws - 1))
            weights = log_ratio.exp() * advantage
    loss = -(weights * lp.gather(1, actions)).mean()
    if goal_pair:
        assert credit_arrival
        loss = .5 * (loss + goal_pair_loss(lp, legal, goals, bonuses, draws))
    (.5 * loss).backward()


def random_arrivals(q):
    """Exact first-hit distribution of uniform sampling from distinct frontier nodes."""
    arrival = np.zeros(len(q.actions))
    if q.src == q.dst:
        arrival[0] = 1
        return arrival
    live = {frozenset([q.src]): 1.}
    for step in range(1, len(arrival)):
        nxt = defaultdict(float)
        for seen, prob in live.items():
            choices = set().union(*(q.adj[u] for u in seen)) - seen
            assert choices  # Reachable target and a legal, unfinished history.
            share = prob / len(choices)
            for v in choices:
                if v == q.dst:
                    arrival[step] += share
                else:
                    nxt[seen | {v}] += share
        live = nxt
        if not live:
            break
    assert not live and np.isclose(arrival.sum(), 1.)
    return arrival


def summarize(qs, arrivals):
    results = {}
    size=arrivals.shape[1]
    budgets=sorted(set(BUDGETS) | {size-1})
    groups = {'all': np.ones(len(qs), dtype=bool),
              'multi_hop': np.array([q.dst != q.src and q.dst not in q.adj[q.src] for q in qs])}
    for name, mask in groups.items():
        if not mask.any():
            continue
        p = arrivals[mask].mean(axis=0)
        hit = p.sum()
        cost = float(p @ np.arange(len(p)))
        results[name] = dict(n=int(mask.sum()), reach={b:float(p[:b+1].sum()) for b in budgets},
                             mean_steps_on_success=cost/hit if hit else None,
                             **{f'mean_steps_failure_as_{size}':cost + size * max(0., 1-hit)})
    return results


def eval_questions(store, split, tok):
    return [nodes_only(query(store, int(i), tok)) for i in store.indices(split)
            if store.arrays['label'][i] == 1]


def compare_random(policy, baseline):
    delta = {}
    for group, ref in baseline.items():
        own = policy[group]
        delta[group] = dict(extra_reach={b:own['reach'][b]-ref['reach'][b] for b in BUDGETS},
                            steps_saved=ref['mean_steps_failure_as_16']-own['mean_steps_failure_as_16'])
    return delta


@torch.no_grad()
def evaluate(model, qs, tok):
    size=len(qs[0].actions)
    arrivals = np.zeros((len(qs),size))
    rows = []
    legal = attempts = starts = 0
    for off in range(0,len(qs),32):
        batch = episodes(model, qs[off:off+32], 1, tok, True, FrontierEpisode, size)
        for i, ep in enumerate(batch, off):
            n = len(ep.actions)-1
            starts += ep.start_correct
            attempts += n
            legal += len(ep.seen)-int(ep.start_correct)
            if ep.success:
                arrivals[i,n] = 1
            rows.append([ep.q.index, ep.actions, ep.error, ep.success])
    return dict(**summarize(qs,arrivals),start_correct=starts, expansion_legal=legal,
                expansion_attempts=attempts, legal_rate=legal/attempts if attempts else None), rows


def run(args):
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    tok=Tokenizer(256,enable_stop=True)
    store=ContextStore(DATA)
    assert store.fingerprint == json.loads((LOOKUP/'manifest.json').read_text())['n16_graph_source']
    ck=torch.load(SOURCE,map_location='cpu',weights_only=False)
    assert ck['updates']==20000
    model=TransformerLM(len(tok),6,1,128,512,4096,dropout=0).cuda()
    model.load_state_dict(ck['model'])
    del ck
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=0)
    train=Sampler(store,'train',tok,args.seed,True)
    panels={s:eval_questions(store,s,tok) for s in ('val','test')}
    cfg=dict(source=str(SOURCE),source_sha=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
             seed=args.seed,steps=args.steps,lr=1e-4,discount=DISCOUNT,success_reward=2,
             whole_questions=32,rollouts=8,probe_rows=32,probe_draws=64,copy_probes=4,
             budgets=BUDGETS,optimizer='fresh AdamW',dataset=store.fingerprint,
             git=subprocess.check_output(['git','-C',str(Path(__file__).resolve().parents[5]),'rev-parse','HEAD'],text=True).strip())
    atomic_json(out/'config.json',cfg)
    random_ref={}
    for split,qs in panels.items():
        dist=np.stack([random_arrivals(q) for q in qs])
        random_ref[split]=summarize(qs,dist)
        np.savez_compressed(out/f'random_{split}.npz',ids=[q.index for q in qs],arrival=dist)
    atomic_json(out/'random_legal.json',random_ref)
    t0=time.monotonic()
    hits=0
    reward_sum=0.
    for step in range(args.steps+1):
        if step:
            train.rng=np.random.default_rng([args.seed,step])
            qs=[nodes_only(train.question(1)) for _ in range(32)]
            eps=episodes(model,qs,8,tok,False,FrontierEpisode,16)
            rewards=[terminal_reward(ep) for ep in eps]
            opt.zero_grad(set_to_none=True)
            full_backward(model,qs,eps,tok,8,rewards=rewards)
            probes=[(q,[],{q.src},'copy') if j<4 else reference_probe(q,train.rng,tok)
                    for j,q in enumerate(qs)]
            local_backward(model,probes,tok)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            hits+=sum(ep.success for ep in eps)
            reward_sum+=sum(rewards)
        if step in (0,100,250,500,args.steps) or step%1000==0:
            val,_=evaluate(model,panels['val'],tok)
            atomic_json(out/f'val_{step}.json',dict(step=step,metrics=val,vs_random=compare_random(val,random_ref['val']),elapsed=time.monotonic()-t0,
                        train_rollouts=256*step,train_hits=hits,train_terminal_reward=reward_sum))
            print(step,val['start_correct'],val['legal_rate'],val['all']['reach'],flush=True)
        if step==0 or step==args.steps:
            result,rows=evaluate(model,panels['test'],tok)
            atomic_json(out/f'test_{step}.json',dict(step=step,metrics=result,vs_random=compare_random(result,random_ref['test']),rows=rows))
        if step and (step%2000==0 or step==args.steps):
            tmp=out/'writing.pt'
            torch.save(dict(step=step,model=model.state_dict(),optimizer=opt.state_dict(),
                            torch_rng=torch.cuda.get_rng_state(),config=cfg),tmp)
            tmp.replace(out/f'step_{step}.pt')
    atomic_json(out/'complete.json',dict(step=step,test=result,random_legal=random_ref['test'],
                                         vs_random=compare_random(result,random_ref['test']),elapsed=time.monotonic()-t0))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=8000)
    parser.add_argument('--seed',type=int,default=9117)
    run(parser.parse_args())
