"""N16 from-scratch RLOO pilot. Run from a checkout with PYTHONPATH=src."""
import argparse
import gzip
import hashlib
import json
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from cot_navigation.data.reachability.dataset import ContextStore
from cot_navigation.models.transformer import TransformerLM
from cot_navigation.protocols.render import context_prompt
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.protocols.trace_audit import validate_nodes


@dataclass
class Query:
    index: int
    prompt: list
    actions: list
    adj: dict
    src: int
    dst: int
    label: int


def query(store, i, tok):
    nodes = store.node_vocab_ids(i, tok)
    assert len(nodes) == store.arrays['node_token'].shape[1] == len(set(nodes))
    a = store.arrays
    edges = list(zip(a['edge_src'][i].tolist(), a['edge_dst'][i].tolist()))
    s, t = int(a['s_topo'][i]), int(a['t_topo'][i])
    prompt = context_prompt(tok, nodes, edges, s, t)
    adj = {v: set() for v in nodes}
    for u, v in edges:
        adj[nodes[u]].add(nodes[v])
    return Query(int(i), prompt, sorted(nodes) + [tok.yes, tok.no], adj,
                 nodes[s], nodes[t], int(a['label'][i]))


@dataclass
class Episode:
    q: Query
    actions: list = field(default_factory=list)
    prefix: int = 0
    error: str = ''
    pred: int | None = None
    success: bool = False
    backtracks: int = 0
    correct_backtracks: int = 0
    start_correct: bool = False

    def __post_init__(self):
        self.stack = [self.q.src]
        self.seen = {self.q.src}

    def take(self, token, tok):
        self.actions.append(token)
        answer = token in (tok.yes, tok.no)
        if answer:
            self.pred = int(token == tok.yes)
        if self.error:  # Evaluation continues naturally after the first error.
            return
        if len(self.actions) == 1:
            self.start_correct = token == self.q.src
            if self.start_correct:
                self.prefix = 1
            else:
                self.error = 'wrong_start'
            return
        goal = self.stack[-1] == self.q.dst
        popped = False
        if not goal:
            while self.stack and not self.q.adj[self.stack[-1]] - self.seen:
                self.stack.pop()
                popped = True
        backtrack = bool(popped and self.stack)
        self.backtracks += int(backtrack)
        if answer:
            self.success = (goal if self.pred else not self.stack) and self.pred == self.q.label
            if not self.success:
                self.error = 'wrong_or_early_answer'
        elif goal or not self.stack:
            self.error = 'continued_after_terminal'
        elif token in self.seen:
            self.error = 'repeated_node'
        elif token not in self.q.adj[self.stack[-1]]:
            self.error = 'illegal_successor'
        else:
            self.stack.append(token)
            self.seen.add(token)
            self.prefix += 1
            self.correct_backtracks += int(backtrack)

    def reward(self, arm, alpha=0.2):
        if arm == 'copy':
            return float(self.start_correct)
        if self.success:
            return 1.0
        return alpha * self.prefix / len(self.q.adj) if arm == 'B' else 0.0


@torch.no_grad()
def rollout(model, qs, group, tok, *, greedy=False, copy_only=False):
    device = model.embed.weight.device
    episodes = [Episode(q) for q in qs for _ in range(group)]
    prompts = torch.tensor([e.q.prompt for e in episodes], device=device)
    options = torch.tensor([e.q.actions for e in episodes], device=device)
    live = list(range(len(episodes)))
    for _ in range(len(qs[0].adj) + 1):
        logits = model(prompts)[:, -1].float().gather(1, options)
        picks = logits.argmax(1, keepdim=True) if greedy else logits.softmax(1).multinomial(1)
        tokens = options.gather(1, picks).flatten()
        keep = []
        for row, token in enumerate(tokens.tolist()):
            e = episodes[live[row]]
            e.take(token, tok)
            if copy_only:
                continue
            if e.pred is None and (greedy or not e.error):
                keep.append(row)
        if not keep:
            break
        prompts = torch.cat((prompts, tokens[:, None]), dim=1)[keep]
        options = options[keep]
        live = [live[j] for j in keep]
    for e in episodes:
        if not copy_only and not (e.success or e.error):
            e.error = 'budget'
    return episodes


def advantages(episodes, arm, alpha=0.2):
    scores = np.array([e.reward(arm, alpha) for e in episodes]).reshape(-1, 4)
    adv = scores - (scores.sum(axis=1, keepdims=True) - scores) / 3
    adv[np.ptp(scores, axis=1) == 0] = 0
    return adv.flatten(), float(np.mean(np.ptp(scores, axis=1) > 0))


def policy_loss(model, episodes, adv, tok):
    device = model.embed.weight.device
    rows = [e.q.prompt + e.actions for e in episodes]
    prompt_len = len(episodes[0].q.prompt)
    width = max(map(len, rows))
    ids = torch.tensor([r + [tok.pad] * (width - len(r)) for r in rows], device=device)
    opts = torch.tensor([e.q.actions for e in episodes], device=device)
    logits = model(ids[:, :-1])[:, prompt_len - 1:].float()
    logits = logits.gather(2, opts[:, None].expand(-1, logits.size(1), -1))
    target = ids[:, prompt_len:]
    indices = (target[:, :, None] == opts[:, None]).long().argmax(2)
    lp = logits.log_softmax(-1).gather(2, indices[:, :, None]).squeeze(2)
    seq_lp = lp.masked_fill(target == tok.pad, 0).sum(1)
    return -(torch.as_tensor(adv, dtype=seq_lp.dtype, device=device) * seq_lp).mean()


def summary(eps):
    n = len(eps)
    opp = sum(e.backtracks for e in eps)
    cells = Counter()
    for e in eps:
        if e.pred is None:
            cells['invalid_positive' if e.q.label else 'invalid_negative'] += 1
        elif e.q.label:
            cells['tp' if e.pred else 'fn'] += 1
        else:
            cells['fp' if e.pred else 'tn'] += 1
    tp, tn, fp, fn, ip, ine = (cells[k] for k in ('tp','tn','fp','fn','invalid_positive','invalid_negative'))
    def ratio(x, y):
        return x / y if y else None
    rec, spec = ratio(tp,tp+fn), ratio(tn,tn+fp)
    copied = sum(e.start_correct for e in eps)
    successes = sum(e.success for e in eps)
    return dict(n=n, joint=successes/n, successes=successes, start_correct=copied,
                start_copy_rate=copied/n, search_success_given_copy=ratio(successes,copied),
                mean_prefix=sum(e.prefix for e in eps)/n, opportunities=opp,
                backtrack_rate=ratio(sum(e.correct_backtracks for e in eps),opp),
                tp=tp, tn=tn, fp=fp, fn=fn, invalid_positive=ip, invalid_negative=ine,
                positive_support=tp+fn+ip, negative_support=tn+fp+ine,
                precision=ratio(tp,tp+fp), recall=rec, specificity=spec, f1=ratio(2*tp,2*tp+fp+fn),
                balanced_accuracy=(rec+spec)/2 if rec is not None and spec is not None else None,
                coverage=(n-ip-ine)/n, all_positive_support_recall=ratio(tp,tp+fn+ip), accuracy=(tp+tn)/n)


def evaluate(model, qs, tok, *, copy_only=False):
    eps = []
    for i in range(0, len(qs), 32):
        eps.extend(rollout(model, qs[i:i+32], 1, tok, greedy=True, copy_only=copy_only))
    if copy_only:
        correct = sum(e.start_correct for e in eps)
        return {'overall': dict(n=len(eps), start_correct=correct, start_copy_rate=correct/len(eps))}
    for e in eps:
        nodes = e.actions if e.pred is None else e.actions[:-1]
        legal = validate_nodes(nodes, e.q.label, e.q.adj, e.q.src, e.q.dst, tok, fifo=False)['valid']
        assert e.success == (legal and e.pred == e.q.label)
    groups = {'overall': eps, 'positive': [e for e in eps if e.q.label],
              'negative': [e for e in eps if not e.q.label],
              'requires_search': [e for e in eps if e.q.src != e.q.dst and e.q.adj[e.q.src]]}
    return {key: summary(rows) for key, rows in groups.items() if rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--depth', type=int, required=True, choices=(6,12))
    p.add_argument('--arm', required=True, choices=('A','B','copy'))
    p.add_argument('--alpha', type=float, default=0.2)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=2000)
    a = p.parse_args()
    if not 0 <= a.alpha < 1 or (a.arm != 'B' and a.alpha != 0.2):
        p.error('--alpha applies to arm B and must be in [0, 1)')
    copy_only = a.arm == 'copy'
    a.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(0)
    tok = Tokenizer(256, enable_stop=True)
    model = TransformerLM(len(tok), a.depth, 1, 128, 512, 4096, dropout=0).cuda()
    store = ContextStore(a.data)
    assert store.fingerprint and len(tok) == 271
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.)
    train = store.indices('train')
    pools = [train[store.arrays['label'][train] == label] for label in (0,1)]
    val = [query(store, i, tok) for i in store.indices('val')]
    assert len(val) == 512 and sum(q.label for q in val) == 256
    state_hash = hashlib.sha256()
    for param in model.parameters():
        state_hash.update(param.detach().cpu().numpy().tobytes())
    meta = dict(depth=a.depth, arm=a.arm, steps=a.steps, seed=0, fingerprint=store.fingerprint,
                initial_weights=state_hash.hexdigest(), git=subprocess.check_output(['git','-C',str(Path(__file__).resolve().parents[5]),'rev-parse','HEAD'],text=True).strip(),
                gpu=torch.cuda.get_device_name(), optimizer='AdamW', lr=3e-4, warmup=100,
                weight_decay=0., precision='fp32', batch_queries=16, group=4, max_actions=1 if copy_only else 17,
                start_protocol='sampled_in_loss', action_space='graph_nodes_plus_answers',
                alpha=a.alpha if a.arm=='B' else None,
                objective='one_step_copy' if copy_only else 'dfs',
                prefix_reward=f'{a.alpha} * legal_generated_nodes / N' if a.arm=='B' else None)
    (a.out/'config.json').write_text(json.dumps(meta,indent=2))
    def log(row):
        with (a.out/'metrics.jsonl').open('a') as f:
            print(json.dumps(row),file=f)
        print(json.dumps(row),flush=True)
    def sample(rng,n):
        ids = np.concatenate([rng.choice(pool,n//2,replace=False) for pool in pools])
        return [query(store,i,tok) for i in rng.permutation(ids)]
    zero = sample(np.random.default_rng(456),256)
    eps = []
    for i in range(0,len(zero),16):
        eps.extend(rollout(model,zero[i:i+16],4,tok,copy_only=copy_only))
    log(dict(step=0, diagnostic='random_policy', trajectories=len(eps), start_copy_rate=summary(eps)['start_copy_rate'],
             group_difference=advantages(eps,a.arm,a.alpha)[1]))
    log(dict(step=0,val=evaluate(model,val,tok,copy_only=copy_only)))
    rng = np.random.default_rng(123)
    torch.manual_seed(789)
    optimizer_updates = 0
    with gzip.open(a.out/'rollouts.jsonl.gz','wt') as trace:
        for step in range(1,a.steps+1):
            eps = rollout(model,sample(rng,16),4,tok,copy_only=copy_only)
            adv, different = advantages(eps,a.arm,a.alpha)
            opt.param_groups[0]['lr'] = 3e-4 * min(step/100,1)
            grad = 0.
            if different:
                opt.zero_grad(set_to_none=True)
                loss = policy_loss(model,eps,adv,tok)
                loss.backward()
                grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
                first_update = optimizer_updates == 0
                if first_update:
                    before = model.embed.weight.detach().clone()
                opt.step()
                optimizer_updates += 1
                if first_update:
                    delta = float((model.embed.weight.detach()-before).abs().max())
                    assert delta > 0
                    log(dict(step=step,first_optimizer_update=True,max_embedding_change=delta))
            record = [[e.q.index,e.actions,e.prefix,e.error,e.reward(a.arm,a.alpha),float(v)] for e,v in zip(eps,adv)]
            print(json.dumps([step,record],separators=(',',':')),file=trace)
            if step <= 5 or step % 20 == 0:
                log(dict(step=step,group_difference=different,grad_norm=grad,optimizer_updates=optimizer_updates,
                         start_copy_rate=sum(e.start_correct for e in eps)/len(eps),
                         joint=None if copy_only else sum(e.success for e in eps)/len(eps),
                         mean_prefix=sum(e.prefix for e in eps)/len(eps)))
            if step % 200 == 0 or step == a.steps:
                trace.flush()
                log(dict(step=step,val=evaluate(model,val,tok,copy_only=copy_only)))
                tmp = a.out/'checkpoint.tmp'
                torch.save(dict(step=step,model=model.state_dict(),optimizer=opt.state_dict()),tmp)
                tmp.replace(a.out/'latest.pt')
    (a.out/'COMPLETE').write_text(str(a.steps))


if __name__ == '__main__':
    main()
