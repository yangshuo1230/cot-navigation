"""Compare validation-selected N64 policies on a separate graph sample."""
import hashlib
import argparse
import json
from collections import deque

import numpy as np
import torch

from frontier_n64_goal import ROOT, validation_history
from frontier_rl import ContextStore, Tokenizer, TransformerLM, atomic_json, eval_questions, evaluate


def read(path):
    return json.loads(path.read_text())


def select(arms):
    candidates = []
    for arm in arms:
        run = ROOT / arm
        cfg = read(run / 'config.json')
        assert (run / 'best_test.json').is_file() and (run / 'final_test.json').is_file()
        records = [read(p) for p in validation_history(run)]
        best = max(records, key=lambda v: (v['metrics']['multi_hop']['reach']['15'], -v['step']))
        assert max(v['step'] for v in records) == cfg['steps']
        candidates.append(dict(arm=arm, step=best['step'], score=best['metrics']['multi_hop']['reach']['15'],
                               init=cfg['source_sha'], dataset=cfg['dataset']))
    return max(candidates, key=lambda v: v['score'])


def distance(q):
    queue = deque([(q.src, 0)])
    seen = {q.src}
    while queue:
        node, depth = queue.popleft()
        if node == q.dst:
            return depth
        for child in q.adj[node] - seen:
            queue.append((child, depth + 1))
            seen.add(child)
    raise ValueError('unreachable confirmation question')


def summarize(times, ids, keep):
    budgets = np.array([2, 4, 8, 15, 63])
    rl, sft = [times[name][keep, None] <= budgets for name in ('rl', 'sft')]
    diff = rl.astype(int) - sft
    graphs, inv = np.unique(ids[keep], return_inverse=True)
    totals = np.zeros((len(graphs), len(budgets)))
    np.add.at(totals, inv, diff)
    counts = np.bincount(inv)
    rng = np.random.default_rng(117)
    samples = []
    for _ in range(100):
        w = rng.multinomial(len(graphs), np.full(len(graphs), 1 / len(graphs)), size=100)
        samples.append((w @ totals) / (w @ counts)[:, None])
    ci = np.quantile(np.concatenate(samples), [.025, .975], axis=0)
    return {int(b): dict(n=len(diff), rl=int(rl[:, j].sum()), sft=int(sft[:, j].sum()),
                         gained=int((diff[:, j]>0).sum()), lost=int((diff[:, j]<0).sum()),
                         delta=float(diff[:, j].mean()), ci95=ci[:, j].tolist()) for j,b in enumerate(budgets)}


def main(panel='confirm_49173'):
    out = ROOT / panel
    plan = read(out / 'evaluation_plan.json')
    chosen = {k: select(plan[k]) for k in ('rl', 'sft')}
    assert chosen['rl']['init'] == chosen['sft']['init'] and chosen['rl']['dataset'] == chosen['sft']['dataset']
    for row in chosen.values():
        row['sha256'] = hashlib.sha256((ROOT / row['arm'] / 'best.pt').read_bytes()).hexdigest()
    lock = out / 'selected.json'
    if lock.exists():
        assert read(lock) == chosen
    else:
        atomic_json(lock, chosen)
    store = ContextStore(out)
    tok = Tokenizer(256, enable_stop=True)
    qs = eval_questions(store, 'test', tok)
    assert len(qs) == store.manifest['splits']['test']['count']//2 and store.fingerprint != chosen['rl']['dataset']
    ids = np.array([store.arrays['graph_id'][q.index] for q in qs])
    depths = np.array([distance(q) for q in qs])
    model = TransformerLM(len(tok),6,1,128,512,4096,dropout=0).cuda().eval()
    times = {}
    for name,row in chosen.items():
        ck = torch.load(ROOT / row['arm'] / 'best.pt', map_location='cpu', weights_only=False)
        assert ck['step'] == row['step']
        model.load_state_dict(ck['model'])
        metrics, rows = evaluate(model, qs, tok)
        assert [r[0] for r in rows] == [q.index for q in qs]
        times[name] = np.array([len(actions)-1 if success else 64 for _,actions,_,success in rows])
        atomic_json(out / f'{name}_predictions.json', dict(metrics=metrics,rows=rows))
    groups = {'all':depths>=0, 'multi_hop':depths>=2, '2':depths==2, '3':depths==3, '4':depths==4, '5+':depths>=5}
    results = {k:summarize(times, ids, keep) for k,keep in groups.items()}
    atomic_json(out / 'comparison.json', dict(models=chosen, results=results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--panel', default='confirm_49173')
    main(parser.parse_args().panel)
