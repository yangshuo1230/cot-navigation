"""Summarize the two continuations on identical held-out graph queries."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from dfs_warm_rl import DATA, ContextStore, Tokenizer, atomic_json, branching_negative, query


def read(path):
    return json.loads(path.read_text())


def compare(out,treatment='paired'):
    control, paired = [out / name for name in ('original', treatment)]
    configs = [read(arm / 'config.json') for arm in (control, paired)]
    assert configs[0]['resume_sha'] == configs[1]['resume_sha']
    base = Path(configs[0]['resume_from']).parent
    results = [read(arm / 'complete.json') for arm in (base, control, paired)]
    assert results[1]['data_hash'] == results[2]['data_hash']
    assert results[1]['step'] == results[2]['step']
    baseline_pairs = read(control / 'initial_pair_test.json')
    assert baseline_pairs == read(paired / 'initial_pair_test.json')
    results[0]['test'].update(baseline_pairs)
    keys = ('joint', 'forced', 'unseen_after_return', 'probe_after_return', 'parent_internal',
            'history_child', 'history_parent', 'history_both', 'history_both_child_as_long')
    if configs[0].get('reference_runs'):
        assert configs[0]['reference_runs']==configs[1]['reference_runs']
        fixed=read(control/'initial_fixed_test.json')
        assert fixed==read(paired/'initial_fixed_test.json')
        results[0]['test'].update(fixed)
        keys+=('repeat_return',*fixed)
    rates = {name: {k: result['test'][k] for k in keys}
             for name, result in zip(('base', 'original', treatment), results)}
    store, tok = ContextStore(DATA), Tokenizer(256, enable_stop=True)
    with gzip.open(control / 'test.jsonl.gz', 'rt') as a, gzip.open(paired / 'test.jsonl.gz', 'rt') as b:
        changes = np.zeros((2, 2), dtype=int)
        for source, treatment in zip(a, b, strict=True):
            left, right = json.loads(source), json.loads(treatment)
            assert left[:2] == right[:2]
            if branching_negative(query(store, left[0], tok)):
                changes[int(left[-1]), int(right[-1])] += 1
    n = int(changes.sum())
    assert n == rates['original']['forced']['n']
    draws = np.random.default_rng(117).multinomial(n, changes.flatten() / n, size=20000)
    ci = np.quantile((draws[:, 1]-draws[:, 2])/n, [.025, .975]).tolist()
    atomic_json(out/'comparison.json', dict(test=rates, forced_gained=int(changes[0,1]),
                forced_lost=int(changes[1,0]), forced_delta_ci95=ci, final_step=results[1]['step']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--treatment',default='paired')
    args=parser.parse_args()
    compare(args.out,args.treatment)
