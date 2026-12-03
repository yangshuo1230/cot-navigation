"""Compare one Frontier checkpoint and its task semantics across two code trees."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys


def legacy_reward(legacy):
    import ast
    from frontier_pair_sft import allowed, parents_of
    # The standalone RL checkout lacks the DFS audit imported by its GPU
    # runner. Evaluate the original reward function with its original helpers.
    path = legacy / 'studies/dfs_rl_coldstart/frontier_outcome_grpo.py'
    reward = next(n for n in ast.parse(path.read_text()).body
                  if isinstance(n, ast.FunctionDef) and n.name == 'score')
    namespace = dict(allowed=allowed, parents_of=parents_of)
    exec(compile(ast.Module(body=[reward], type_ignores=[]), str(path), 'exec'), namespace)
    score = namespace['score']
    return score


def panel(args):
    import numpy as np
    import torch
    from cot_navigation.models.transformer import TransformerLM
    from cot_navigation.protocols.tokenizer import Tokenizer
    if args.worker == 'legacy':
        from pilot import query
        from frontier_pair_sft import demonstration
        score = legacy_reward(args.legacy)
        from cot_navigation.data.dataset import ContextStore
        from cot_navigation.data.shards import is_complete
    else:
        from cot_navigation.data.reachability.frontier import query, demonstration
        from cot_navigation.rl.reachability.frontier_grpo import score
        from cot_navigation.data.reachability.dataset import ContextStore
        from cot_navigation.data.reachability.shards import is_complete
    import cot_navigation
    assert Path(cot_navigation.__file__).resolve().is_relative_to(Path(os.environ['PYTHONPATH'].split(os.pathsep)[0]))
    tok = Tokenizer(256, enable_stop=True)
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model = TransformerLM(len(tok), args.depth, 1, 128, 512, 4096, dropout=0).eval()
    model.load_state_dict(ck['model'], strict=True)
    dtype = torch.bfloat16 if args.precision == 'bf16' else torch.float32
    model.to(dtype=dtype)
    manifest = args.data / 'manifest.json'
    assert is_complete(manifest)
    split_info = json.loads(manifest.read_text())['splits']
    if len(split_info['test']['shards']) != 1:
        raise ValueError('This Frontier comparison requires a single test shard')
    first = split_info['test']['shards'][0]['file']
    offset = split_info['train']['count'] + split_info['val']['count']
    shard = args.data / 'test' / first
    assert is_complete(shard)
    class Shard:
        node_vocab_ids = ContextStore.node_vocab_ids
    store = Shard()
    explicit = args.protocol == 'explicit'
    rows = []
    with np.load(shard, allow_pickle=False) as arrays, torch.inference_mode():
        store.arrays = {k: arrays[k] for k in arrays.files}
        for label in (0, 1):
            population = np.flatnonzero(store.arrays['label'] == label)
            if args.panel_seed is None:
                indices = population[:args.per_class]
            else:
                rng = np.random.default_rng([args.panel_seed, label])
                indices = np.sort(rng.choice(population, args.per_class, replace=False))
            if len(indices) != args.per_class:
                raise ValueError('First test shard has too few samples of requested class')
            for i in indices.tolist():
                q = query(store, i, tok)
                q.index = offset + i
                ref = demonstration(q, tok, random.Random(q.index), random.Random(321+q.index), explicit)
                prefix = []
                cache = model.new_cache(1, 'cpu', dtype) if args.cached else None
                for _ in range(128):
                    if cache is None:
                        logits = model(torch.tensor([q.prompt + prefix]), last_only=True)[0, 0]
                    elif not prefix:
                        cache.valid_length = len(q.prompt)
                        logits = model(torch.tensor([q.prompt]), cache=cache, cache_mode='prefill', last_only=True)[0, 0]
                    else:
                        pos = len(q.prompt) + len(prefix) - 1
                        cache.valid_length = next(b for b in (512,1024,2048,4096) if b > pos)
                        logits = model(torch.tensor([[prefix[-1]]]), positions=torch.tensor([[pos]]),
                                       cache=cache, cache_mode='decode', last_only=True)[0, 0]
                    v = q.actions[logits[q.actions].argmax().item()]
                    prefix.append(v)
                    if v in (tok.yes, tok.no):
                        break
                rows.append(dict(id=int(store.arrays['sample_id'][i]), index=q.index, label=label, reference=ref,
                                 generated=prefix, reward=score(q, prefix, tok, explicit),
                                 logits=hashlib.sha256(logits.float().numpy().tobytes()).hexdigest()))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--legacy', required=True, type=Path, help='RL repository root')
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--depth', required=True, type=int)
    p.add_argument('--protocol', choices=('implicit','explicit'), required=True)
    p.add_argument('--per-class', default=4, type=int)
    p.add_argument('--precision', choices=('fp32','bf16'), default='fp32')
    p.add_argument('--cached', action='store_true', help='CPU incremental decoding with the production KV bucket widths')
    p.add_argument('--panel-seed', type=int)
    p.add_argument('--archived', type=Path, help='Historical per-query evaluation JSON for the same checkpoint and pool')
    p.add_argument('--worker', choices=('legacy','candidate'), help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.per_class < 1:
        p.error('--per-class must be positive')
    if a.worker:
        print(json.dumps(panel(a)))
        return
    legacy = a.legacy.resolve()
    results = []
    for mode, paths in [('legacy', [legacy/'src', legacy/'studies/dfs_rl_coldstart']),
                        ('candidate', [Path(__file__).resolve().parents[1]/'src'])]:
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONDONTWRITEBYTECODE='1',
                   CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        out = subprocess.check_output([sys.executable, __file__, *sys.argv[1:], '--worker', mode], env=env, text=True)
        results.append(json.loads(out))
    if results[0] != results[1]:
        raise ValueError('Frontier tokens, scores or logits differ')
    rows = results[1]
    archive = None
    if a.archived:
        saved = json.loads(a.archived.read_text())
        lookup = {row['index']:row for row in saved['rows']}
        if len(lookup) != saved['n']:
            raise ValueError('Archived count or identity mismatch')
        from collections import Counter
        from importlib import import_module
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
        prov = import_module('cot_navigation.data.reachability.provenance')
        manifest = json.loads((a.data/'manifest.json').read_text())
        cfg = json.loads((a.archived.parent/'config.json').read_text())
        known_pools = cfg['pools']
        fingerprint = prov.dataset_fingerprint(a.data, manifest)
        if fingerprint not in known_pools.values() or cfg['depth'] != a.depth or cfg['protocol'] != a.protocol:
            raise ValueError('Historical evaluation protocol, depth or pool mismatch')
        if saved['step'] == 0:
            if hashlib.sha256(a.checkpoint.read_bytes()).hexdigest() != cfg['sha256']:
                raise ValueError('Historical parent checksum differs')
        elif a.checkpoint.resolve() != (a.archived.parent / f"grpo_{saved['step']:05d}.pt").resolve():
            raise ValueError('Historical checkpoint path differs')
        mismatches = []
        fields = ('joint','answer','valid','length')
        for row in rows:
            expected = lookup[row['index']]
            assert expected['label'] == row['label']
            actual = dict(zip(fields, [*row['reward'],len(row['generated'])], strict=True))
            delta = {f:[expected[f],actual[f]] for f in fields if expected[f]!=actual[f]}
            if delta:
                mismatches.append(dict(index=row['index'], sample_id=row['id'], differences=delta))
        archive = dict(rows=len(rows), matched=len(rows)-len(mismatches), mismatches=mismatches,
                       sha256=hashlib.sha256(a.archived.read_bytes()).hexdigest(), dataset_fingerprint=fingerprint,
                       fields=fields, field_differences=dict(Counter(k for m in mismatches for k in m['differences'])))
    print(json.dumps(dict(checkpoint=a.checkpoint.name, protocol=a.protocol, depth=a.depth,
                          sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                          sample_ids=[r['id'] for r in rows], per_label=a.per_class,
                          generated_tokens=sum(len(r['generated']) for r in rows),
                          panel_seed=a.panel_seed, precision=a.precision, cached=a.cached, archive=archive,
                          evidence_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
                          matched_fields=list(rows[0]), equal=True), indent=2))


if __name__ == '__main__':
    main()
