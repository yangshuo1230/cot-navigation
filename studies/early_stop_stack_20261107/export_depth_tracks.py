"""Export attention on frozen natural first-error prefixes from the depth sweep."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
R = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'studies/base6_natural_errors_20261105'))
from analyze_native import a, oracle

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import numpy as np
import torch


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def export(binding, source, rows):
    model_name = binding['name']
    cp = Path(binding['checkpoint'])
    assert hashlib.sha256(cp.read_bytes()).hexdigest() == binding['sha256']
    path = Path(source['source'])
    cache = path.read_bytes()
    assert hashlib.sha256(cache).hexdigest() == source['source_sha256']
    cached = {c['query_id']: c for c in map(json.loads, cache.splitlines())}
    cfg = a.load_config([cp.parents[1] / 'resolved_config.yaml'])
    tok = a.Tokenizer.from_config(cfg)
    store = a.ContextStore(ROOT / cfg.data.root)
    model = a.build_model(cfg.model, len(tok), tok.pad).eval().cuda()
    model.load_state_dict(torch.load(cp, map_location='cpu', weights_only=False)['model'])
    assert len(cached) == 512
    rows = [r for r in rows if r['model'] == model_name and r['first_error']]
    entries = []
    for stage in ['candidates', 'stack']:
        pool = []
        for row in rows:
            e = row['first_error']
            if e['stage'] != stage:
                continue
            if stage == 'candidates' and e['kind'] != 'early_stop':
                continue
            if e['actual'] == tok.id('<STOP>') and row['forced_stop']:
                continue
            pool.append(row)
        # Prefer stack-content errors. If the only cases are model-emitted STOP,
        # keep one per available class, since these prefixes are near the limit.
        content_errors = [r for r in pool if r['first_error']['actual'] != tok.id('<STOP>')]
        pool = content_errors or pool
        # Prefer one reachable and one unreachable example, keeping prefixes short.
        pool.sort(key=lambda r: (r['first_error']['q'], r['index']))
        chosen = [next((r for r in pool if r['label'] == label), None) for label in [0, 1]]
        chosen = [r for r in chosen if r is not None]
        if content_errors:
            chosen += [r for r in pool if r not in chosen][:2 - len(chosen)]
        for row in chosen:
            entries.append(capture(model, model_name, binding, source, cached[row['index']], row['first_error'], tok, store))
    return entries


def capture(model, model_name, binding, source, cached, audited, tok, store):
    ix = cached['query_id']
    prompt = cached['prompt_tokens']
    P = len(prompt)
    seq = (prompt + cached['trace_tokens'])[:audited['p'] + 1]
    q = audited['q']
    nn = store.node_vocab_ids(ix, tok)
    adj = {nn[u]: [nn[v] for v in vs] for u, vs in enumerate(store.adj(ix))}
    observed = oracle(seq, P, adj, seq[P-3], seq[P-2], tok)
    e = observed['first_error']
    assert all(e[k] == audited[k] for k in ['q', 'p', 'stage', 'actual', 'expected'])
    assert len(seq) == q + 2 and seq[q + 1] == e['actual']
    names = {v: f'N{i+1:02d}' for i, v in enumerate(nn)}
    def name(v):
        return names.get(v, tok.name(v))

    x = torch.tensor(seq, device='cuda')[None]
    for precision in ['fp32', 'bf16']:
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=precision == 'bf16'):
            logits, weights = model(x, return_attn=True)
        prediction = int(logits[0, q].argmax())
        if precision == 'fp32' or prediction == e['actual']:
            W = np.stack([w[0, 0].float().cpu().numpy() for w in weights]).astype('<f4', copy=False)
            selected_precision, selected_prediction = precision, prediction
        if prediction == e['actual']:
            break
    row_error = float(np.max(np.abs(W.sum(-1) - 1)))
    assert row_error < (.005 if selected_precision == 'bf16' else 4e-6)
    assert not np.any(np.triu(W, 1))
    assert W.shape == (binding['depth'], len(seq), len(seq))
    raw = W.tobytes()
    stem = f'{model_name}_{ix}'
    (R / 'explorer' / f'{stem}.attention.f32.gz').write_bytes(gzip.compress(raw, compresslevel=3))

    records = []
    for i, r in enumerate(observed['records'] + [observed['current']], 1):
        def field(lo, hi):
            return [name(t) for t in seq[lo:min(hi, len(seq))]]
        records.append(dict(record=i, start=r['start'], end=r.get('end', len(seq)), a=r['a'], b=r['b'], c=r['c'],
                            stack=field(r['start'], r['a']), visited=field(r['a']+1, r['b']), candidates=field(r['b']+1, r['c']),
                            action=r.get('action') or '未完成／首错', argument=name(r['argument']) if r.get('argument') is not None else None))
    inv = {v: i for i, v in enumerate(nn)}
    events = observed['events']
    summary = dict(index=ix, label=cached['label'], records=len(records), tokens=len(seq), first_error_q=q,
                   max_depth=max(z['depth'] for z in events), pushes=sum(r['action']=='PUSH' for r in records),
                   pops=sum(r['action']=='POP' for r in records), visited=max(z['visited_size'] for z in events))
    detail = dict(stage=e['stage'], record=e['record']+1, q=q, p=e['p'], label=cached['label'], index=ix,
                  native=name(e['actual']), expected=[name(t) for t in e['expected']], replay=name(selected_prediction),
                  reproduces_native=selected_prediction==e['actual'], precision=selected_precision, file=stem,
                  shape=list(W.shape), row_sum_max_error=row_error)
    data = dict(labels=[name(t) for t in seq], raw_ids=seq, info=observed['info'], prompt_len=P, records=records,
                graph=dict(labels=[names[v] for v in nn], edges=[[inv[seq[p+1]], inv[seq[p+2]]] for p in range(0, P-4, 3)]),
                source=name(seq[P-3]), target=name(seq[P-2]), default_position=q, summary=summary, attention_shape=list(W.shape),
                attention_sha256=hashlib.sha256(raw).hexdigest(), checkpoint=str(binding['checkpoint']),
                checkpoint_sha256=binding['sha256'], predictions_sha256=source['source_sha256'], model=model_name, natural_error=detail)
    (R / 'explorer' / f'{stem}.json').write_text(json.dumps(data, ensure_ascii=False), encoding='utf8')
    print(model_name, ix, e['stage'], q, selected_precision, detail['reproduces_native'], flush=True)
    return detail


def main():
    torch.set_num_threads(2)
    studies = ROOT / 'studies'
    audit = studies / 'depth_first_errors_20261106'
    with gzip.open(audit / 'per_query.json.gz', 'rt') as f:
        rows = json.load(f)
    sources = {m['model']['name']: m for m in read(audit / 'summary.json')['models']}
    only = set(sys.argv[1:])
    manifest = R / 'depth_tracks.json'
    entries = read(manifest) if only else {}
    for binding in read(studies / 'depth_attention_20261104/models.json'):
        model_name = binding['name']
        if model_name == 'L12_s1' or (only and model_name not in only):
            continue
        entries[model_name] = export(binding, sources[model_name], rows)
        manifest.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
