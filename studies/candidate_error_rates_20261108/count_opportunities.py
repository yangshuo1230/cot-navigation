"""Count native candidate opportunities before the first semantic error."""
from collections import Counter
from pathlib import Path
import gzip
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
R = Path(__file__).resolve().parent
AUDIT = ROOT/'studies/depth_first_errors_20261106'
sys.path.insert(0, str(ROOT/'studies/base6_natural_errors_20261105'))
from analyze_native import a, oracle


def main():
    sources = json.loads((AUDIT/'summary.json').read_text())['models']
    with gzip.open(AUDIT/'per_query.json.gz','rt') as f:
        indexed = {(r['model'],r['index']):r['first_error'] for r in json.load(f)}
    counts = Counter()
    for source in sources:
        binding = source['model']
        name = binding['name']
        cp = Path(binding['checkpoint'])
        cfg = a.load_config([cp.parents[1]/'resolved_config.yaml'])
        tok = a.Tokenizer.from_config(cfg)
        store = a.ContextStore(ROOT/cfg.data.root)
        raw = Path(source['source']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==source['source_sha256']
        rows = [json.loads(l) for l in raw.splitlines()]
        assert len(rows)==512
        for c in rows:
            ix = c['query_id']
            ids = store.node_vocab_ids(ix,tok)
            adj = {ids[u]:[ids[v] for v in vs] for u,vs in enumerate(store.adj(ix))}
            P = len(c['prompt_tokens'])
            seq = c['prompt_tokens']+c['trace_tokens']
            ref = indexed[name,ix]
            o = oracle(seq,P,adj,seq[P-3],seq[P-2],tok)
            for e in o['events']:
                if e['stage']!='candidates':
                    continue
                kind = 'legal' if e['legal'] else 'other'
                if not e['legal']:
                    assert e['q']==ref['q'] and e['actual']==ref['actual']
                    assert len(adj[e['cur']])==ref['graph_outdegree'] and e['remaining']==ref['remaining']
                    for category in ('outside_graph','non_successor'):
                        if ref['kind'] in (category,'overrun_'+category):
                            kind = category
                counts[name,c['label'],len(adj[e['cur']]),e['remaining'],kind] += 1
        print(name,len(rows),flush=True)
    rows = [dict(model=m,label=y,degree=d,remaining=n,kind=k,count=v) for (m,y,d,n,k),v in sorted(counts.items())]
    assert sum(x['count'] for x in rows if x['kind'] in ('outside_graph','non_successor'))==453
    (R/'sweep_opportunities.json').write_text(json.dumps(rows),encoding='utf8')


if __name__=='__main__':
    main()
