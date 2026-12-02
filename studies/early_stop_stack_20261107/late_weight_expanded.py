"""Select new audited natural errors and matched controls for the late-layer sweep."""
from collections import defaultdict
import gzip
import hashlib
import json
import random

from export_depth_tracks import ROOT, R, a, oracle, read, torch
from late_weight_sweep_all import main as sweep, save
from recheck_weights import distance, state

AUDIT = ROOT / 'studies/depth_first_errors_20261106'
PLAN = R / 'late_weight_expanded_plan.json'
REFS = R / 'late_weight_expanded_refs.json'
OUTPUT = R / 'late_weight_expanded_results.json'


def selection(rows, previous, names):
    rng = random.Random(20261108)
    plan = {}
    for name in names:
        prior = {x['case']['index'] for x in previous[name]}
        eligible = [r for r in rows if r['model']==name and r['index'] not in prior and r['first_error']]
        chosen = []
        for label in (0,1):
            subset = [r for r in eligible if r['label']==label]
            groups = [
                ('candidate_early_end', 8, [r for r in subset if r['first_error']['kind']=='early_stop']),
                ('candidate_wrong_node', 4, [r for r in subset if r['first_error']['stage']=='candidates'
                 and r['first_error']['kind'] not in ('early_stop','wrong_symbol')]),
            ]
            for kind, count, pool in groups:
                chosen.extend((kind,r) for r in rng.sample(pool,min(count,len(pool))))
        for r in eligible:
            e = r['first_error']
            if e['stage']!='stack' or (e['actual_name']=='<STOP>' and r['forced_stop']):
                continue
            kind = {'<STOP>':'stack_model_stop','|':'stack_early_end'}.get(e['actual_name'],'stack_wrong_token')
            chosen.append((kind,r))
        plan[name] = [dict(index=r['index'],q=r['first_error']['q'],stage=r['first_error']['stage'],
                           native=r['first_error']['actual_name'],actual_id=r['first_error']['actual'],
                           label=r['label'],kind=kind) for kind,r in chosen]
        assert len({c['index'] for c in plan[name]})==len(plan[name])
    return plan


def match(binding, source, cases):
    from pathlib import Path
    cp = Path(binding['checkpoint'])
    raw = Path(source['source']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==source['source_sha256']
    records = {c['query_id']:c for c in map(json.loads,raw.splitlines())}
    cfg = a.load_config([cp.parents[1]/'resolved_config.yaml'])
    tok = a.Tokenizer.from_config(cfg)
    store = a.ContextStore(ROOT/cfg.data.root)
    targets = []
    for case in cases:
        c = records[case['index']]
        seq,P,adj = state(c,store,tok)
        e = oracle(seq[:case['q']+2],P,adj,seq[P-3],seq[P-2],tok)['first_error']
        assert e['q']==case['q'] and e['actual']==case['actual_id'] and c['label']==case['label']
        targets.append((case,e,seq[e['q']],[]))
    for ix,c in records.items():
        seq,P,adj = state(c,store,tok)
        groups = defaultdict(list)
        for e in oracle(seq,P,adj,seq[P-3],seq[P-2],tok)['events']:
            if e['legal']:
                groups[e['stage'],e['remaining']>0].append(e)
        for case,e,input_id,pool in targets:
            if ix==case['index']:
                continue
            eligible = groups.get((e['stage'],e['remaining']>0))
            if not eligible:
                continue
            score = lambda x: distance(e,x,seq,input_id,c['label']==case['label'],case['native']=='<STOP>')
            x = min(eligible,key=score)
            pool.append((score(x),ix,x['q']))
    refs = []
    for case,e,_,pool in targets:
        controls = [dict(index=ix,q=q,precision='fp32',match=score) for score,ix,q in sorted(pool)[:2]]
        refs.append(dict(case=case,error=dict(index=case['index'],q=case['q'],precision='fp32'),controls=controls))
    return refs


def main():
    torch.set_num_threads(2)
    bindings = read(ROOT/'studies/depth_attention_20261104/models.json')
    sources = {m['model']['name']:m for m in read(AUDIT/'summary.json')['models']}
    with gzip.open(AUDIT/'per_query.json.gz','rt') as f:
        rows = json.load(f)
    previous = read(R/'weight_recheck.json')
    plan = selection(rows,previous,[b['name'] for b in bindings])
    save(plan,PLAN)
    print('PLAN',sum(map(len,plan.values())),{k:len(v) for k,v in plan.items()},flush=True)
    refs = read(REFS) if REFS.exists() else {}
    for binding in bindings:
        name = binding['name']
        if name not in refs:
            refs[name] = match(binding,sources[name],plan[name])
            save(refs,REFS)
        assert [r['case'] for r in refs[name]]==plan[name]
        print('MATCHED',name,len(refs[name]),flush=True)
    sweep(REFS,OUTPUT)


if __name__=='__main__':
    main()
