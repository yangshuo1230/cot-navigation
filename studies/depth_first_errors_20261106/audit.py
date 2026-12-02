"""Replay existing native depth-sweep test512 prefixes; no model inference."""
import sys,json,gzip,hashlib
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified')
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'studies/base6_natural_errors_20261105'))
from analyze_native import oracle
from cot_navigation.config import load_config
from cot_navigation.data.dataset import ContextStore
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.protocols.trace_audit import validate_trace
R=ROOT/'studies/depth_first_errors_20261106';R.mkdir(exist_ok=True)
bindings=json.loads((ROOT/'studies/depth_attention_20261104/models.json').read_text())
previous=json.loads((ROOT/'studies/depth_seed_metrics_20261106/summary.json').read_text())
previous={m['name']:m for m in previous['models']}
allrows=[];summaries=[];checks=[];signature=None
for b in bindings:
    run=Path(b['checkpoint']).parents[1]
    cfg=load_config([run/'resolved_config.yaml']);tok=Tokenizer.from_config(cfg)
    store=ContextStore(ROOT/cfg.data.root)
    pp=run/'eval/predictions_test_last.jsonl'
    prior=previous[f"dfs_state/L{b['depth']}/s{b['seed']}"]
    assert b['sha256']==prior['checkpoint_sha256']
    assert hashlib.sha256(pp.read_bytes()).hexdigest()==prior['predictions_sha256']
    cached=[json.loads(line) for line in pp.read_text().splitlines() if line.strip()]
    assert len(cached)==512 and Counter(r['label'] for r in cached)=={0:256,1:256}
    sig=sorted((r['query_id'],r['label'],r['prompt_tokens']) for r in cached)
    if signature is None:signature=sig
    else:assert sig==signature
    rows=[];risks=defaultdict(lambda:Counter(n=0,errors=0));mismatches=[]
    for c in cached:
        ix=c['query_id'];prompt=c['prompt_tokens'];P=len(prompt)
        nn=store.node_vocab_ids(ix,tok);adj={nn[u]:[nn[v] for v in vs] for u,vs in enumerate(store.adj(ix))}
        seq=prompt+c['trace_tokens']
        assert prompt[-3]==nn[int(store.arrays['s_topo'][ix])] and prompt[-2]==nn[int(store.arrays['t_topo'][ix])]
        observed=oracle(seq,P,adj,prompt[-3],prompt[-2],tok)
        error=observed['first_error']
        # The frozen native validator is an independent whole-record check.
        independent=validate_trace(c['trace_tokens'],c['label'],'dfs_state',adj,prompt[-3],prompt[-2],tok)
        if independent['valid'] and error and error['stage']!='answer':mismatches.append(dict(index=ix,kind='validator_valid_but_token_error',error=error['reason']))
        names={v:f'N{i+1:02d}' for i,v in enumerate(nn)}
        name=lambda t:names.get(t,tok.name(t))
        def detail(e):
            r=e['current'];initial=set(adj[e['cur']])-set(r['visited'])
            actual=e['actual'];stage=e['stage']
            kind=e['reason']
            if stage=='candidates':
                if actual==tok.id('|'):kind='early_stop'
                elif tok.node_lo<=actual<tok.node_lo+tok.n_node_tokens:
                    kind='duplicate' if actual in r['candidates'] else 'visited_leak' if actual in adj[e['cur']] and actual in r['visited'] else 'outside_graph' if actual not in nn else 'non_successor' if actual not in adj[e['cur']] else 'other_node'
                    if e['remaining']==0:kind='overrun_'+kind
                else:kind='wrong_symbol'
            return dict(q=e['q'],p=e['p'],record=e['record'],stage=stage,phase=e['phase'],sub=e['sub'],remaining=e['remaining'],initial_candidates=len(initial),printed_candidates=len(r['candidates']),graph_outdegree=len(adj[e['cur']]),field_progress=e['field_progress'],depth=e['depth'],visited_size=e['visited_size'],actual=actual,actual_name=name(actual),expected=e['expected'],expected_names=[name(t) for t in e['expected']],kind=kind,current=name(e['cur']))
        for e in observed['events']:
            if e['stage']=='answer':continue
            initial=len(set(adj[e['cur']])-set(e['current']['visited']))
            rem=str(e['remaining']) if e['remaining']<5 else '5+'
            keys=[('stage',e['stage']),('phase',e['phase'])]
            if e['stage']=='candidates':keys += [('candidate_remaining',rem),('candidate_initial',str(initial) if initial<5 else '5+'),('candidate_progress','first' if not e['current']['candidates'] else 'continuation')]
            for axis,key in keys:
                for label in ['all',str(c['label'])]:
                    cell=risks[(axis,key,label)];cell['n']+=1;cell['errors']+=not e['legal']
        first=detail(error) if error and error['stage']!='answer' else None
        row=dict(model=b['name'],index=ix,label=c['label'],first_error=first,answer_token_error=detail(error) if error and error['stage']=='answer' else None,completed_cot=bool(observed['records'] and observed['records'][-1]['action'] in ['FOUND','EXHAUST']),validator_valid=independent['valid'],validator_error=independent.get('error'),forced_stop=c.get('forced_stop',False),generation_limit_reached=c.get('generation_limit_reached',False),interrupted=c.get('cot_interrupted',False),trace_length=len(c['trace_tokens']))
        rows.append(row)
    assert not mismatches,mismatches[:5]
    slices=[]
    for label in ['all','0','1']:
        rr=[r for r in rows if label=='all' or str(r['label'])==label]
        errors=[r['first_error'] for r in rr if r['first_error']]
        cand=[e for e in errors if e['stage']=='candidates']
        slices.append(dict(label=label,queries=len(rr),first_errors=len(errors),no_cot_error=sum(not r['first_error'] for r in rr),completed_without_cot_error=sum(not r['first_error'] and r['completed_cot'] for r in rr),incomplete_without_cot_error=sum(not r['first_error'] and not r['completed_cot'] for r in rr),forced_stop=sum(r['forced_stop'] for r in rr),limit=sum(r['generation_limit_reached'] for r in rr),stage=dict(Counter(e['stage'] for e in errors)),phase=dict(Counter(e['phase'] for e in errors)),candidate_kind=dict(Counter(e['kind'] for e in cand)),candidate_remaining=dict(Counter(str(e['remaining']) for e in cand)),candidate_initial=dict(Counter(str(e['initial_candidates']) for e in cand)),candidate_first=sum(e['printed_candidates']==0 for e in cand),candidate_continuation=sum(e['printed_candidates']>0 for e in cand),candidate_initial_ge2=sum(e['initial_candidates']>=2 for e in cand),candidate_remaining_ge2=sum(e['remaining']>=2 for e in cand),candidate_remaining_eq1=sum(e['remaining']==1 for e in cand),candidate_remaining_eq0=sum(e['remaining']==0 for e in cand)))
    summary=dict(model=b,source=str(pp),source_sha256=hashlib.sha256(pp.read_bytes()).hexdigest(),slices=slices,risks=[dict(axis=a,key=k,label=y,**v) for (a,k,y),v in risks.items()])
    summaries.append(summary);allrows.extend(rows)
    checks.append(dict(model=b['name'],queries=len(rows),same_population=True,predictions_hash_matches_prior=True,checkpoint_binding_matches=True,valid_traces_have_no_token_errors=True,validator_valid=sum(r['validator_valid'] for r in rows)))
    print(json.dumps(dict(model=b['name'],**slices[0])),flush=True)
    (R/'summary.json').write_text(json.dumps(dict(scope='Frozen hard DFS-state 3/6/9/12-layer sweep final1M; original native test512 per model; CPU replay only, no new inference; first CoT semantic errors only, no final-answer evaluation',dataset=str(store.root),fingerprint=store.fingerprint,models=summaries),ensure_ascii=False))
with gzip.open(R/'per_query.json.gz','wt') as f:json.dump(allrows,f,ensure_ascii=False)
(R/'validation.json').write_text(json.dumps(dict(passed=True,models=8,queries_per_model=512,positive=256,negative=256,checks=checks),indent=2))
