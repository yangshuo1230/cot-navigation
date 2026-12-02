"""Compare displayed native errors with legal natural prefixes on the same checkpoint."""
from export_depth_tracks import ROOT, R, a, oracle, read, torch, np
import hashlib
import json


def state(c, store, tok):
    ix = c['query_id']
    nn = store.node_vocab_ids(ix, tok)
    adj = {nn[u]: [nn[v] for v in vs] for u, vs in enumerate(store.adj(ix))}
    prompt = c['prompt_tokens']
    return prompt + c['trace_tokens'], len(prompt), adj


def distance(e, x, seq, ref, same_label, stop):
    return (
        e['phase'] != x['phase'], e['sub'] != x['sub'],
        e['remaining'] != x['remaining'], e['field_progress'] != x['field_progress'],
        (abs(e['q'] - x['q']) > 128) if stop else False,
        abs(e['remaining'] - x['remaining']), abs(e['field_progress'] - x['field_progress']),
        not same_label, abs(e['depth'] - x['depth']), seq[x['q']] != ref,
        abs(e['q'] - x['q']), abs(e['visited_size'] - x['visited_size']),
    )


def describe(model, c, seq, P, e, tok, precision):
    q = e['q']
    r = e['current']
    hist = e['history']
    expected = set(e['expected'])
    bar = tok.id('|')
    edges = [p for p in range(2, P-4, 3) if seq[p-1] == e['cur']]
    emitted = set(r['candidates'])
    visited = set(r['visited'])
    previous = hist[-1] if hist else None
    same_pushes = [h for h in hist if h['stack'][-1] == e['cur'] and h['action'] == 'PUSH']
    groups = dict(
        graph=list(range(P-4)),
        current_prefix=list(range(r['start'] if e['stage']=='stack' else r['b']+1, q+1)),
        visited_bar=[r['b']],
        expected_name=[p for p in range(q+1) if seq[p] in expected and seq[p] != bar],
        outgoing_raw=edges,
        outgoing_shift2=[p+2 for p in edges],
        remaining_shift2=[p+2 for p in edges if seq[p] in expected],
        emitted_shift2=[p+2 for p in edges if seq[p] in emitted],
        visited_shift2=[p+2 for p in edges if seq[p] in visited],
        same_push=[h['c']+1 for h in same_pushes],
        prev_stack=list(range(previous['start'], previous['a'])) if previous else [],
        prev_stack_expected=[p for p in range(previous['start'], previous['a']) if seq[p] in expected] if previous else [],
        prev_arg=[previous['c']+2] if previous and previous['action']=='PUSH' else [],
        parent_carrier=[h['a']+1 for h in hist if len(h['stack'])>=2 and h['stack'][-2] in expected],
        semicolon=[r['start']-1],
        bars=[p for p in range(P,q+1) if seq[p]==bar],
    )
    # Disjoint semantic categories for comparing the visible routing pattern.
    categories = dict(graph=list(range(P-4)), prompt=list(range(P-4,P)), current=list(range(r['start'], q+1)))
    for i,h in enumerate(hist):
        tag = 'prev' if i==len(hist)-1 else 'older'
        for field, lo, hi in [('stack',h['start'],h['a']), ('visited',h['a']+1,h['b']),
                              ('candidate',h['b']+1,h['c']), ('action',h['c']+1,h['end']-1)]:
            categories.setdefault(f'{tag}_{field}',[]).extend(range(lo,hi))
    assigned = {p for keys in categories.values() for p in keys}
    categories['history_syntax'] = [p for p in range(q+1) if p not in assigned]
    kind = {p:k for k,keys in categories.items() for p in keys}
    assert len(kind)==sum(map(len,categories.values()))==q+1
    inp = torch.tensor(seq[:q+2],device='cuda')[None]
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16,enabled=precision=='bf16'):
        logits, weights = model(inp, return_attn=True)
    pred = int(logits[0,q].argmax())
    W = np.stack([w[0,0,q,:q+1].float().cpu().numpy() for w in weights])
    def mass(keys):
        return W[:, [p for p in keys if 0<=p<=q]].sum(axis=1).tolist()
    return dict(index=c['query_id'], q=q, label=c['label'], record=e['record'], phase=e['phase'], sub=e['sub'],
                depth=e['depth'], progress=e['field_progress'], remaining=e['remaining'],
                native=tok.name(e['actual']), replay=tok.name(pred), reproduces=pred==e['actual'],
                replay_legal=pred in expected,
                groups={k:mass(v) for k,v in groups.items()},
                categories={k:mass(v) for k,v in categories.items()},
                top=[kind[int(w.argmax())] for w in W], precision=precision)


def run(binding, source, entries):
    cp = binding['checkpoint']
    from pathlib import Path
    cp = Path(cp)
    assert hashlib.sha256(cp.read_bytes()).hexdigest()==binding['sha256']
    cfg = a.load_config([cp.parents[1]/'resolved_config.yaml'])
    tok = a.Tokenizer.from_config(cfg)
    store = a.ContextStore(ROOT/cfg.data.root)
    raw = Path(source['source']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==source['source_sha256']
    records = {c['query_id']:c for c in map(json.loads,raw.splitlines())}
    targets = []
    for t in entries:
        c = records[t['index']]
        seq,P,adj = state(c,store,tok)
        e = oracle(seq[:t['q']+2],P,adj,seq[P-3],seq[P-2],tok)['first_error']
        assert e['q']==t['q']
        targets.append((t,e,c,seq,P))
    # Keep one best position per control query. Match phase, transition,
    # remaining count and position within the field before other features.
    pools = [[] for _ in entries]
    stages = {e['stage'] for _,e,*_ in targets}
    for ix,c in records.items():
        seq,P,adj = state(c,store,tok)
        legal = [e for e in oracle(seq,P,adj,seq[P-3],seq[P-2],tok)['events']
                 if e['legal'] and e['stage'] in stages]
        for pool,(t,e,target,err_seq,_) in zip(pools,targets):
            if ix==target['query_id']:
                continue
            eligible = [x for x in legal if x['stage']==e['stage'] and
                        (x['remaining']>0)==(e['remaining']>0)]
            if not eligible:
                continue
            score = lambda x:distance(e,x,seq,err_seq[e['q']],c['label']==target['label'],t['native']=='<STOP>')
            x = min(eligible,key=score)
            pool.append((score(x),ix,x['q']))
    model = a.build_model(cfg.model,len(tok),tok.pad).eval().cuda()
    model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model'])
    out = []
    for pool,(t,e,c,seq,P) in zip(pools,targets):
        error=describe(model,c,seq,P,e,tok,t['precision'])
        controls=[]
        # Skip controls whose legal output is not preserved in explicit replay.
        for score,ix,q in sorted(pool)[:16]:
            cc=records[ix]
            ss,PP,adj=state(cc,store,tok)
            event=oracle(ss[:q+2],PP,adj,ss[PP-3],ss[PP-2],tok)['events'][-1]
            assert event['q']==q and event['legal']
            d=describe(model,cc,ss,PP,event,tok,t['precision'])
            if d['replay_legal']:
                controls.append(dict(d,match=score))
            if len(controls)==4:
                break
        out.append(dict(case=t,error=error,controls=controls))
        print(binding['name'],t['index'],len(controls),error['reproduces'],[x['match'][:5] for x in controls],flush=True)
    return out


if __name__=='__main__':
    torch.set_num_threads(2)
    studies=ROOT/'studies'
    sources={m['model']['name']:m for m in read(studies/'depth_first_errors_20261106/summary.json')['models']}
    entries=read(R/'depth_tracks.json')
    selection=read(R/'selection.json')
    diag=read(R/'diagnostics.json')
    entries['L12_s1']=[]
    for c in selection['cases']:
        e=c['first_error']
        d=next(x for x in diag if x['index']==c['index'] and x['q']==e['q'])
        entries['L12_s1'].append(dict(index=c['index'],q=e['q'],stage=e['stage'],
                                     native=d['native_prediction'],precision='bf16' if c['index']==50764 else 'fp32'))
    results={}
    for binding in read(studies/'depth_attention_20261104/models.json'):
        m=binding['name']
        results[m]=run(binding,sources[m],entries[m])
        (R/'weight_recheck.json').write_text(json.dumps(results,ensure_ascii=False),encoding='utf8')
