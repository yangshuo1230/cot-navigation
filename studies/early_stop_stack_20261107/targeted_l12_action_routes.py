"""Test two explicitly requested L12 single-token attention routes."""
import hashlib
import json
from pathlib import Path

from candidate_mass_transfer import ROOT,R,a,audit,examine,phase,read,save,state,torch


def run():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    sources = {m['model']['name']:m for m in read(ROOT/'studies/depth_first_errors_20261106/summary.json')['models']}
    refs = read(R/'late_weight_expanded_refs.json')
    output = {}
    for binding in read(ROOT/'studies/depth_attention_20261104/models.json'):
        name = binding['name']
        if name not in ('L12_s0','L12_s1'):
            continue
        checkpoint = Path(binding['checkpoint'])
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==binding['sha256']
        src = sources[name]
        raw = Path(src['source']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==src['source_sha256']
        cached = {r['query_id']:r for r in map(json.loads,raw.splitlines())}
        cfg = a.load_config([checkpoint.parents[1]/'resolved_config.yaml'])
        tok = a.Tokenizer.from_config(cfg)
        bar = tok.id('|')
        store = a.ContextStore(ROOT/cfg.data.root)
        model = a.build_model(cfg.model,len(tok),tok.pad).eval().cuda()
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'])
        rows = []
        seen = set()
        for ref in refs[name]:
            if ref['case']['kind']!='candidate_early_end':
                continue
            for mode,entries in [('error',[ref['error']]),('control',ref['controls'][:1])]:
                for entry in entries:
                    ix,q = entry['index'],entry['q']
                    if (mode,ix,q) in seen:
                        continue
                    seen.add((mode,ix,q))
                    seq,p,adj = state(cached[ix],store,tok)
                    events = audit(seq,p,adj,tok)['events']
                    e = next(x for x in events if x['q']==q)
                    if phase(e)!='fresh_continue':
                        continue
                    before,_ = examine(model,seq,p,e,tok)
                    if (before['pred']!='|' if mode=='error' else not before['correct']):
                        continue
                    row = dict(mode=mode,index=ix,first_position=q,before=before)
                    if name=='L12_s0':
                        prev = e['history'][-1] if e['history'] else None
                        if not prev or prev['action']!='PUSH' or prev['argument']!=e['cur']:
                            rows.append(dict(row,status='no_matching_previous_push_argument'))
                            continue
                        keys = [k for k in range(prev['b']+1,prev['c']) if seq[k]==e['cur']]
                        if not keys:
                            rows.append(dict(row,status='no_matching_previous_candidate'))
                            continue
                        assert len(keys)==1
                        key = keys[0]
                        assert seq[key]==e['cur'] and key<q
                        route = 'previous_candidate_occurrence'
                        doses = (.25,.5,.75)
                    else:
                        key = e['current']['b']
                        assert key<q and seq[key]==bar
                        route = 'current_visited_end_bar'
                        doses = (-.25,-.5,-.75,-1)
                    base,mass,trials,_ = examine(model,seq,p,e,tok,[(route,11)],{route:[key]},doses,
                                                 redistribute=name=='L12_s0')
                    rows.append(dict(row,status='ok',route=route,receiver=e['q'],key=key,
                                     key_token=tok.name(seq[key]),mass=mass[route][-1],
                                     expected=[tok.name(t) for t in e['expected']],base=base,trials=trials))
        output[name] = rows
        print(name,len(rows),flush=True)
        del model
    save(output,R/'targeted_l12_action_routes.json')


if __name__=='__main__':
    run()
