"""Locate edge reading on clean positions, then redistribute normalized attention."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys

from candidate_stop_gate import ROOT, R, a, audit, phase, read, routes, save, state, torch
from late_weight_sweep_all import local_run

RELAY = '--relay' in sys.argv


def relay_groups(seq,p,e,weights,edge):
    """Find prior occurrences of the current node with earlier outgoing-edge reads."""
    q = e['q']
    direct = sorted(set(edge['outgoing_destination']+edge['outgoing_shift2']))
    history = [k for k in range(p,q) if seq[k]==e['cur']]
    earlier = torch.zeros(len(history),device=weights[0].device)
    source_layer = torch.zeros(len(history),device=weights[0].device,dtype=torch.long)
    result, links = [], []
    for i,w in enumerate(weights):
        # The historical value at layer i can only include attention from earlier layers.
        accepted = torch.where(earlier>=.10)[0].tolist()
        carriers = [history[j] for j in accepted]
        result.append(dict(direct=direct,relay=carriers,edge_information=sorted(set(direct+carriers))))
        links.append([dict(position=history[j],source_layer=int(source_layer[j])+1,
                           edge_read=float(earlier[j]),receiver_mass=float(w[0,0,q,history[j]]))
                      for j in accepted])
        if history and direct:
            mass = w[0,0,history][:,direct].sum(-1)
            source_layer = torch.where(mass>earlier,i,source_layer)
            earlier = torch.maximum(mass,earlier)
    return result, links


def groups(seq,p,e):
    q = e['q']
    outgoing = [k for k in range(2,p-4,3) if seq[k-1]==e['cur']]
    remaining = [k for k in outgoing if seq[k] in e['expected']]
    return {
        'graph': list(range(p-4)),
        'outgoing_destination': outgoing,
        'outgoing_shift2': [k+2 for k in outgoing],
        'remaining_destination': remaining,
        'remaining_shift2': [k+2 for k in remaining],
    }, {k:v for k,v in routes(e,seq,p).items()
        if k in ('visited_end_bar','history_same_node_PUSH','current_field_prefix')}


def tokens(z,e,tok):
    legal = e['expected']
    masked = z.clone()
    masked[legal] = -torch.inf
    bad = int(masked.argmax())
    best = max(legal,key=lambda t:float(z[t]))
    pred = int(z.argmax())
    return dict(pred=tok.name(pred),correct=pred in legal,legal=tok.name(best),
                illegal=tok.name(bad),legal_logit=float(z[best]),illegal_logit=float(z[bad]),
                margin=float(z[best]-z[bad]))


@torch.inference_mode()
def examine(model,seq,p,e,tok,chosen=None,fixed_keys=None,fractions=(-.75,-.5,-.25,.25,.5,.75),
            redistribute=True):
    q = e['q']
    inp = torch.tensor(seq[:q+1],device='cuda')[None]
    edge,other = groups(seq,p,e)
    cache = None
    xs,att,handles = {},{},[]
    if chosen:
        cache = model.new_cache(1,'cuda',torch.float32)
        cache.valid_length = q+1
        for i in {i for _,i in chosen}:
            def capture_input(_,args,i=i):
                xs[i] = args[0][:,q:q+1].clone()
            def capture_attention(_,args,out,i=i):
                att[i] = out[0][:,q:q+1].clone()
            b = model.blocks[i]
            handles += [b.register_forward_pre_hook(capture_input),b.attn.register_forward_hook(capture_attention)]
    try:
        args = dict(cache=cache,cache_mode='prefill') if cache is not None else {}
        z,weights = model(inp,return_attn=True,**args)
    finally:
        for h in handles:
            h.remove()
    z = z[0,q]
    base = tokens(z,e,tok)
    if fixed_keys is not None:
        layered, links = [fixed_keys]*len(weights),[]
    else:
        layered, links = relay_groups(seq,p,e,weights,edge) if RELAY else ([edge]*len(weights),[])
    mass = {name:[float(w[0,0,q,parts[name]].sum()) for w,parts in zip(weights,layered)]
            for name in layered[0]}
    if not chosen:
        return base,mass
    pos = torch.tensor([[q]],device='cuda')
    saved = [(k[:,:,q:q+1].clone(),v[:,:,q:q+1].clone()) for k,v in zip(cache.k,cache.v)]
    trials = []
    for group,i in chosen:
        keys = layered[i][group]
        if not keys:
            continue
        w = weights[i][0,0,q,:q+1]
        v = cache.v[i][0,0,:q+1]
        b = model.blocks[i]
        x = xs[i]+att[i]
        def replay(change):
            h = local_run(model,i,x+change,pos,cache)
            for j,(k0,v0) in enumerate(saved):
                cache.k[j][:,:,q:q+1].copy_(k0)
                cache.v[j][:,:,q:q+1].copy_(v0)
            return h
        assert float((replay(0)-z).abs().max())<.005
        if fixed_keys is not None:
            donors = dict(other=list(range(q+1)))
        elif RELAY:
            donors = dict(other=list(set(range(q+1))-set(layered[i]['edge_information'])))
        else:
            donors = dict(non_graph=list(range(p-4,q+1)),**other)
        group_mass = float(w[keys].sum())
        if not redistribute:
            assert all(-1 <= fraction <= 0 for fraction in fractions)
            contribution = torch.nn.functional.linear((w[keys,None]*v[keys]).sum(0),
                                                       b.attn.proj.weight)[None,None]
            for fraction in fractions:
                trials.append(dict(layer=i+1,edge=group,other=None,fraction=fraction,
                                   mass_delta=fraction*group_mass,edge_mass=group_mass,
                                   **tokens(replay(fraction*contribution),e,tok)))
            continue
        if group_mass<1e-9:
            continue
        for name,complement in donors.items():
            complement = sorted(set(complement)-set(keys))
            if not complement:
                continue
            other_mass = float(w[complement].sum())
            if other_mass<1e-9:
                continue
            # Transfer normalized mass using the original weighted mean value of each group.
            direction = (w[keys,None]*v[keys]).sum(0)/group_mass
            direction -= (w[complement,None]*v[complement]).sum(0)/other_mass
            direction = torch.nn.functional.linear(direction,b.attn.proj.weight)[None,None]
            for fraction in fractions:
                delta = fraction*(group_mass if fraction<0 else other_mass)
                trials.append(dict(layer=i+1,edge=group,other=name,fraction=fraction,
                                   mass_delta=delta,edge_mass=group_mass,other_mass=other_mass,
                                   **tokens(replay(direction*delta),e,tok)))
    return base,mass,trials,links


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    refs = read(R/'late_weight_expanded_refs.json')
    source_map = {m['model']['name']:m for m in read(ROOT/'studies/depth_first_errors_20261106/summary.json')['models']}
    output = {}
    for binding in read(ROOT/'studies/depth_attention_20261104/models.json'):
        name = binding['name']
        checkpoint = Path(binding['checkpoint'])
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==binding['sha256']
        src = source_map[name]
        raw = Path(src['source']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==src['source_sha256']
        cached = {r['query_id']:r for r in map(json.loads,raw.splitlines())}
        cfg = a.load_config([checkpoint.parents[1]/'resolved_config.yaml'])
        tok = a.Tokenizer.from_config(cfg)
        store = a.ContextStore(ROOT/cfg.data.root)
        model = a.build_model(cfg.model,len(tok),tok.pad).eval().cuda()
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'])
        locations = {}
        for ref in refs[name]:
            if ref['case']['kind']!='candidate_early_end':
                continue
            for mode,entries in [('error',[ref['error']]),('continue',ref['controls'][:2])]:
                for entry in entries:
                    ix,q = entry['index'],entry['q']
                    seq,p,adj = state(cached[ix],store,tok)
                    ev = audit(seq,p,adj,tok)['events']
                    event = next(e for e in ev if e['q']==q)
                    locations[mode,ix,q] = seq,p,event
                    if mode=='continue':
                        ends = [e for e in ev if e['stage']=='candidates' and e['legal']
                                and not e['remaining'] and adj[e['cur']]]
                        if ends:
                            end = min(ends,key=lambda e:(phase(e)!=phase(event),abs(e['q']-q)))
                            locations['end',ix,end['q']] = seq,p,end
        # Split independent query IDs before choosing layers. Locator queries are not intervened on.
        queries = sorted({ix for mode,ix,_ in locations if mode=='continue'})
        locator = set(queries[::2])
        profile = defaultdict(list)
        for (mode,ix,q),(seq,p,event) in locations.items():
            if mode=='continue' and ix in locator:
                base,mass = examine(model,seq,p,event,tok)
                if base['correct']:
                    for group,values in mass.items():
                        profile[group].append(values)
        profile = {k:torch.tensor(v).mean(0).tolist() for k,v in profile.items()}
        assert profile
        readouts = [(g,max(range(len(model.blocks)),key=values.__getitem__)) for g,values in profile.items()]
        rows = []
        for (mode,ix,q),(seq,p,event) in locations.items():
            if mode!='error' and ix in locator:
                continue
            base,mass,trial,links = examine(model,seq,p,event,tok,readouts)
            rows.append(dict(mode=mode,index=ix,q=q,phase=phase(event),progress=event['field_progress'],
                             remaining=event['remaining'],base=base,mass=mass,trials=trial,relay_links=links))
        output[name] = dict(profile=profile,locator_queries=sorted(locator),
                            selected={g:i+1 for g,i in readouts},rows=rows)
        save(output,R/('candidate_relay_transfer_results.json' if RELAY else 'candidate_mass_transfer_results.json'))
        print(name,output[name]['selected'],len(rows),flush=True)
        del model
    print('COMPLETE',len(output),flush=True)


if __name__=='__main__':
    main()
