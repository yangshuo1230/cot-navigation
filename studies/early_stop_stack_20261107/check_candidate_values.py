"""Compare value geometry at the candidate and delimiter routes."""
import json
from pathlib import Path

from candidate_mass_transfer import ROOT, R, a, audit, groups, read, save, state, torch


def norm(x):
    return float(x.norm())


def cosine(x,y):
    return float(torch.nn.functional.cosine_similarity(x,y,dim=0))


@torch.inference_mode()
def measure(model,seq,p,e,tok,keys_by_route):
    q = e['q']
    bar = tok.id('|')
    inp = torch.tensor(seq[:q+1],device='cuda')[None]
    cache = model.new_cache(1,'cuda',torch.float32)
    cache.valid_length = q+1
    z,weights = model(inp,cache=cache,cache_mode='prefill',return_attn=True)
    pred = int(z[0,q].argmax())
    candidate = max(e['expected'],key=lambda t:float(z[0,q,t]))
    direction = model.lm_head.weight[candidate]-model.lm_head.weight[bar]
    rows = []
    for l in (8,9,10,11):
        w = weights[l][0,0,q]
        values = cache.v[l][0,0,:q+1]
        out = model.blocks[l].attn.proj.weight
        result, vectors = {},{}
        for name,keys in keys_by_route.items():
            if not keys:
                continue
            mass = w[keys].sum()
            if float(mass)<=0:
                continue
            normalized = (w[keys]/mass) @ values[keys]
            projected = out @ normalized
            vectors[name] = normalized,projected
            result[name] = dict(keys=keys,mass=float(mass),value_norm=norm(normalized),
                                median_token_value_norm=float(values[keys].norm(dim=1).median()),
                                output_norm=norm(projected),contribution_norm=norm(projected*mass),
                                cosine_candidate_minus_bar=cosine(projected,direction))
        bar_v,bar_out = vectors['visited_bar']
        for name,(value,projected) in vectors.items():
            result[name]['cosine_to_bar_value'] = cosine(value,bar_v)
            result[name]['cosine_to_bar_output'] = cosine(projected,bar_out)
        rows.append(dict(layer=l+1,routes=result))
    return dict(pred=tok.name(pred),correct=pred in e['expected'],
                candidate=tok.name(candidate),layers=rows)


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    targets = read(R/'targeted_l12_action_routes.json')
    sources = {m['model']['name']:m for m in read(ROOT/'studies/depth_first_errors_20261106/summary.json')['models']}
    result = {}
    for binding in read(ROOT/'studies/depth_attention_20261104/models.json'):
        name = binding['name']
        if name not in targets:
            continue
        cp = Path(binding['checkpoint'])
        cfg = a.load_config([cp.parents[1]/'resolved_config.yaml'])
        tok = a.Tokenizer.from_config(cfg)
        store = a.ContextStore(ROOT/cfg.data.root)
        model = a.build_model(cfg.model,len(tok),tok.pad).eval().cuda()
        model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model'])
        cached = {r['query_id']:r for r in map(json.loads,Path(sources[name]['source']).read_text().splitlines())}
        rows = []
        for case in targets[name]:
            if case['status']!='ok':
                continue
            ix,q = case['index'],case['first_position']
            seq,p,adj = state(cached[ix],store,tok)
            e = next(x for x in audit(seq,p,adj,tok)['events'] if x['q']==q)
            edge,_ = groups(seq,p,e)
            prev = e['history'][-1] if e['history'] else None
            previous_candidates = [k for k in range(prev['b']+1,prev['c']) if seq[k]==e['cur']] if prev else []
            previous_push = [prev['c']+2] if prev and prev['action']=='PUSH' and prev['argument']==e['cur'] else []
            keys = dict(visited_bar=[e['current']['b']],stack_bar=[e['current']['a']],
                        previous_candidate=previous_candidates,previous_push=previous_push,
                        remaining_edge=edge['remaining_destination'],remaining_edge_shift2=edge['remaining_shift2'])
            value = measure(model,seq,p,e,tok,keys)
            assert value['pred']==case['before']['pred']
            rows.append(dict(index=ix,q=q,mode=case['mode'],**value))
        result[name] = rows
        print(name,len(rows),flush=True)
        del model
    save(result,R/'candidate_value_geometry.json')


if __name__=='__main__':
    main()
