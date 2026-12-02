"""Run matched candidate boundary probes and single-position route interventions."""
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from export_depth_tracks import ROOT, R, a, oracle, read, torch, np
from late_weight_sweep_all import local_run, save
from recheck_weights import state
from run import routes


def phase(e):
    if e['sub'] == 'revisit':
        return 'revisit'
    return 'fresh_continue' if e['field_progress'] else 'fresh_init'


def audit(seq, p, adj, tok):
    return oracle(seq, p, adj, seq[p-3], seq[p-2], tok)


def snapshot(z, bar, nodes):
    logits = z[nodes]
    return dict(pred=int(z.argmax()), bar=float(z[bar]), node=float(logits.max()),
                node_id=nodes[int(logits.argmax())], node_logits=logits.tolist(),
                margin=float(logits.max()-z[bar]))


@torch.inference_mode()
def intervene(model, seq, p, e, tok, nodes):
    q = e['q']
    bar = tok.id('|')
    inp = torch.tensor(seq[:q+1], device='cuda')[None]
    pos = torch.tensor([[q]], device='cuda')
    cache = model.new_cache(1, 'cuda', torch.float32)
    cache.valid_length = q+1
    residual, attention, hooks = {}, {}, []
    layers = range(len(model.blocks))
    for i in layers:
        def capture_input(_, args, i=i):
            residual[i] = args[0][:, q:q+1].clone()
        def capture_attention(_, args, out, i=i):
            attention[i] = out[0][:, q:q+1].clone()
        block = model.blocks[i]
        hooks += [block.register_forward_pre_hook(capture_input), block.attn.register_forward_hook(capture_attention)]
    try:
        z, weights = model(inp, cache=cache, cache_mode='prefill', return_attn=True)
    finally:
        for hook in hooks:
            hook.remove()
    z = z[0, q]
    base = snapshot(z, bar, nodes)
    sources = routes(e, seq, p)
    sources['graph_remaining_shift2'] = [k+2 for k in range(2,p-4,3)
                                         if seq[k-1]==e['cur'] and seq[k] in nodes and k+2<=q]
    names = ['graph_remaining_shift2','visited_end_bar','history_same_node_PUSH','history_same_node_candidates']
    # Separate interventions even if two diagnostic routes overlap.
    saved = [(k[:,:,q:q+1].clone(), v[:,:,q:q+1].clone()) for k,v in zip(cache.k,cache.v)]
    edits = []
    rng = torch.Generator(device='cuda').manual_seed(81+q)
    for i in layers:
        w = weights[i][0,0,q,:q+1]
        v = cache.v[i][0,0,:q+1]
        block = model.blocks[i]
        original = residual[i]+attention[i]
        def replay(delta):
            out = local_run(model,i,original+delta,pos,cache)
            for j,(k0,v0) in enumerate(saved):
                cache.k[j][:,:,q:q+1].copy_(k0)
                cache.v[j][:,:,q:q+1].copy_(v0)
            return out
        assert float((replay(0)-z).abs().max())<.005
        for name in names:
            keys = sources[name]
            if not keys:
                continue
            value = (w[keys,None]*v[keys]).sum(0)
            delta = torch.nn.functional.linear(value,block.attn.proj.weight)[None,None]
            for operation,change in [('delete',-delta),('boost',delta)]:
                edits.append(dict(layer=i+1,route=name,operation=operation,
                                  mass=float(w[keys].sum()),**snapshot(replay(change),bar,nodes)))
            for trial in range(4):
                random_direction = torch.randn(delta.shape,device='cuda',generator=rng)
                change = random_direction * (delta.norm()/random_direction.norm())
                edits.append(dict(layer=i+1,route=name,operation='random',trial=trial,
                                  **snapshot(replay(change),bar,nodes)))
    return base, edits


def counterfactual(seq,p,adj,e,tok):
    """Redirect the sole remaining edge to an already visited node, preserving positions."""
    if e['remaining']!=1 or e['sub']=='revisit':
        return None
    cur = e['cur']
    target = e['expected'][0]
    edge = next(k for k in range(2,p-4,3) if seq[k-1]==cur and seq[k]==target)
    for node in reversed(e['current']['visited']):
        if node==cur or node in adj[cur]:
            continue
        todo = [node]
        seen = set()
        while todo:
            v = todo.pop()
            if v not in seen:
                seen.add(v)
                todo.extend(adj[v])
        if cur in seen:
            continue
        edited = seq[:e['q']+1]+[tok.id('|')]
        edited[edge] = node
        graph = dict(adj)
        graph[cur] = [node if v==target else v for v in adj[cur]]
        event = audit(edited,p,graph,tok)['events'][-1]
        if (event['q']==e['q'] and event['legal'] and event['stage']=='candidates'
                and event['cur']==cur and event['remaining']==0):
            return edited, edge, node
    return None


@torch.inference_mode()
def features(model, seq, events):
    positions = [e['q'] for e in events]
    hs = []
    def grab(_, __, out):
        hs.append(out[0][0,positions].float().cpu().numpy())
    hooks = [block.register_forward_hook(grab) for block in model.blocks]
    try:
        z = model(torch.tensor(seq[:max(positions)+1], device='cuda')[None])
    finally:
        for hook in hooks:
            hook.remove()
    return np.stack(hs,axis=1),z[0,positions]


def fit_probe(train, test, errors, tok):
    """Fit ridge on legal training queries and score separate held-out queries."""
    def unpack(rows):
        x = np.stack([r[0] for r in rows])
        y = np.zeros((len(rows),1+tok.n_node_tokens),np.float32)
        for i,(_,e,_) in enumerate(rows):
            y[i,0] = e['remaining']>0
            if e['remaining']:
                y[i,1+np.array(e['expected'])-tok.node_lo] = 1
        return x,y
    x,y = unpack(train)
    u,v = unpack(test)
    er,ey = unpack(errors)
    report = []
    for l in range(x.shape[1]):
        mu,sd = x[:,l].mean(0),x[:,l].std(0).clip(1e-5)
        f = (x[:,l]-mu)/sd
        coef = np.linalg.solve(f.T@f+10*np.eye(f.shape[-1]),f.T@(y-y.mean(0)))
        def predict(h):
            return ((h[:,l]-mu)/sd)@coef+y.mean(0)
        score,err = predict(u),predict(er)
        pos,neg = score[v[:,0]==1,0],score[v[:,0]==0,0]
        auc = float(((pos[:,None]>neg).mean()+.5*(pos[:,None]==neg).mean()))
        def ranks(values, rows):
            by_phase = defaultdict(list)
            for scores,(_,e,adj) in zip(values,rows):
                if not e['remaining']:
                    continue
                outgoing = adj[e['cur']]
                if len(outgoing)<=len(e['expected']):
                    continue
                pred = max(outgoing,key=lambda token:scores[1+token-tok.node_lo])
                by_phase[phase(e)].append(pred in e['expected'])
            return {k:dict(n=len(v),top1=float(np.mean(v))) for k,v in by_phase.items()}
        report.append(dict(layer=l+1,auc=auc,normal_node=ranks(score,test),error_node=ranks(err,errors),
                           normal_stop_score=float(neg.mean()),normal_continue_score=float(pos.mean()),
                           error_score={kind:float(np.mean([p[0] for p,(_,e,_) in zip(err,errors) if phase(e)==kind]))
                                        for kind in {phase(e) for _,e,_ in errors}}))
    return report


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    refs = read(R/'late_weight_expanded_refs.json')
    sources = {m['model']['name']:m for m in read(ROOT/'studies/depth_first_errors_20261106/summary.json')['models']}
    result = {}
    for binding in read(ROOT/'studies/depth_attention_20261104/models.json'):
        name = binding['name']
        cp = Path(binding['checkpoint'])
        source = sources[name]
        raw = Path(source['source']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==source['source_sha256']
        assert hashlib.sha256(cp.read_bytes()).hexdigest()==binding['sha256']
        cached = {c['query_id']:c for c in map(json.loads,raw.splitlines())}
        cfg = a.load_config([cp.parents[1]/'resolved_config.yaml'])
        tok = a.Tokenizer.from_config(cfg)
        store = a.ContextStore(ROOT/cfg.data.root)
        model = a.build_model(cfg.model,len(tok),tok.pad).eval().cuda()
        model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model'])
        selected = [r for r in refs[name] if r['case']['kind']=='candidate_early_end']
        heldout = {v['index'] for r in selected for v in [r['error'],*r['controls']]}
        rng = random.Random(11109)
        train,test,errors,rows,pairs = [],[],[],[],[]
        for ix in sorted(set(rng.sample(sorted(set(cached)-heldout),128)) | heldout):
            seq,p,adj = state(cached[ix],store,tok)
            events = audit(seq,p,adj,tok)['events']
            valid = [e for e in events if e['stage']=='candidates' and e['legal']]
            sampled = []
            for remaining in (False,True):
                pool = [e for e in valid if bool(e['remaining'])==remaining]
                sampled.extend(rng.sample(pool,min(len(pool),4)))
            if sampled:
                hidden,_ = features(model,seq,sampled)
                (test if ix in heldout else train).extend(zip(hidden,sampled,[adj]*len(sampled)))
        for ref in selected:
            for mode,entry in [('error',ref['error']),('continue',ref['controls'][0])]:
                ix,q = entry['index'],entry['q']
                seq,p,adj = state(cached[ix],store,tok)
                events = audit(seq[:q+2],p,adj,tok)['events']
                e = events[-1]
                assert e['q']==q and e['stage']=='candidates' and e['remaining']>0
                h,_ = features(model,seq,[e])
                base,edits = intervene(model,seq,p,e,tok,e['expected'])
                if mode=='error' and base['pred']==tok.id('|'):
                    errors.append((h[0],e,adj))
                rows.append(dict(mode=mode,index=ix,q=q,phase=phase(e),remaining=e['remaining'],
                                 printed=e['field_progress'],expected=e['expected'],base=base,edits=edits))
                ends = [x for x in audit(seq,p,adj,tok)['events'] if x['stage']=='candidates' and
                        x['legal'] and not x['remaining'] and phase(x)==phase(e) and adj[x['cur']]]
                if mode=='continue' and ends:
                    stop = min(ends,key=lambda x:(abs(x['field_progress']-e['field_progress']),abs(x['q']-q)))
                    nodes = sorted(adj[stop['cur']])
                    normal,changes = intervene(model,seq,p,stop,tok,nodes)
                    rows.append(dict(mode='end',index=ix,q=stop['q'],phase=phase(stop),remaining=0,
                                     printed=stop['field_progress'],expected=nodes,base=normal,edits=changes))
                edit = counterfactual(seq,p,adj,e,tok)
                if edit:
                    edited,edge,node = edit
                    _,z = features(model,edited,[e])
                    pairs.append(dict(index=ix,q=q,mode=mode,phase=phase(e),edge=edge,replaced=e['expected'][0],
                                      replacement=node,before=base,after=snapshot(z[0],tok.id('|'),e['expected'])))
        result[name] = dict(bar=tok.id('|'),checkpoint=str(cp),probe_train=len(train),probe_test=len(test),
                            probes=fit_probe(train,test,errors,tok),rows=rows,counterfactuals=pairs)
        save(result,R/'candidate_stop_gate_results.json')
        print(name,len(rows),len(errors),len(pairs),flush=True)
        del model
    print('COMPLETE',len(result),flush=True)


if __name__=='__main__':
    main()
