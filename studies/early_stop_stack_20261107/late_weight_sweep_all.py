"""Run late-layer weight perturbations on the frozen sweep gallery."""
import hashlib
import json
from pathlib import Path

from export_depth_tracks import ROOT, R, a, oracle, read, torch
from recheck_weights import state

OUTPUT = R / 'late_weight_sweep_all.json'


def perturbations(w, layer):
    logits = w.clamp_min(1e-35).log()
    rng = torch.Generator(device=w.device).manual_seed(12000 + layer)
    noise = torch.randn((24, w.shape[-1]), device=w.device, generator=rng)
    yield 'sham', 0, 0, w
    for scale in [.1, .3, 1.]:
        for j, n in enumerate(noise):
            yield 'noise', scale, j, (logits + scale*n).softmax(-1)
    for temperature in [.8, .5, .25, 1.25, 2.]:
        yield 'temperature', temperature, 0, (logits/temperature).softmax(-1)


def local_run(model, layer, x, pos, cache):
    b = model.blocks[layer]
    x = x + b.ffn(b.norm2(x))
    for k in range(layer+1, len(model.blocks)):
        x, _ = model.blocks[k](x, pos, cache=cache, cache_mode='decode', layer_idx=k, return_attn=True)
    return model.lm_head(model.final_norm(x))[0, 0]


def full_run(model, layer, inp, q, replacement):
    def patch(module, args, out):
        result = out[0].clone()
        result[:, q:q+1] = replacement
        return result, out[1]

    handle = model.blocks[layer].attn.register_forward_hook(patch)
    try:
        out, _ = model(inp, return_attn=True)
        return out[0, q]
    finally:
        handle.remove()


@torch.inference_mode()
def sweep(model, seq, event, wrong, precision, control):
    q = event['q']
    legal = event['expected']
    bf16 = precision == 'bf16'
    # Preserve the explicit replay shape used for sensitive BF16 cases.
    end = q+2 if bf16 else q+1
    inp = torch.tensor(seq[:end], device='cuda')[None]
    pos = torch.tensor([[q]], device='cuda')
    cache = model.new_cache(1, 'cuda', torch.bfloat16 if bf16 else torch.float32)
    cache.valid_length = end
    layers = range(len(model.blocks)-3, len(model.blocks))
    residual, attention, handles = {}, {}, []
    for i in layers:
        b = model.blocks[i]
        def capture_input(module, args, i=i):
            residual[i] = args[0][:, q:q+1].clone()
        def capture_attention(module, args, out, i=i):
            attention[i] = out[0][:, q:q+1].clone()
        handles.extend([b.register_forward_pre_hook(capture_input), b.attn.register_forward_hook(capture_attention)])
    try:
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
            z, weights = model(inp, cache=cache, cache_mode='prefill', return_attn=True)
    finally:
        for handle in handles:
            handle.remove()
    baseline = z[0, q].float()
    prediction = int(baseline.argmax())
    result = dict(base=prediction, base_margin=float(baseline[legal].max()-baseline[wrong]), precision=precision)
    if (prediction not in legal if control else prediction != event['actual']):
        return dict(result, status='baseline_mismatch', trials=[])
    w_by_layer = {i: weights[i][0, :, q, :q+1].float().clone() for i in layers}
    values = {i: cache.v[i][0, 0, :q+1].float().clone() for i in layers}
    del weights, z
    trials = []
    for i in layers:
        w = w_by_layer[i]
        assert w.shape == (1, q+1)
        w = w / w.sum()
        V = values[i]
        b = model.blocks[i]
        for kind, size, j, new in perturbations(w, i):
            delta = torch.nn.functional.linear((new-w) @ V, b.attn.proj.weight.float())[None]
            edited = (attention[i].float()+delta).to(attention[i].dtype)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
                z = full_run(model, i, inp, q, edited) if bf16 else local_run(
                    model, i, residual[i]+edited, pos, cache)
            z = z.float()
            pred = int(z.argmax())
            if kind == 'sham':
                assert pred==prediction and float((z-baseline).abs().max())<(.001 if bf16 else .005)
            trials.append(dict(layer=i+1, kind=kind, size=size, trial=j, pred=pred, correct=pred in legal,
                               tv=float((new-w).abs().sum()/2), margin=float(z[legal].max()-z[wrong])))
    return dict(result, status='ok', trials=trials)


def save(out, output):
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(out, ensure_ascii=False), encoding='utf8')
    tmp.replace(output)


def main(refs_path=R / "weight_recheck.json", output=OUTPUT):
    torch.set_num_threads(2)
    studies = ROOT / 'studies'
    refs = read(refs_path)
    previous = read(studies/'depth_first_errors_20261106/summary.json')
    sources = {m['model']['name']: m for m in previous['models']}
    out = read(output) if output.exists() else []
    completed = {(row['model'], row['case']) for row in out}
    for binding in read(studies/'depth_attention_20261104/models.json'):
        name = binding['name']
        pending = [r for r in refs[name] if (name, r['case']['index']) not in completed]
        if not pending:
            continue
        cp = Path(binding['checkpoint'])
        assert hashlib.sha256(cp.read_bytes()).hexdigest()==binding['sha256']
        source = sources[name]
        raw = Path(source['source']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==source['source_sha256']
        cached = {c['query_id']: c for c in map(json.loads, raw.splitlines())}
        cfg = a.load_config([cp.parents[1]/'resolved_config.yaml'])
        tok = a.Tokenizer.from_config(cfg)
        store = a.ContextStore(ROOT/cfg.data.root)
        model = a.build_model(cfg.model,len(tok),tok.pad).eval().cuda()
        model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model'])
        for r in pending:
            case = r['case']
            print('START', name, case['index'], case['q'], case['stage'], flush=True)
            rows = []
            wrong = case['actual_id'] if 'actual_id' in case else tok.id(r['error']['native'])
            for i, row in enumerate([r['error']]+r['controls'][:2]):
                ix, q = row['index'], row['q']
                seq, P, adj = state(cached[ix],store,tok)
                e = oracle(seq[:q+2],P,adj,seq[P-3],seq[P-2],tok)['events'][-1]
                assert e['q']==q and e['legal']==(i>0)
                if i==0:
                    assert e['actual']==wrong
                precision = row['precision']
                d = sweep(model,seq,e,wrong,precision,i>0)
                if i==0 and d['status']=='baseline_mismatch':
                    other = 'bf16' if precision=='fp32' else 'fp32'
                    alternative = sweep(model,seq,e,wrong,other,False)
                    if alternative['status']=='ok':
                        d = alternative
                rows.append(dict(index=ix, q=q, control=i>0, expected=e['expected'], native=e['actual'],
                                 match=row.get('match'), **d))
            out.append(dict(model=name, case=case['index'], stage=case['stage'], native=case['native'], label=case.get('label'), kind=case.get('kind'), rows=rows))
            save(out, output)
            print('SAVED',len(out), name,case['index'],[row['status'] for row in rows],flush=True)
    assert len(out)==sum(map(len,refs.values()))
    print('COMPLETE',len(out),flush=True)


if __name__=='__main__':
    main()
