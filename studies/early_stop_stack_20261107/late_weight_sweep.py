"""Perturb only the last three attention rows, keeping layer-local V fixed."""
from export_depth_tracks import ROOT, R, a, read, torch
from recheck_weights import state
from pathlib import Path
import json


@torch.inference_mode()
def sweep(model, seq, q, expected, wrong):
    pos = torch.tensor([[q]], device='cuda')
    inp = torch.tensor(seq[:q+1],device='cuda')[None]
    cache = model.new_cache(1,'cuda',torch.float32)
    cache.valid_length = q+1
    layers = list(range(len(model.blocks)-3,len(model.blocks)))
    residual, outputs, hooks = {}, {}, []
    for i in layers:
        b=model.blocks[i]
        def save_input(m,args,i=i):
            residual[i]=args[0][:,-1:].clone()
        def save_output(m,args,out,i=i):
            outputs[i]=out[0][:,-1:].clone()
        hooks.extend([b.register_forward_pre_hook(save_input), b.attn.register_forward_hook(save_output)])
    baseline, weights = model(inp,cache=cache,cache_mode='prefill',return_attn=True)
    for h in hooks:
        h.remove()
    baseline=baseline[0,-1]
    cases=[]
    for i in layers:
        w=weights[i][0,:,-1]
        assert w.shape==(1,q+1)
        # Later single-row forwards overwrite q in their own cache. Restore
        # original V at q before editing that layer in a subsequent sweep.
        V=original_values[i]
        b=model.blocks[i]
        logits=w.clamp_min(1e-35).log()
        rng=torch.Generator(device='cuda').manual_seed(12000+i)
        noise=torch.randn((24,q+1),device='cuda',generator=rng)
        trials=[('sham',0,0,w)]
        for scale in [.1,.3,1.]:
            trials.extend(('noise',scale,j,(logits+scale*n).softmax(-1)) for j,n in enumerate(noise))
        trials.extend(('temperature',temp,0,(logits/temp).softmax(-1)) for temp in [.8,.5,.25,1.25,2.])
        for kind,size,j,ww in trials:
            delta=b.attn.proj((ww-w)@V)[None]
            x=residual[i]+outputs[i]+delta
            x=x+b.ffn(b.norm2(x))
            for k in range(i+1,len(model.blocks)):
                x,_=model.blocks[k](x,pos,cache=cache,cache_mode='decode',layer_idx=k,return_attn=True)
            z=model.lm_head(model.final_norm(x))[0,0]
            pred=int(z.argmax())
            if kind=='sham':
                assert float((z-baseline).abs().max())<.005 and pred==int(baseline.argmax())
            cases.append(dict(layer=i+1,kind=kind,size=size,trial=j,pred=pred,correct=pred==expected,
                              tv=float((ww-w).abs().sum()/2),margin=float(z[expected]-z[wrong])))
    return dict(base=int(baseline.argmax()),base_margin=float(baseline[expected]-baseline[wrong]),trials=cases)


def capture_values(model, seq, q):
    cache=model.new_cache(1,'cuda',torch.float32)
    cache.valid_length=q+1
    with torch.inference_mode():
        model(torch.tensor(seq[:q+1],device='cuda')[None],cache=cache,cache_mode='prefill',return_attn=True)
    return [v[0,0,:q+1].clone() for v in cache.v]


if __name__=='__main__':
    torch.set_num_threads(2)
    studies=ROOT/'studies'
    names={'L6_s0':{50573,50958},'L6_s1':{50519},'L12_s1':{50667}}
    refs=read(R/'weight_recheck.json')
    out=[]
    for bind in read(studies/'depth_attention_20261104/models.json'):
        m=bind['name']
        if m not in names:
            continue
        cp=Path(bind['checkpoint'])
        cfg=a.load_config([cp.parents[1]/'resolved_config.yaml'])
        tok=a.Tokenizer.from_config(cfg)
        store=a.ContextStore(ROOT/cfg.data.root)
        cached={c['query_id']:c for c in map(json.loads,(cp.parents[1]/'eval/predictions_test_last.jsonl').read_text().splitlines())}
        model=a.build_model(cfg.model,len(tok),tok.pad).eval().cuda()
        model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model'])
        for r in refs[m]:
            if r['case']['index'] not in names[m]:
                continue
            assert r['error']['precision']=='fp32'
            for i,row in enumerate([r['error']]+r['controls'][:2]):
                ix,q=row['index'],row['q']
                c=cached[ix]
                seq,P,adj=state(c,store,tok)
                from export_depth_tracks import oracle
                e=oracle(seq[:q+2],P,adj,seq[P-3],seq[P-2],tok)['events'][-1]
                assert len(e['expected'])==1 and e['legal']==(i>0)
                expected=e['expected'][0]
                wrong=tok.id(r['error']['native'])
                original_values=capture_values(model,seq,q)
                d=sweep(model,seq,q,expected,wrong)
                assert d['base']==e['actual']
                out.append(dict(model=m,case=r['case']['index'],index=ix,q=q,control=i>0,expected=expected,wrong=wrong,**d))
                print(m,ix,q,i,d['base_margin'],flush=True)
                (R/'late_weight_sweep.json').write_text(json.dumps(out),encoding='utf8')
