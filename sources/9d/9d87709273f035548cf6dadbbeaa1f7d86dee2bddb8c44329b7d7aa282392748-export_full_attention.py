"""Export complete FP32 causal attention for the six existing trace prefixes."""
from common import *
from cot_navigation.models.attention import apply_rope
import math

cfg,tok,store,model,sha=setup()
manifest=read(R/'trace_manifest.json')
out=R/'explorer';out.mkdir(exist_ok=True)
checks=[]
for case in manifest['cases']:
    stem=f"{case['mode']}_{case['index']}_{case['q']}"
    d=read(R/'traces'/f'{stem}.json')
    n=case['q']+1;seq=d['raw_ids'][:n];cap={};hooks=[]
    for li,block in enumerate(model.blocks):
        def capture(mod,args,result,li=li):cap[li]=result.detach()
        hooks.append(block.attn.qkv.register_forward_hook(capture))
    with torch.inference_mode():logits=model(torch.tensor(seq,device='cuda')[None])[0]
    for h in hooks:h.remove()
    assert int(logits[-1].argmax())==d['error']['prediction']
    path=out/f'{stem}.attention.f32.gz';digest=hashlib.sha256();maxdiff=0.;maxsum=0.
    positions=torch.arange(n,device='cuda')[None]
    with gzip.open(path,'wb',compresslevel=3) as f,torch.inference_mode():
        for li in range(6):
            qkv=cap[li][0].reshape(n,3,1,128)
            Q=apply_rope(qkv[:,0].transpose(0,1)[None],positions,10000.)
            K=apply_rope(qkv[:,1].transpose(0,1)[None],positions,10000.)
            for begin in range(0,n,128):
                end=min(n,begin+128)
                score=Q[:,:,begin:end]@K.transpose(-2,-1)/math.sqrt(128)
                score.masked_fill_(torch.arange(n,device='cuda')[None,None,None,:]>torch.arange(begin,end,device='cuda')[None,None,:,None],-torch.inf)
                A=score.softmax(-1)[0,0].cpu().numpy().astype('<f4')
                maxsum=max(maxsum,float(np.max(np.abs(A.sum(-1)-1))))
                for p in [begin,end-1]:
                    keys,weights=d['layers'][li][p]
                    diff=float(np.max(np.abs(A[p-begin,keys]-weights)))
                    maxdiff=max(maxdiff,diff);assert diff<2e-5
                raw=A.tobytes();digest.update(raw);f.write(raw)
    check=dict(stem=stem,shape=[6,n,n],sha256=digest.hexdigest(),checkpoint_sha256=sha,max_top16_difference=maxdiff,max_row_sum_error=maxsum,prediction_matches=True,compressed_bytes=path.stat().st_size)
    (out/f'{stem}.validation.json').write_text(json.dumps(check,indent=2))
    checks.append(check);print(json.dumps(check),flush=True)
    del cap,logits
save('full_attention_validation',dict(passed=True,cases=checks))
