"""Isolate individual receivers in the localized seed2 case; same frozen prefix."""
import json
import math
from pathlib import Path
import numpy as np
from edge_read_intervene import ROOT,SOURCE,read,Receiver,AnalysisModel,torch,apply_rope,full_evaluate,atomic_json,sha_file


def main():
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.2);torch.set_float32_matmul_precision('highest')
    out=ROOT/'outputs/analysis/correction_mechanisms/edge_read_intervene_20261106'
    plan=json.loads((SOURCE/'plan.json').read_text());m=next(m for m in plan['models'] if m['id']=='dfs_state_l6_p0_s2')
    study=ROOT/'outputs/analysis/correction_mechanisms/edge_mixture_matched_v3_20261105'
    s=next(s for s in read(study/'contexts/l6_s2_main.json.gz')['contexts'] if s['source']==m['id'] and s['query']==50739 and s['token']==17)
    cal=ROOT/'outputs/analysis/correction_mechanisms/edge_read_location_v3_20261106'/f"{m['id']}_validation.json"
    sel=json.loads(cal.read_text())['selections']['functional_carrier'];layer=sel['layer']-1;offset=sel['offset'];start=s['prompt_len']-4
    am=AnalysisModel(m,ROOT,device='cuda:0');assert am.checkpoint['sha256']==m['checkpoint_sha256'];am.model.float().eval().requires_grad_(False)
    r=Receiver(am.model,s['prefix']);edge=np.asarray(s['prefix'][:start]).reshape(-1,3);positions=np.arange(len(edge))*3+2+offset
    keys=positions[(edge[:,1]==s['current'])&(positions<start)];receivers=np.flatnonzero(np.asarray(s['prefix'][start:])==s['current'])+start
    receivers=np.concatenate([receivers,[r.length-1]])
    a=am.model.blocks[layer].attn;z=r.qkv[layer][0].view(r.length,3,1,a.head_dim);pos=torch.tensor(receivers,device=r.device)
    q=apply_rope(z[pos,0].transpose(0,1)[None],pos[None],a.rope_base)[0,0];scores=q@r.cache.k[layer][0,0,:r.length].T/math.sqrt(a.head_dim)
    scores.masked_fill_(torch.arange(r.length,device=r.device)[None]>pos[:,None],float('-inf'));weights=scores.softmax(-1)[:,keys]
    ms=r.messages(layer)[keys];group=weights@ms;mass=weights.sum(-1);best=weights.argmax(-1);new=mass[:,None]*ms[best]
    zeros=torch.zeros(r.length-start,ms.shape[1],device=r.device);deltas=[zeros];meta=[dict(name='sham')]
    for j,position in enumerate(receivers):
        for name,value in [('hard',new[j]),('hard_norm',new[j]*torch.linalg.vector_norm(group[j])/torch.linalg.vector_norm(new[j]).clamp_min(1e-30))]:
            delta=zeros.clone();delta[int(position)-start]=value-group[j];deltas.append(delta)
            meta.append(dict(name=name,receiver=int(position),cot_offset=int(position)-s['prompt_len'],token=s['prefix'][position],previous_token=s['prefix'][position-1],own_mass=float(mass[j])))
    logits=full_evaluate(r,layer,start,deltas,batch=4);prob=torch.softmax(torch.tensor(logits),-1).numpy();allowed=s['allowed'];rows=[]
    assert abs(logits[0]-r.logits.cpu().numpy()).max()<.01
    for x,z,p in zip(meta,logits,prob):
        pred=int(z.argmax());rows.append(dict(x,pred=pred,node=pred-am.tok.node_lo,legal=pred in allowed,legal_mass=float(p[allowed].sum()),wrong235_probability=float(p[249])))
    result=dict(model=m['id'],query=s['query'],prefix_sha256=s['prefix_sha256'],layer=layer+1,offset=offset,code_sha256=sha_file(Path(__file__)),rows=rows)
    atomic_json(out/'single_receiver_case.json',result);print(json.dumps(result))


if __name__=='__main__':main()
