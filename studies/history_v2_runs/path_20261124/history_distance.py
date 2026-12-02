"""Replay the 43 paired near/far-child decisions at every layer (frozen model)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from common import Trace, corpus, load, panels, read, save


def one_layer(trace, row, q, near, far, control, alternatives, layer):
    model = trace.model
    weights, values = trace.attention(layer, q)
    sources = [near, far, control]
    tokens = row.tokens
    history = weights[row.prompt_len:q]
    write = weights[sources,None]*values[sources]
    current = trace.pre[layer][q] + trace.delta[layer][q] - write
    block = model.blocks[layer]
    current = current + block.ffn(block.norm2(current))
    positions = torch.arange(q+1)[None].expand(3,-1)
    for deeper in range(layer+1,len(model.blocks)):
        # All positions earlier than q retain their original keys and values.
        prefix = trace.pre[deeper][:q+1].expand(3,-1,-1).clone()
        prefix[:,q] = current
        b = model.blocks[deeper]
        delta = b.attn(b.norm1(prefix),positions)[0][:,q]
        current = current + delta
        current = current + b.ffn(b.norm2(current))
    change = model.lm_head(model.final_norm(current)) - trace.logits[q]
    margins = change[:,[tokens[near],tokens[far]]] - change[:,alternatives].mean(1,keepdim=True)
    return dict(cells=margins.tolist(),history_mass=float(history.sum()),
                last3_mass=float(history[-3:].sum()),near_mass=float(weights[near]),far_mass=float(weights[far]))


def run(seed):
    cfg,tok,m,prior=load("dfs_nodes",seed)
    from division import mine
    suite=prior.parents[2]
    archive=json.loads((suite/"division_results"/f"s{seed}.json").read_text())
    wanted={r["g"]:r["cross"] for r in archive["causal"]["test"] if "cross" in r}
    used=set()
    for split in ("train","val"):
        used.update(archive["graphs"][split])
    data=[]
    for g,row,*_ in corpus(cfg,tok,"dfs_nodes","test",256,used):
        if g not in wanted:continue
        ref=wanted[g]
        _,cross,_=mine(row)
        q,j,k,alt=cross[0]
        assert (q,j,k)==tuple(ref[s] for s in ("q","j","k"))
        assert 0<q-j<=3<q-k
        control=min((i for i in range(row.prompt_len,q) if i not in (j,k)),key=lambda i:abs(i-j)+abs(i-k))
        trace=Trace(m,torch.tensor([row.tokens[:q+1]]))
        layers=[one_layer(trace,row,q,j,k,control,list(alt),l) for l in range(9)]
        for l,old in ref["cells"].items():
            assert np.max(np.abs(np.array(layers[int(l)]["cells"])-old))<.025
        data.append(dict(g=g,history_length=q-row.prompt_len,near_distance=q-j,far_distance=q-k,layers=layers))
    assert {r["g"] for r in data}==wanted.keys() and len(data)==len(wanted)
    return dict(seed=seed,graphs=data)


def older_parents(seed, archive):
    _, model, groups, manifest = panels("dfs_nodes",seed)
    assert manifest["checkpoint"] == archive["checkpoint"] and manifest["graphs"] == archive["graphs"]
    chosen = {r["g"]:r for r in archive["interventions"]["confirm"]
              if r["legal_base"] and r["kind"]=="parent" and r["q"]-r["j"]>=17}
    results=[]
    for g,row,*_ in groups["confirm"]:
        if g not in chosen:
            continue
        r=chosen[g]
        q,j,k=r["q"],r["j"],r["k"]
        t,p=row.tokens,row.prompt_len
        seen=set(t[p:q+1])
        def outgoing(node):
            return {t[i] for i in range(2,p-4,3) if t[i-1]==node}
        a,b=outgoing(t[j]),outgoing(t[k])
        hi,lo=sorted(b-seen-a),sorted(a-seen-b)
        ctrl=min((i for i in range(p,q) if i not in (j,k) and t[i] not in {t[j],t[k]}|a|b),
                 key=lambda i:abs(i-j))
        tr=Trace(model,torch.tensor([t[:q+1]]))
        w,v=tr.attention(7,q)
        def effect(i):
            delta=tr.rerun(7,q,-w[i]*v[i])-tr.logits[q]
            return float(delta[hi].mean()-delta[lo].mean())
        actual,control=effect(j),effect(ctrl)
        assert abs(actual-control-r["vs_control"])<.025
        results.append(dict(g=g,distance=q-j,actual=actual,control=control,weight=float(w[j])))
    assert len(results)==len(chosen)
    return dict(seed=seed,graphs=results)


if __name__=="__main__":
    torch.set_num_threads(2)
    with torch.inference_mode():
        seed=int(sys.argv[1])
        result=older_parents(seed,read(Path(sys.argv[3]))) if len(sys.argv)==4 else run(seed)
        save(Path(sys.argv[2]),result)
