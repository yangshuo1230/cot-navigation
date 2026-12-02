"""Paired hard L9 parent readouts; run from the remote repo root."""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path.cwd()/"src"))
from corpus import corpus
from measure import Trace,selected
from oracle import annotate
from cot_navigation.config import load_config
from cot_navigation.models.transformer import build_model
from cot_navigation.protocols.tokenizer import Tokenizer

here=Path(__file__).resolve().parent
sites=["embedding"]+[f"L{i}.{k}" for i in range(1,10) for k in ("head","post_attention","post_mlp")]

def events(row,n,tok):
    # Reproduce all RNG consumption prior to measure.selected in the frozen suite.
    t,p=row.tokens,row.prompt_len
    rng=random.Random(112+n)
    anchors=list(range(2,p-4,3))
    rng.sample(anchors,min(8,len(anchors)))
    topo={v:i for i,v in enumerate(row.meta["node_token"])}
    edges={(t[j-1],t[j]) for j in anchors}
    for _ in range(60):
        a,b=rng.sample(anchors,2)
        u,v,s,d=t[a-1],t[a],t[b-1],t[b]
        if u!=s and v!=d and topo[s]<topo[v] and topo[u]<topo[d] and (s,v) not in edges and (u,d) not in edges:
            break
    sample=selected(annotate(row,tok,"dfs_nodes"),rng,4,None)
    return [e for e in sample if e.phase=="backtrack" and e.values["multiple_ancestors"]]

def scores(rows,kind,override=None):
    out=[]
    for i,r in enumerate(rows):
        h=r["h"] if override is None else override[i]
        c=r["c"]
        if kind=="candidate_only":
            out.append(c)
        else:
            out.append(torch.cat((c,c*h),dim=-1))
    return out

def fit(x,y,w):
    w=w/w.sum()
    mu=(x*w[:,None,None]).sum(0)
    scale=((x-mu).square()*w[:,None,None]).sum(0).sqrt().clamp_min(.001)
    x=(x-mu)/scale
    base=w@y
    xt=x.permute(1,2,0)*w
    gram=xt@x.transpose(0,1)+.05*torch.eye(x.shape[-1])
    rhs=xt@(y-base)
    W=torch.cholesky_solve(rhs.contiguous(),torch.linalg.cholesky(gram))
    assert torch.isfinite(W).all()
    return lambda z:(((z-mu)/scale).transpose(0,1)@W+base)

def rank_eval(pred,rows):
    wins=[]
    for a,r in zip(pred,rows):
        # Fixed ascending node IDs for ties. Candidate ordering contains no time information.
        wins.append(a.argmax(-1)==r["gold"])
    return torch.stack(wins,1)

@torch.inference_mode()
def experiment(seed):
    run=Path(f"outputs/depth_sweep_4096_20261101/hard/dfs_nodes/L9/s{seed}")
    old=here/"formal"/f"hard_dfs_nodes_L9_s{seed}"/"attempt1"
    cfg=load_config([run/"resolved_config.yaml"])
    tok=Tokenizer.from_config(cfg)
    model=build_model(cfg.model,len(tok),tok.pad).eval().requires_grad_(False)
    ck=torch.load(run/"checkpoints/step_01000000.pt",map_location="cpu",weights_only=False)
    assert ck["step"]==1000000
    model.load_state_dict(ck["model"])
    used=set()
    data={}
    for split,size in (("train",64),("val",24),("test",32)):
        rows=[]
        expected=json.loads((old/(split+"_graphs.json")).read_text())
        for n,(g,row,*_) in enumerate(corpus(cfg,tok,"dfs_nodes",split,size,used)):
            assert g==expected[n]
            es=events(row,n,tok)
            if not es:
                continue
            tr=Trace(model,torch.tensor([row.tokens[:-1]]))
            for e in es:
                ids=sorted(e.values["eligible"])
                pos=[row.tokens.index(v,row.prompt_len,e.q+1) for v in ids]
                assert ids[np.argmax(pos)]==e.parent and len(ids)>1 and row.tokens[e.q] not in ids
                rows.append(dict(g=g,q=e.q,ids=ids,gold=ids.index(e.parent),h=tr.x(e.q).half().float(),
                                 c=torch.stack([tr.x(j).half().float() for j in pos])))
        data[split]=rows
    train,val,test=data.values()
    assert list(map(len,data.values()))==[140,64,62]
    freq=Counter(r["g"] for r in train)
    weights=torch.tensor([1/freq[r["g"]] for r in train])
    gids=sorted({r["ids"][r["gold"]] for r in train})
    y=torch.tensor([gids.index(r["ids"][r["gold"]]) for r in train])
    direct=fit(torch.stack([r["h"] for r in train]),torch.nn.functional.one_hot(y,len(gids)).float(),weights)
    result={}
    def report(name,valid,testing):
        ix=int(valid.float().mean(1).argmax())
        result[name]=dict(site=sites[ix],val=int(valid[ix].sum()),test=int(testing[ix].sum()),
                          correct=testing[ix].tolist())
        return ix
    def direct_test(rows):
        logits=direct(torch.stack([r["h"] for r in rows]))
        gold=torch.tensor([r["ids"][r["gold"]] for r in rows])
        unmasked=torch.tensor(gids)[logits.argmax(-1)]==gold
        restricted=[]
        for i,r in enumerate(rows):
            # Absent classes get the zero response of a never-positive ridge target.
            restricted.append(torch.stack([logits[:,i,gids.index(k)] if k in gids else
                                           torch.zeros(len(sites)) for k in r["ids"]],-1))
        return unmasked,rank_eval(restricted,rows)
    a,b=direct_test(val)
    c,d=direct_test(test)
    report("global_ID",a,c)
    report("global_ID_restricted",b,d)
    original=json.loads((old/"readouts.json").read_text())
    record=original["tasks"]["parent_backtrack_multi"]
    for sp,win in (("val",a),("test",c)):
        saved=[v["top1"] for v in record["scores"][sp]]
        assert np.allclose(saved,win.float().mean(1).numpy(),atol=1e-6)
    for kind in ("candidate_only","receiver_candidate"):
        x=scores(train,kind)
        diff=[]; w=[]
        for f,r,wt in zip(x,train,weights):
            for k in range(len(f)):
                if k!=r["gold"]:
                    diff.append(f[r["gold"]]-f[k])
                    w.append(wt/(len(f)-1))
        pos=torch.stack(diff)
        probes=fit(torch.cat((pos,-pos)),torch.cat((torch.ones(len(pos),1),-torch.ones(len(pos),1))),torch.tensor(w+w))
        def evaluate(rows,override=None):
            return rank_eval([probes(f).squeeze(-1) for f in scores(rows,kind,override)],rows)
        ix=report(kind,evaluate(val),evaluate(test))
        if kind=="receiver_candidate":
            # Deterministic cross-graph receiver swap with the candidates unchanged.
            alt=[next(test[(i+j)%len(test)]["h"] for j in range(1,len(test)) if test[(i+j)%len(test)]["g"]!=r["g"])
                 for i,r in enumerate(test)]
            result["swapped_receiver"]=dict(site=sites[ix],test=int(evaluate(test,alt)[ix].sum()))
    return dict(seed=seed,counts=[140,64,62],models=result,
                events=[dict(graph=r["g"],q=r["q"],ids=r["ids"],gold=r["ids"][r["gold"]]) for r in test],
                random_expected=sum(1/len(r["ids"]) for r in test),candidate_sizes=dict(Counter(len(r["ids"]) for r in test)))

if __name__=="__main__":
    torch.set_num_threads(2)
    out=here/"parent_rank_results"
    out.mkdir(exist_ok=True)
    for seed in (0,1):
        r=experiment(seed)
        (out/f"s{seed}.json").write_text(json.dumps(r,indent=2))
        print(seed,{k:(v["site"],v["test"]) for k,v in r["models"].items()},r["candidate_sizes"],r["random_expected"],flush=True)
