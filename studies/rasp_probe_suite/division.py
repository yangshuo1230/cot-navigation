"""Within-prefix candidate specialization and reuse of prior decisions, hard L9."""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from supplement import load,corpus,Trace
from cot_navigation.models.attention import apply_rope

out=Path(__file__).resolve().parent/"division_results"
out.mkdir(exist_ok=True)
def save(path,data):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(data,allow_nan=False));tmp.replace(path)

def mine(row):
    t,p=row.tokens,row.prompt_len
    adj=defaultdict(set)
    for j in range(2,p-4,3):adj[t[j-1]].add(t[j])
    hist=t[p:row.answer_index];pos={v:i+p for i,v in enumerate(hist)}
    father={}; decisions={}
    for i,cur in enumerate(hist[:-1]):
        q=p+i;seen=set(hist[:i+1])
        par=next(v for v in reversed(hist[:i+1]) if adj[v]-seen)
        assert hist[i+1] in adj[par]-seen
        father[hist[i+1]]=par;decisions[q]=par
    frames=[];cross=[];reuse=[]
    for q,par in decisions.items():
        if par==t[q]:continue
        seen=set(t[p:q+1]); candidates=[]; exhausted=[]
        for u in sorted(seen):
            if not adj[u] or pos[u]>=q:continue
            visited=adj[u]&seen
            j=max((pos[v] for v in visited),default=-1)
            if j<pos[u] or j>=q:continue
            lag=q-j;label=bool(adj[u]-seen)
            candidates.append((u,j,label,int(lag>3)))
            if label or father.get(t[j])!=u:continue
            exhausted.append((u,j))
            # First later decision to backtrack out of the last child's subtree.
            # Strict inequalities separate child, candidate summary, and receiver.
            chain=set();v=u
            while v in father:v=father[v];chain.add(v)
            h=next((k for k in range(j,q) if decisions[k] in chain and decisions[k]!=t[k]),None)
            if h is not None and j<h<q and par in chain:
                reuse.append((q,u,j,h,tuple(sorted(adj[par]-seen))))
        if candidates:frames.append((q,candidates))
        for u,j in exhausted:
            for v,k in exhausted:
                if q-j<=3<q-k and not adj[u]&adj[v] and t[j]!=t[k]:
                    cross.append((q,j,k,tuple(sorted(adj[par]-seen))))
                    break
    return frames,cross,reuse

def change(tr,q,spec):
    """Subtract selected messages at the receiver using actual (possibly changed) upstream state."""
    hooks=[]
    for layer,indices in spec.items():
        b=tr.model.blocks[layer]
        def patch(mod,args,output,indices=indices):
            x=args[0][0];pos=torch.arange(len(x))[None]
            Q,K,V=mod.qkv(x).chunk(3,-1)
            rot=lambda z:apply_rope(z[None,None],pos,mod.rope_base)[0,0]
            w=((rot(K)@rot(Q)[q])/np.sqrt(K.shape[-1])).softmax(0)
            delta=(w[indices,None]*mod.proj(V[indices])).sum(0)
            y=output[0].clone();y[0,q]-=delta
            return y,output[1]
        hooks.append(b.attn.register_forward_hook(patch))
    try:return tr.model(tr.tokens[:,:q+1])[0,-1]-tr.logits[q]
    finally:
        for h in hooks:h.remove()

def bootstrap(x):
    x=np.asarray(x,dtype=float)
    if not len(x):return None
    b=np.random.default_rng(290).choice(x,(3000,len(x))).mean(1)
    return [float(x.mean()),*np.quantile(b,[.025,.975]).tolist()]

def probes(bank):
    # Shared candidate-conditioned readout: only receiver writes and static ID.
    x,y,g,c=bank["train"];mu=x.mean(0);sd=x.std(0).clamp_min(.001);z=(x-mu)/sd
    count=torch.bincount(g)[g];w=1/count.float();w=w/w.sum()
    bias=w@y
    def score(layers,s):
        a=z[:,layers].flatten(1);xt=a.T*w
        gram=xt@a
        coef=torch.cholesky_solve((xt@(y-bias))[:,None],torch.linalg.cholesky(gram+.3*torch.eye(len(gram)))).flatten()
        return (((bank[s][0][:,layers]-mu[layers])/sd[layers]).flatten(1)@coef+bias)
    def bal(pred,s,which):
        _,yy,_,cc=bank[s];mask=cc==which if which>=0 else yy>=0
        return np.mean([float((pred[mask&(yy==v)]==v).float().mean()) for v in (0,1)])
    val=[score([k],"val") for k in range(18)]
    test=[score([k],"test") for k in range(18)]
    selections={}
    for cat in (-1,0,1):
        options=[]
        for k in range(18):
            sv=val[k]
            for th in (.2,.35,.5,.65):
                options.append((bal(sv>=th,"val",cat),k,th))
        selections[cat]=max(options)
    _,k,th=selections[-1]
    sv=score(list(range(18)),"val");st=score(list(range(18)),"test")
    cat_th=max((bal(sv>=z,"val",-1),z) for z in (.2,.35,.5,.65))[1]
    _,yy,gg,cc=bank["test"]
    common=test[k]>=th
    routed=common.clone();cal=common.clone()
    for c in (0,1):
        _,l,z=selections[c];routed[cc==c]=test[l][cc==c]>=z
        fixed=max((bal(val[k]>=v,"val",c),v) for v in (.2,.35,.5,.65))[1]
        cal[cc==c]=test[k][cc==c]>=fixed
    def paired(a,b):
        diff=(a==yy).float()-(b==yy).float()
        return bootstrap([float(diff[gg==g].mean()) for g in gg.unique()])
    return dict(selection=selections,balanced_accuracy={name:[bal(pred,"test",c) for c in (-1,0,1)] for name,pred in
        (("single",common),("routed",routed),("same_layer_routed_threshold",cal),("concat",st>=cat_th))},
        graph_gain_vs_common=paired(routed,common),graph_gain_vs_calibrated=paired(routed,cal),
        counts=[[int(((cc==c)&(yy==v)).sum()) for v in (0,1)] for c in (0,1)])

def causal(tr,row,cross,reuse,chosen):
    t=row.tokens;p=row.prompt_len
    res={}
    def control(q,indices):
        pool=[j for j in range(p,q) if j not in indices]
        return min(pool,key=lambda j:sum(abs(j-k) for k in indices))
    if cross:
        q,j,k,alt=cross[0]
        assert j!=k and q-j<=3<q-k
        def margins(diff):
            return [float(diff[t[h]]-diff[list(alt)].mean()) for h in (j,k)]
        layers=range(9) if chosen is None else sorted(set(chosen[:2]))
        cells={}
        for l in layers:
            cells[l]=[margins(change(tr,q,{l:[h]})) for h in (j,k,control(q,[j,k]))]
        res["cross"]=dict(q=q,j=j,k=k,cells=cells)
        if chosen is not None:
            a,b=chosen[:2];assert a!=b
            res["cross"]["joint"]=margins(change(tr,q,{a:[j],b:[k]}))
            res["cross"]["swapped"]=margins(change(tr,q,{b:[j],a:[k]}))
    if reuse:
        q,u,j,h,alt=reuse[0]
        ctrl=control(q,[j,h])
        def effect(diff):return float(diff[t[j]]-diff[list(alt)].mean())
        cells={}
        for l in (range(9) if chosen is None else [chosen[2]]):
            cells[l]=[effect(change(tr,q,{l:indices})) for indices in ([j],[h],[ctrl],[j,h])]
        res["reuse"]=dict(q=q,child=j,intermediate=h,cells=cells)
    return res

def choose(rows):
    def specificity(cell,arg):
        other=1-arg
        return (cell[arg][arg]-cell[arg][other])-(cell[2][arg]-cell[2][other])
    crosses=[r["cross"] for r in rows if "cross" in r]; reuse=[r["reuse"] for r in rows if "reuse" in r]
    assert crosses and reuse
    # Distinct-layer alternatives are compared with the swapped assignment on test.
    def value(l,c):return np.mean([specificity(r["cells"][l],c) for r in crosses])
    _,a,b=max((value(a,0)+value(b,1),a,b) for a in range(9) for b in range(9) if a!=b)
    h=max(range(9),key=lambda l:np.mean([r["cells"][l][0]-r["cells"][l][2] for r in reuse]))
    return [a,b,h]

def run(seed,smoke):
    cfg,tok,m,_=load("dfs_nodes",seed);seen=set();bank={};evidence={};manifest={}
    chosen=None
    for split,limit in zip(("train","val","test"),(12,12,12) if smoke else (192,64,64)):
        xs=[];ys=[];gs=[];cs=[];reports=[];graphs=[]
        skip=192 if split=="test" else 0
        for n,(g,row,*_) in enumerate(corpus(cfg,tok,"dfs_nodes",split,limit+skip,seen)):
            if n<skip:continue
            graphs.append(g)
            frames,cross,reuse=mine(row)
            if not frames:continue
            tr=Trace(m,torch.tensor([row.tokens[:row.answer_index]]))
            for q,items in frames[::max(1,len(frames)//5)][:6]:
                for u,j,label,cat in items:
                    writes=[]
                    for l in range(9):
                        att=tr.delta[l][q];ff=tr.post[l][q]-(tr.pre[l][q]+att)
                        for vec in (att,ff):writes.append(vec*m.embed.weight[u])
                    xs.append(torch.stack(writes));ys.append(label);gs.append(n);cs.append(cat)
            if split!="train":
                rep=causal(tr,row,cross,reuse,chosen)
                reports.append(dict(g=g,**rep))
        bank[split]=(torch.stack(xs),torch.tensor(ys).float(),torch.tensor(gs),torch.tensor(cs))
        manifest[split]=graphs;evidence[split]=reports
        if split=="val":chosen=choose(reports)
    return dict(seed=seed,graphs=manifest,probe=probes(bank),chosen=chosen,causal=evidence)

if __name__=="__main__":
    smoke="--smoke" in sys.argv;torch.set_num_threads(2)
    from hashlib import sha256
    code=sha256(Path(__file__).read_bytes()).hexdigest()
    if not smoke:assert json.loads((out/"smoke_verified.json").read_text())["code"]==code
    with torch.inference_mode():
        for seed in ([0] if smoke else [0,1]):
            res=run(seed,smoke)
            assert np.isfinite(res["probe"]["balanced_accuracy"]["single"]).all()
            assert any("cross" in r for r in res["causal"]["test"])
            assert any("reuse" in r for r in res["causal"]["test"])
            save(out/(f"smoke_s{seed}.json" if smoke else f"s{seed}.json"),res)
            print(seed,res["chosen"],flush=True)
    save(out/("smoke_verified.json" if smoke else "verified.json"),dict(code=code))
