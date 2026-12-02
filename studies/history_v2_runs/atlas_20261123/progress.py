"""E2. Same record, length and visible cursor, opposite printed membership."""
from common import *


def collect(m,tok,groups):
    data={}
    for sp,rows in groups.items():
        panel=[]
        for g,row,*_ in rows:
            t=row.tokens
            es=annotate(row,tok,"dfs_state")
            entry=next((e for e in es if e.phase=="candidates" and e.values["rank"]==0 and len(e.candidates)>=3),None)
            if entry is None:continue
            C=sorted(entry.candidates); low,mid,high=C[0],C[len(C)//2],C[-1]
            for first,other in ((low,high),(high,low)):
                order=[first,mid,other]+[v for v in C if v not in (first,mid,other)]
                seq=t[:entry.q+1]+order
                assert set(order)==set(C) and len(order)==len(C)
                tr=Trace(m,torch.tensor([seq]))
                for k in (0,2,len(C)):
                    if k==0 and first==high:continue
                    q=entry.q+k
                    P=set(order[:k]); R=set(C)-P
                    z=tr.logits[q];probes=tr.x(q).half()
                    panel.append(dict(g=g,k=k,first=first,other=other,mid=mid,low=low,high=high,
                        C=C,P=sorted(P),R=sorted(R),h=probes,
                        delta=float(z[other]-z[first]),native=int(z.argmax()),bar=tok.id("|")))
        data[sp]=panel
    return data


def run(seed, curves=None):
    tok,m,groups,manifest=panels("dfs_state",seed)
    ds=collect(m,tok,groups)
    def members(rows):
        x=[];y=[]
        for r in rows:
            if r["k"]!=2:continue
            for v in (r["low"],r["high"]):
                x.append(r["h"].float()*m.embed.weight[v]);y.append([float(v in r["R"])])
        return torch.stack(x),torch.tensor(y)
    x,y=members(ds["train"])
    clf=fit(x,y,torch.ones(len(y)))
    vx,vy=members(ds["val"])
    vp=clf(vx).squeeze(-1)
    _,l,th=max((float(((vp[i]>=t)==vy[:,0]).float().mean()),-i,t) for i in range(len(vp)) for t in (.35,.5,.65))
    site=-l
    # Multi-label readout, standard graph-balanced ridge and tie-aware top-k.
    from collections import Counter
    train=ds["train"]; width=tok.n_node_tokens
    def labels(rows):
        gold=torch.zeros(len(rows),3*width)
        for i,r in enumerate(rows):
            for j,f in enumerate(("C","P","R")):
                for v in r[f]:gold[i,j*width+v-tok.node_lo]=1
        return gold
    freq=Counter(r["g"] for r in train)
    multi=fit(torch.stack([r["h"] for r in train]).float(),labels(train),
              torch.tensor([1/freq[r["g"]] for r in train]))
    def setrec(rows):
        scores=multi(torch.stack([r["h"] for r in rows]).float())
        gold=labels(rows)
        results=[]
        for s,y in zip(scores.split(width,-1),gold.split(width,-1)):
            k=y.sum(1).long()
            cutoff=s.sort(descending=True).values.gather(-1,(k-1).clamp_min(0)[None,:,None].expand(len(s),-1,-1))
            hi,eq=s>cutoff,s==cutoff
            share=(k-hi.sum(-1))/eq.sum(-1).clamp_min(1)
            rr=((hi*y).sum(-1)+share*(eq*y).sum(-1))/k.clamp_min(1)
            rr[:,k==0]=float("nan");results.append(rr)
        return results
    chosen=[int(v.nanmean(1).argmax()) for v in setrec(ds["val"])]
    outputs={}
    for sp in ("old","confirm"):
        rs=ds[sp]; x,y=members(rs);decisions=clf(x)[:,:,0]>=th;pp=decisions[site]
        all_rec=setrec(rs)
        rec=[v[i] for v,i in zip(all_rec,chosen)]
        if curves is not None and sp=="confirm":
            from atlas_curves import binary, graph_mean
            curves["remaining_member"]=binary([r["g"] for r in rs if r["k"]==2 for _ in range(2)],y,decisions,site)
            for key,values,idx in zip(("C","P","R"),all_rec,chosen):
                curves[key]=dict(values=graph_mean([r["g"] for r in rs],values.T.numpy()),site=idx)
        out=[];idx=0
        for i,r in enumerate(rs):
            o={k:v for k,v in r.items() if k!="h"}
            if r["k"]==2:
                o["pred"]=[int(b) for b in pp[idx:idx+2]];idx+=2
                assert r["mid"] not in r["R"]
            o["recall"]=[float(v[i]) if v[i].isfinite() else None for v in rec]
            out.append(o)
        assert idx==len(pp)
        outputs[sp]=out
    return dict(**manifest,site=site,threshold=th,set_sites=chosen,rows=outputs,
                fit_graphs={s:len({r["g"] for r in rs}) for s,rs in ds.items()})


if __name__=="__main__":
    torch.set_num_threads(2)
    with torch.inference_mode():save(sys.argv[2],run(int(sys.argv[1])))
