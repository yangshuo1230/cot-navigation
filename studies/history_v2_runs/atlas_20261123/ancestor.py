"""E1. Matched eligibility flips, old VIS/TIME vs history slots, causal contrasts."""
from common import *
from multilayer_node import mine
import division


def collect(groups,m,tok):
    bank={}; interventions={}; incoming={};empty={}
    for sp,graphs in groups.items():
        rows=[];effects=[];edges=[];empty[sp]=[]
        for g,row,*_ in graphs:
            pairs,adj=mine(row)
            _,_,reuse=division.mine(row)
            exhausted=sp in ("old","confirm") and row.meta["reference_steps"][-1].action=="EXHAUST"
            if not pairs and not reuse and not exhausted:continue
            t=row.tokens;p=row.prompt_len
            tr=Trace(m,torch.tensor([t[:row.answer_index]]))
            H=torch.stack(tr.post,dim=1).half()
            if exhausted:
                ids=t[p:row.answer_index];q=row.answer_index-1
                assert all(not(adj[u]-set(ids)) for u in ids)
                empty[sp].append(dict(g=g,q=q,p=p,ids=ids,degree=[len(adj[u]) for u in ids],
                    adj=[sorted(adj[u]) for u in ids],H=H[q].clone(),C=H[p:q+1].clone()))
            if reuse:
                q,u,j,k,alt=reuse[0]
                excluded={u,t[k],t[j],*alt,*adj[u]}
                controls=[i for i in range(p,q) if i not in (j,k) and t[i] not in excluded]
            if sp in ("old","confirm") and reuse and controls:
                ctrl=min(controls,key=lambda i:abs(i-j))
                w,V=tr.attention(7,q)
                def effect(ix):
                    delta=-(w[ix,None]*V[ix]).sum(0) if ix else torch.zeros_like(V[0])
                    diff=tr.rerun(7,q,delta)-tr.logits[q]
                    return float(diff[t[j]]-diff[list(alt)].mean())
                sham=effect([])
                assert abs(sham)<.02
                ctr=effect([ctrl]);sj=effect([j]);sk=effect([k]);both=effect([j,k])
                nearby=min((i for i in range(p,q) if i not in (j,k)),key=lambda i:abs(i-j)+abs(i-k))
                nearby_delta=effect([nearby])
                effects.append(dict(g=g,kind="child",legal_base=int(tr.logits[q].argmax()) in alt,
                                    child=sj-ctr,intermediate=sk-ctr,joint_increment=both-sj,
                                    nearby_child=sj-nearby_delta,nearby_intermediate=sk-nearby_delta,
                                    q=q,j=j,k=k,control=ctrl,nearby=nearby,sham=sham))
            once=False
            for group,(u,v,b,a) in enumerate(pairs):
                for label,e in ((1,b),(0,a)):
                    q=e["q"];ids=e["ids"];vis=e["vis"]; idx={x:p+i for i,x in enumerate(ids)}
                    cs=[sorted(adj[x]) for x in ids]
                    counts=[len(set(c)&vis) for c in cs]
                    deg=[len(c) for c in cs];mask=np.array(deg)>counts
                    assert ids[np.flatnonzero(mask)[-1]]==e["parent"] and mask[ids.index(u)]==label
                    stable=next((x for x in b["ids"] if x!=u and x in a["eligible"] and x in b["eligible"]),None)
                    positions=torch.arange(p,q+1)
                    rows.append(dict(g=g,pair=group,q=q,p=p,ids=ids,adj=cs,u=u,v=v,label=label,
                        stable=stable,mask=mask,counts=counts,degree=deg,parent=ids.index(e["parent"]),
                        before=[len(set(c)&set(ids[:i])) for i,c in enumerate(cs)],
                        H=H[q].clone(),C=H[positions].clone(),left=H[p-2:p].clone()))
                    if label==0 and not once and sp in ("old","confirm"):
                        par=e["parent"]; alternatives=[x for x in reversed(e["eligible"]) if x!=par]
                        for rival in alternatives:
                            win=sorted(adj[par]-vis-adj[rival]);other=sorted(adj[rival]-vis-adj[par])
                            if not win or not other:continue
                            j,k=idx[par],idx[rival]
                            pool=[i for i in range(p,q) if t[i] not in {par,rival} and t[i] not in adj[par]|adj[rival]]
                            if not pool:continue
                            ctrl=min(pool,key=lambda i:abs(i-j)); w,V=tr.attention(7,q)
                            def margin(i):
                                diff=tr.rerun(7,q,-w[i]*V[i])-tr.logits[q]
                                return float(diff[other].mean()-diff[win].mean())
                            sj,sk,sc=map(margin,(j,k,ctrl))
                            effects.append(dict(g=g,kind="parent",specific=sj-sk,vs_control=sj-sc,
                                legal_base=int(tr.logits[q].argmax()) in adj[par]-vis,q=q,j=j,k=k))
                            once=True;break
                # Edge-source membership at the child's first visit, matched on v.
                k=b["q"]+1
                neg=next((x for x in reversed(b["ids"]) if x!=u and v not in adj[x]),None)
                if neg is not None:
                    edges.append(dict(g=g,k=k,v=v,pair=[u,neg],H=H[k].clone()))
        bank[sp]=rows;interventions[sp]=effects;incoming[sp]=edges
    return bank,interventions,incoming,empty


def fit_relation(bank,m,kind):
    def features(r):
        h=r["H"].float()
        c=r["C"].float()
        ids=r["ids"]
        static=m.embed.weight[ids,None].expand_as(c)
        if kind=="static":c=static
        if kind=="source":return torch.cat((c,torch.zeros_like(c)),-1)
        if kind=="position":
            scalars=torch.tensor([[i+1,len(ids)-1-i,r["p"]+i,len(ids),r["degree"][i]] for i in range(len(ids))]).float()
            f=torch.zeros_like(c);f[:,:,:5]=scalars[:,None,:]
            return torch.cat((static,f),-1)
        return torch.cat((c,c*h),-1)
    train=bank["train"];gs=defaultdict(int)
    for r in train:gs[r["g"]]+=1
    X=torch.cat([features(r) for r in train])
    y=torch.tensor(np.concatenate([np.stack((r["mask"],r["counts"]),axis=1) for r in train])).float()
    w=torch.cat([torch.full((len(r["ids"]),),1/(len(r["ids"])*gs[r["g"]])) for r in train])
    pred=fit(X,y,w)
    return lambda r:pred(features(r)).permute(1,0,2)


def fit_global(rows,tok):
    # Archived VIS and TIME probes used zero-padded identity channels.
    n=tok.n_node_tokens
    X=torch.stack([r["H"] for r in rows]).float()
    y=torch.zeros(len(rows),2*n); freq=defaultdict(int)
    for k,r in enumerate(rows):
        freq[r["g"]]+=1
        ids=torch.tensor(r["ids"])-tok.node_lo
        y[k,ids]=1;y[k,n+ids]=torch.arange(1,len(ids)+1).float()
    model=fit(X,y,torch.tensor([1/freq[r["g"]] for r in rows]))
    def predict(r):
        z=model(r["H"].float()[None])[:,0].T
        return z[:n],z[n:]
    return predict


def sensitivity(bank):
    # Same focal flip pairs for every offset; all six source positions are causal.
    pools={}
    for sp,rs in bank.items():
        pairs=zip(rs[::2],rs[1::2])
        pools[sp]=[r for b,a in pairs if b["q"]-(b["p"]+b["ids"].index(b["u"]))>=3 for r in (b,a)]
    if any(not rs for rs in pools.values()):return {"counts":{s:len(rs) for s,rs in pools.items()}}
    out={"counts":{s:len(rs) for s,rs in pools.items()}}
    for off in range(-2,4):
        def design(rs):
            x=[]
            for r in rs:
                i=r["ids"].index(r["u"])+off
                c=(r["left"][i] if i<0 else r["C"][i]).float()
                x.append(torch.cat((c,c*r["H"].float()),-1))
            return torch.stack(x)
        x=design(pools["train"]);y=torch.tensor([r["label"] for r in pools["train"]]).float()[:,None]
        freq=defaultdict(int)
        for r in pools["train"]:freq[r["g"]]+=1
        w=torch.tensor([1/freq[r["g"]] for r in pools["train"]])
        for family in (("single","concat") if off==0 else ("single",)):
            # Solve the concatenated ridge in the sample domain when n << d.
            def transform(z):return z if family=="single" else z.flatten(1)[:,None,:]
            xx=transform(x);weights=w/w.sum()
            mu=(xx*weights[:,None,None]).sum(0)
            sd=((xx-mu).square()*weights[:,None,None]).sum(0).sqrt().clamp_min(.001)
            z=((xx-mu)/sd).transpose(0,1)*weights.sqrt()[None,:,None]
            target=(y-(weights@y))*weights.sqrt()[:,None]
            reg=.05
            coef=z.transpose(1,2)@torch.linalg.solve(z@z.transpose(1,2)+reg*torch.eye(len(y)),target.expand(len(z),-1,-1))
            def probs(sp):
                f=(transform(design(pools[sp]))-mu)/sd
                return ((f.transpose(0,1)@coef)[:,:,0]+weights@y).numpy()
            val=probs("val")
            _,nl,th=max((np.mean((row[::2]>=t)&(row[1::2]<t)),-i,t)
                         for i,row in enumerate(val) for t in (.2,.35,.5,.65,.8))
            reports={}
            for sp in ("old","confirm"):
                z=probs(sp)[-nl]
                reports[sp]=[dict(g=r["g"],flip=int(z[i]>=th and z[i+1]<th))
                             for i,r in enumerate(pools[sp]) if i%2==0]
            out[f"{off}_{family}"]=dict(layer=1-nl if family=="single" else "all",threshold=th,rows=reports)
    return out


def assess(r,mask,order):
    ix=r["ids"].index(r["u"]); winner=np.argmax(np.where(mask,order,-np.inf)) if mask.any() else -1
    return dict(g=r["g"],pair=r["pair"],label=r["label"],ok=bool(mask[ix]==r["label"]),
                parent=bool(winner==r["parent"]),retained=bool(mask[r["parent"]]),
                tp=int((mask&r["mask"]).sum()),fp=int((mask&~r["mask"]).sum()),
                n_gold=int(r["mask"].sum()),neg=int((~r["mask"]).sum()),
                stable=bool(mask[r["ids"].index(r["stable"])]) if r["stable"] is not None else None)


def run(seed, curves=None):
    tok,m,groups,manifest=panels("dfs_nodes",seed)
    bank,effects,edges,empty=collect(groups,m,tok)
    outputs={"old":{},"confirm":{}};spec={}
    for kind in ("static","source","position","history"):
        fn=fit_relation(bank,m,kind)
        scores={s:[fn(r).numpy() for r in rs] for s,rs in bank.items() if s!="train"}
        def flip(layer,th):
            vals=[(a[r["ids"].index(r["u"]),layer,0]>=th)==r["label"] for a,r in zip(scores["val"],bank["val"])]
            return np.mean(np.asarray(vals)[::2]&np.asarray(vals)[1::2])
        _,nl,th=max((flip(l,t),-l,t) for l in range(9) for t in (.15,.25,.35,.45,.5,.6,.7))
        layer=-nl;spec[kind]=[layer+1,th]
        mae=lambda l:np.mean([np.mean(abs(a[:,l,1]-r["counts"])) for a,r in zip(scores["val"],bank["val"])])
        cl=min(range(9),key=mae);spec[kind+"_count_layer"]=cl+1
        if curves is not None and kind=="history":
            from atlas_curves import relation
            curves.update(relation(bank["confirm"],scores["confirm"],layer,th,cl))
        for sp,out in outputs.items():
            out[kind+"_empty"]=[dict(g=r["g"],correct=bool((fn(r)[:,layer,0]<th).all())) for r in empty[sp]]
            out[kind]=[]
            for a,r in zip(scores[sp],bank[sp]):
                vals=a[:,layer,0];record=assess(r,vals>=th,np.arange(len(vals)))
                err=abs(a[:,cl,1]-r["counts"]);shared=np.array(r["before"],bool)
                late=np.array(r["counts"])-np.array(r["before"])
                late_err=abs(a[:,cl,1]-late)
                record.update(mae=float(err.mean()),shared_mae=float(err[shared].mean()) if shared.any() else None,
                              shared_late_minus_full=float((late_err-err)[shared].mean()) if shared.any() else None,
                              score=float(vals[r["ids"].index(r["u"])]))
                out[kind].append(record)
            if kind=="history":
                # Cross-graph donor of the SAME node identity; coverage stated.
                pool=defaultdict(list)
                for r in bank[sp]:
                    for i,u in enumerate(r["ids"]):pool[u].append((r["g"],r["C"][i]))
                out["shuffled_j"]=[]
                for r in bank[sp]:
                    c=r["C"].clone();u=r["u"];i=r["ids"].index(u)
                    donor=next((x for g,x in pool[u] if g!=r["g"]),None)
                    if donor is None:continue
                    c[i]=donor; z=fn(dict(r,C=c))[i,layer,0].item()
                    out["shuffled_j"].append(dict(g=r["g"],pair=r["pair"],label=r["label"],ok=(z>=th)==r["label"]))
    direct=fit_global(bank["train"],tok)
    for sp in ("val","old","confirm"):
        rows=bank[sp]; zz=[direct(r) for r in rows]
        if sp=="val":
            def vis_ba(l,t):
                ba=[]
                for r,(v,_) in zip(rows,zz):
                    y=np.isin(np.arange(tok.node_lo,tok.node_lo+tok.n_node_tokens),r["ids"])
                    b=v[:,l].numpy()>=t
                    ba.append((b[y].mean()+(~b[~y]).mean())/2)
                return np.mean(ba)
            _,nl,vt=max((vis_ba(l,t),-l,t) for l in range(9) for t in (.03,.06,.1,.2,.35,.5))
            vl=-nl
            tl=min(range(9),key=lambda l:np.mean([np.abs(z[1][np.array(r["ids"])-tok.node_lo,l].numpy()-np.arange(1,len(r["ids"])+1)).mean() for r,z in zip(rows,zz)]))
            spec["VIS_TIME"]=[vl+1,float(vt),tl+1];continue
        out=outputs[sp]
        out["VIS_empty"]=[]
        for r in empty[sp]:
            v,_=direct(r);seen=set((np.flatnonzero(v[:,vl].numpy()>=vt)+tok.node_lo).tolist())
            out["VIS_empty"].append(dict(g=r["g"],correct=not any(u in seen and set(ns)-seen for u,ns in zip(r["ids"],r["adj"]))))
        for r,(v,t) in zip(rows,zz):
            ids=np.array(r["ids"])-tok.node_lo
            seen=set((np.flatnonzero(v[:,vl].numpy()>=vt)+tok.node_lo).tolist())
            pred=np.array([u in seen and bool(set(ns)-seen) for u,ns in zip(r["ids"],r["adj"])])
            natural=np.arange(len(ids));time=t[ids,tl].numpy()
            for name,mask,order in (("VIS_TIME",pred,time),("VIS_position",pred,natural),
                                    ("gold_TIME",r["mask"],time),("gold_position",r["mask"],natural)):
                out.setdefault(name,[]).append(assess(r,mask,order))
    # Matched incoming-source readout and static-identity control.
    for kind in ("history_child","embedding_child"):
        def design(sp):
            xs=[];y=[];weights=[]; gs=defaultdict(int)
            for r in edges[sp]:gs[r["g"]]+=1
            for r in edges[sp]:
                v=r["H"].float() if kind=="history_child" else m.embed.weight[r["v"]].expand_as(r["H"])
                xs.extend([m.embed.weight[u]*v for u in r["pair"]]);y.extend([1.,0.]);weights.extend([1/gs[r["g"]]]*2)
            return torch.stack(xs),torch.tensor(y),torch.tensor(weights)
        x,y,w=design("train");clf=fit(x,y[:,None],w)
        x,y,_=design("val");z=clf(x)[:,:,0]
        _,nl,th=max((float(((z[l]>=t)==y).float().mean()),-l,t) for l in range(9) for t in (.35,.5,.65))
        spec[kind]=[1-nl,th]
        for sp,out in outputs.items():
            x,y,_=design(sp);decisions=clf(x)[:,:,0]>=th;z=decisions[-nl]
            if curves is not None and sp=="confirm" and kind=="history_child":
                from atlas_curves import binary
                curves["incoming_sources"]=binary([r["g"] for r in edges[sp] for _ in range(2)],y,decisions,-nl)
            out[kind]=[dict(g=r["g"],ba=float(((z[2*i:2*i+2])==y[2*i:2*i+2]).float().mean())) for i,r in enumerate(edges[sp])]
    return dict(**manifest,sites=spec,rows=outputs,interventions={s:effects[s] for s in outputs},
                sensitivity=sensitivity(bank))


if __name__=="__main__":
    torch.set_num_threads(2)
    with torch.inference_mode():save(sys.argv[2],run(int(sys.argv[1])))
