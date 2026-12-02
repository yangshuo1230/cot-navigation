"""Sequential hard L9 confirmatory panels; run from cot-navigation-unified."""
import json
import sys
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
import torch
from parent_rank import corpus,events,fit,sites,Trace,annotate,load_config,Tokenizer,build_model
from corpus import free_prefix

base=Path(__file__).resolve().parent
out=base/"supplement_results"
out.mkdir(exist_ok=True)
offsets=(-2,-1,0,1,2,3)
def load(proto,seed):
    run=Path(f"outputs/depth_sweep_4096_20261101/hard/{proto}/L9/s{seed}")
    cfg=load_config([run/"resolved_config.yaml"])
    tok=Tokenizer.from_config(cfg)
    m=build_model(cfg.model,len(tok),tok.pad).eval().requires_grad_(False)
    ck=torch.load(run/"checkpoints/step_01000000.pt",map_location="cpu",weights_only=False)
    assert ck["step"]==1000000
    m.load_state_dict(ck["model"])
    prior=base/"formal"/f"hard_{proto}_L9_s{seed}"/"attempt1"
    return cfg,tok,m,prior

def node(seed):
    cfg,tok,m,prior=load("dfs_nodes",seed)
    previous=json.loads((base/"parent_rank_results"/f"s{seed}.json").read_text())
    site=sites.index(previous["models"]["receiver_candidate"]["site"])
    data=defaultdict(list); used=set()
    # Exclude future positions by omitting an offset candidate when unavailable;
    # use zero-padding plus validity, including zero (valid for every candidate).
    donor_bank=defaultdict(list)
    causal=[]
    for split,count in (("train",64),("val",24),("test",96)):
        for n,(g,row,*_) in enumerate(corpus(cfg,tok,"dfs_nodes",split,count,used)):
            panel="new" if split=="test" and n>=32 else split
            es=events(row,n,tok)
            if not es: continue
            tr=Trace(m,torch.tensor([row.tokens[:-1]]))
            for e in es:
                ids=sorted(e.values["visited"]); keep=torch.tensor([v in e.values["eligible"] for v in ids])
                pos=torch.tensor([row.tokens.index(v,row.prompt_len,e.q+1) for v in ids])
                gold=ids.index(e.parent)
                assert pos[keep].max()==pos[gold]
                h=tr.features[site][e.q].half().float()
                c=tr.features[site][pos].half().float()
                rank=torch.cat((c,c*h),-1)
                # Candidate features at offsets, candidate-receiver interaction.
                window=[]
                for off in offsets:
                    valid=pos+off<=e.q
                    v=tr.features[site][(pos+off).clamp(max=e.q)]
                    window.append(torch.cat((v,v*h),-1)*valid[:,None])
                sources=torch.stack([tr.x(int(j)) for j in pos]).half()
                data[panel].append(dict(g=g,q=e.q,ids=ids,rank=rank,window=window,
                                        sources=sources,receiver=tr.x(e.q).half(),
                                        keep=keep,gold=gold,pos=pos))
                if panel=="new":
                    layer=json.loads((prior/"selection.json").read_text())["parent"][0]
                    pool=donor_bank[row.tokens[e.q]]
                    match=next((a for a in pool if a[0]!=g and not set(e.candidates)&set(a[1]) and a[2]!=e.parent),None)
                    if match and not any(v[0]==g for v in causal):
                        _,cs,_,d=match
                        dx=d-tr.delta[layer][e.q]
                        def effect(change):
                            diff=tr.rerun(layer,e.q,change)-tr.logits[e.q]
                            return float(diff[list(cs)].mean()-diff[list(e.candidates)].mean())
                        causal.append([g,effect(dx),effect(dx.roll(64))])
                    pool.append((g,e.candidates,e.parent,tr.delta[layer][e.q].clone()))
    assert [(r["g"],r["q"]) for r in data["test"]]==[(e["graph"],e["q"]) for e in previous["events"]]
    train=data["train"];freq=Counter(r["g"] for r in train)
    diffs=[]; weights=[]
    for r in train:
        neg=r["keep"].clone();neg[r["gold"]]=False
        diffs.extend(r["rank"][r["gold"]]-r["rank"][neg])
        weights.extend([1/(freq[r["g"]]*int(neg.sum()))]*int(neg.sum()))
    X=torch.stack(diffs)[:,None]; w=torch.tensor(weights*2)
    ranker=fit(torch.cat((X,-X)),torch.tensor([1.]*len(X)+[-1.]*len(X))[:,None],w)
    for rows in data.values():
        for r in rows:r["s"]=ranker(r["rank"][:,None]).flatten()
    assert [bool(r["s"].masked_fill(~r["keep"],-np.inf).argmax()==r["gold"]) for r in data["test"]]==previous["models"]["receiver_candidate"]["correct"]
    # Select offset & threshold using validation macro eligibility F1 only.
    gates=[]
    def tune(feature):
        x=torch.cat([feature(r) for r in train])[:,None]
        y=torch.cat([r["keep"] for r in train]).float()[:,None]
        w=torch.cat([torch.full((len(r["ids"]),),1/(freq[r["g"]]*len(r["ids"]))) for r in train])
        classifier=fit(x,y,w)
        values=[classifier(feature(r)[:,None]).flatten() for r in data["val"]]
        def f1(th):
            return np.mean([2*int(((v>=th)&r["keep"]).sum())/(int((v>=th).sum())+int(r["keep"].sum())) for v,r in zip(values,data["val"])])
        score,th=max((f1(th),float(th)) for th in np.arange(.05,.96,.05))
        return score,th,classifier
    def anchor(r,k):
        z=r["sources"][:,k].float()
        return torch.cat((z,z*r["receiver"][k].float()),-1)
    for k in range(len(sites)):
        f=lambda r,k=k:anchor(r,k)
        score,th,gate=tune(f)
        gates.append((score,k,0,th,gate,f))
    # Also compare all planned offsets at the independently fixed parent-readout site.
    for i,off in enumerate(offsets):
        f=lambda r,i=i:r["window"][i]
        score,th,gate=tune(f)
        gates.append((score,site,off,th,gate,f))
    _,gate_site,off,th,gate,f=max(gates,key=lambda a:a[0])
    report={}
    for panel in ("val","test","new"):
        arr=[]
        for r in data[panel]:
            mask=gate(f(r)[:,None]).flatten()>=th
            k=r["keep"]; gold=r["gold"]
            def correct(s,allowed):return bool(allowed.any() and int(s.masked_fill(~allowed,-np.inf).argmax())==gold)
            arr.append(dict(graph=r["g"],q=r["q"],oracle=correct(r["s"],k),end=correct(r["s"],mask),
                       recent=correct(r["pos"].float(),mask),all_rank=int(r["s"].argmax())==gold,
                       gold_retained=bool(mask[gold]),tp=int((mask&k).sum()),positive=int(k.sum()),pred=int(mask.sum())))
        report[panel]=arr
    # Every eligible history node must have all requested offsets visible at q.
    # Score every offset on the identical complete-window events.
    common={s:[r for r in rows if int(r["pos"][r["keep"]].max())+max(offsets)<=r["q"]] for s,rows in data.items()}
    sweep=[]
    for i,delta in enumerate(offsets):
        contrasts=[];weight=[]
        frequency=Counter(r["g"] for r in common["train"])
        for r in common["train"]:
            inds=r["keep"].clone();inds[r["gold"]]=False
            contrasts.extend(r["window"][i][r["gold"]]-r["window"][i][inds])
            weight.extend([1/(int(inds.sum())*frequency[r["g"]])]*int(inds.sum()))
        x=torch.stack(contrasts)[:,None]
        scorer=fit(torch.cat((x,-x)),torch.tensor([1.]*len(x)+[-1.]*len(x))[:,None],torch.tensor(weight*2))
        wins={}
        for s in ("val","test","new"):
            wins[s]=sum(int(scorer(r["window"][i][:,None]).flatten().masked_fill(~r["keep"],-np.inf).argmax())==r["gold"] for r in common[s])
        sweep.append(dict(delta=delta,**wins))
    return dict(site=sites[site],eligibility_site=sites[gate_site],offset=off,threshold=th,validation_f1=[a[0] for a in gates],panels=report,causal=causal,
                rank_offset_sweep=sweep,common_counts={s:len(rs) for s,rs in common.items()})

def state(seed):
    cfg,tok,m,prior=load("dfs_state",seed)
    used=set(); banks=defaultdict(list); interventions=[]
    bar=tok.id("|")
    selection=json.loads((prior/"selection.json").read_text())
    diagnostics=defaultdict(list)
    for split,n in (("train",64),("val",24),("test",64)):
        for g,row,*_ in corpus(cfg,tok,"dfs_state",split,n,used):
            es=annotate(row,tok,"dfs_state"); t=row.tokens
            pool=[e for e in es if e.phase in ("stack","visited") and "E" in e.values and e.values["rank"]>0]
            pairs=[]
            for a in pool:
                if not a.values["stop"]:continue
                choices=[b for b in pool if b.phase==a.phase and not b.values["close"] and t[a.q]==t[b.q]]
                if choices:
                    def dist(b):
                        return (abs(a.values["rank"]-b.values["rank"])+abs(a.values["stack_len"]-b.values["stack_len"]),abs(a.q-b.q))
                    b=min(choices,key=dist);pairs.append((a,b))
            if not pairs:continue
            tr=Trace(m,torch.tensor([t[:-1]])); occupied=set()
            for a,b in pairs:
                if b.q in occupied or len(occupied)>=4:continue
                occupied.add(b.q)
                for e,stop in ((a,1),(b,0)):
                    E=e.q+e.values["E"];j=e.q+e.values["j"]
                    # Both positive and negative use the physical old BAR even if stop selector is off.
                    assert t[E]==bar and e.values["close"]==bool(stop)
                    for loc,anchor in (("old_bar",E),("old_item",j),("receiver",e.q)):
                        for off in (offsets if loc!="receiver" else [0]):
                            if 0<=anchor+off<=e.q:
                                banks[split].append((g,a.q,e.q,loc,off,tr.x(anchor+off).half(),stop))
                if split=="test":
                    # Swap actual weighted source messages in both directions; hold other messages fixed.
                    for receiver,donor in ((a,b),(b,a)):
                        for route,variable in (("stop_marker","E"),("successor","j")):
                            l,off=selection[route]; q=receiver.q
                            er=q+receiver.values[variable]+off
                            ed=donor.q+donor.values[variable]+off
                            if not (0<=er<=q and 0<=ed<=donor.q):continue
                            wr,vr=tr.attention(l,q);wd,vd=tr.attention(l,donor.q)
                            change=wd[ed]*vd[ed]-wr[er]*vr[er]
                            node=t[b.q+1]; sign=1 if donor is a else -1
                            def effect(dx):
                                log=tr.rerun(l,q,dx)-tr.logits[q]
                                return float(sign*(log[bar]-log[node]))
                            interventions.append(dict(g=g,q=q,route=route,change=effect(change),
                                control=effect(wd[max(0,ed-1)]*vd[max(0,ed-1)]-wr[max(0,er-1)]*vr[max(0,er-1)]),
                                rank_gap=abs(a.values["rank"]-b.values["rank"]),len_gap=abs(a.values["stack_len"]-b.values["stack_len"])))
    result={}
    for loc in ("receiver","old_bar","old_item"):
        best=None
        for off in ([0] if loc=="receiver" else offsets):
            def load_rows(s):
                group=[r for r in banks[s] if r[3:5]==(loc,off)]
                return torch.stack([r[5] for r in group]).float(),torch.tensor([r[6] for r in group]).float(),group
            x,y,rs=load_rows("train"); freq=Counter(r[0] for r in rs)
            probe=fit(x,y[:,None],torch.tensor([1/freq[r[0]] for r in rs]))
            v,vy,_=load_rows("val"); acc=((probe(v).squeeze(-1)>=.5)==vy).float().mean(1)
            layer=int(acc.argmax()); score=float(acc[layer])
            if best is None or score>best[0]:best=(score,layer,off,probe)
        score,l,off,probe=best
        x,y,rs=load_rows("test");pred=probe(x)[l,:,0]>=.5
        result[loc]=dict(site=sites[l],offset=off,val=score,correct=int((pred==y).sum()),n=len(y),graphs=len({r[0] for r in rs}))
    return dict(readouts=result,interventions=interventions)

def edge(seed,proto):
    cfg,tok,m,prior=load(proto,seed)
    l,off=json.loads((prior/"selection.json").read_text())["edge_read"]
    used=set(json.loads((prior/"test_graphs.json").read_text()))
    counts=Counter(); cases=[]
    for g,row,adj,src,dst in corpus(cfg,tok,proto,"test",96,used):
        counts["graphs"]+=1
        full,error=free_prefix(m,row,adj,src,dst,tok,proto)
        if error is None or error[2]!="illegal":continue
        counts["first_illegal"]+=1
        q,z,_=error
        ev=next((e for e in annotate(full,tok,proto) if e.q==q and e.candidates),None)
        if ev is None:continue
        counts["candidate_step"]+=1
        available=list(v for v in ev.candidates if v in ev.values["remaining"] and v not in ev.values["printed"])
        if len(available)<2:continue
        counts["multi_remaining"]+=1
        if z not in row.meta["node_token"] or z in ev.values["neighbor"]:continue
        counts["non_neighbor"]+=1
        tr=Trace(m,torch.tensor([full.tokens[:q+1]])); assert int(tr.logits[q].argmax())==z
        w,v=tr.attention(l,q); pair=available[:2]
        js=[next(j for j in ev.edges if full.tokens[j]==target)+off for target in pair]
        unrelated=[j+off for j in range(2,row.prompt_len-4,3) if full.tokens[j-1]!=ev.parent and 0<=j+off<=q and j+off not in js]
        def delta(indices):
            change=-(w[indices,None]*v[indices]).sum(0)
            diff=tr.rerun(l,q,change)-tr.logits[q]
            return float(diff[z]-diff[pair].mean())
        a,b,both,control=map(delta,([js[0]],[js[1]],js,unrelated[:2]))
        cases.append(dict(graph=g,q=q,z=z,parent=ev.parent,pair=pair,a=a,b=b,both=both,control=control,interaction=both-a-b))
    return dict(layer=l+1,offset=off,counts=dict(counts),cases=cases)

if __name__=="__main__":
    torch.set_num_threads(2)
    with torch.inference_mode():
        for phase in sys.argv[1:]:
            for seed in (0,1):
                for proto in (("dfs_nodes","dfs_state") if phase=="edge" else ("",)):
                    result=node(seed) if phase=="node" else state(seed) if phase=="state" else edge(seed,proto)
                    path=out/f"{phase}{proto}_s{seed}.json"
                    path.write_text(json.dumps(result))
                    print(path.name,flush=True)

