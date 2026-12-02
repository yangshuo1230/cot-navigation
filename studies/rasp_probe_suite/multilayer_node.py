"""Hard L9 paired ancestor exhaustion: reference prefixes, frozen models."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import torch
from supplement import load,Trace,corpus

HERE=Path(__file__).resolve().parent
def save(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,allow_nan=False))
    tmp.replace(path)

def mine(row):
    """Both decisions require a parent; the same ancestor loses its last child."""
    t,p=row.tokens,row.prompt_len
    adj=defaultdict(set)
    for j in range(2,p-4,3):
        adj[t[j-1]].add(t[j])
    history=t[p:row.answer_index]
    assert len(set(history))==len(history)
    decisions=[]
    for i in range(len(history)-1):
        seen=history[:i+1]; vis=set(seen)
        eligible=[u for u in seen if adj[u]-vis]
        assert eligible and history[i+1] in adj[eligible[-1]]-vis
        decisions.append(dict(q=p+i,ids=seen,eligible=eligible,parent=eligible[-1],vis=vis))
    choices=[]
    for i,b in enumerate(decisions):
        u=b["parent"]; future=adj[u]-b["vis"]
        if len(future)!=1:continue
        v,=future
        assert t[b["q"]+1]==v
        for a in decisions[i+1:]:
            if a["parent"]==a["ids"][-1] or a["q"]==b["q"]+1:continue
            if a["parent"]==u or adj[u]-a["vis"]:continue
            if a["parent"] not in b["eligible"]:continue
            assert v in a["vis"] and v not in b["vis"]
            choices.append((int(b["ids"][-1]==u),a["q"]-b["q"],u,v,b,a))
            break
    picked=[]; used=set()
    for _,__,u,v,b,a in sorted(choices,key=lambda z:z[:4]):
        if any(k in used for k in (a["q"],b["q"])):continue
        picked.append((u,v,b,a));used.update((a["q"],b["q"]))
        if len(picked)==2:break
    return picked,adj

def history_effect(tr,row,u,v,b,a,adj):
    q=a["q"];old=b["q"]+1;t=row.tokens
    alt=sorted(adj[a["parent"]]-a["vis"])
    allowed=[k for k in range(row.prompt_len,q) if k!=old and t[k] not in adj[u] and t[k]!=a["parent"]]
    if not allowed:return None
    # Same token role and nearest possible lag. Positive means old child regained preference.
    ctrl=min(allowed,key=lambda k:(abs(k-old),k))
    result=[]
    for l in range(len(tr.post)):
        w,V=tr.attention(l,q)
        def effect(delta):
            log=tr.rerun(l,q,delta)-tr.logits[q]
            return float(log[v]-log[alt].mean())
        signal=effect(-w[old]*V[old])
        control=effect(-w[ctrl]*V[ctrl])
        if l==0:assert abs(effect(V[old]*0))<.015
        result.append([signal,control])
    return dict(values=result,q=q,source=old,control=ctrl,base=float(tr.logits[q,v]-tr.logits[q,alt].mean()))

def build(m,cfg,tok,prior,smoke):
    used=set();bank={};effects={};manifest={}
    for split,limit in zip(("train","val","test"),(8,5,5) if smoke else (192,48,64)):
        # All previous test panels used the first 128 distinct reference graphs or fewer.
        skip=128 if split=="test" else 0
        rs=[];eff=[];graphs=[]
        for n,(g,row,*_) in enumerate(corpus(cfg,tok,"dfs_nodes",split,limit+skip,used)):
            if n<skip:continue
            graphs.append(g);pairs,adj=mine(row)
            if not pairs:continue
            tr=Trace(m,torch.tensor([row.tokens[:row.answer_index]]))
            h=torch.stack(tr.post,dim=1)
            p=row.prompt_len;idx={v:p+j for j,v in enumerate(row.tokens[p:row.answer_index])}
            for u,v,b,a in pairs:
                for label,e in ((1,b),(0,a)):
                    ids=sorted(e["ids"]);positions=torch.tensor([idx[x] for x in ids]);q=e["q"]
                    assert positions.max()<=q
                    rs.append(dict(g=g,q=q,u=u,v=v,label=label,ids=ids,pos=positions,
                        chosen=ids.index(u),gold=ids.index(e["parent"]),mask=torch.tensor([x in e["eligible"] for x in ids]),
                        H=h[q].clone(),C=h[positions].clone(),embedding=m.embed.weight[ids].clone(),
                        child=m.embed.weight[v].clone(),before_self=(u==b["ids"][-1])))
                if split!="train" and (not eff or eff[-1]["g"]!=g):
                    r=history_effect(tr,row,u,v,b,a,adj)
                    if r:eff.append(dict(g=g,**r))
        assert len(rs)>=2 and all(rs[j]["u"]==rs[j+1]["u"] and rs[j]["g"]==rs[j+1]["g"] for j in range(0,len(rs),2))
        bank[split]=rs;effects[split]=eff;manifest[split]=graphs
    return bank,effects,manifest

def features(r,position,task):
    h=r["H"]
    if task=="seen":
        c=r["child"][None,None,:].expand(1,9,-1)
    elif position=="current":
        c=r["embedding"][:,None,:].expand(-1,9,-1)
    else:
        c=r["C"]
    return torch.cat((c,c*h),-1)

def design(bank,position,task):
    out={}
    for s,rs in bank.items():
        x=[];ys=[];ws=[];bounds=[0];freq=Counter(r["g"] for r in rs)
        for r in rs:
            z=features(r,position,task)
            y=(torch.tensor([1-r["label"]]) if task=="seen" else r["mask"]).float()
            x.append(z);ys.append(y);ws.extend([1/(freq[r["g"]]*len(z))]*len(z));bounds.append(bounds[-1]+len(z))
        out[s]=(torch.cat(x),torch.cat(ys),torch.tensor(ws),bounds)
    return out

def evaluate(scores,rs,bounds,threshold,task):
    output=[]
    for i,r in enumerate(rs):
        s=scores[bounds[i]:bounds[i+1]]; mask=s>=threshold
        k=r["chosen"] if task!="seen" else 0
        label=r["label"] if task!="seen" else 1-r["label"]
        rec=dict(g=r["g"],q=r["q"],u=r["u"],v=r["v"],score=float(s[k]),correct=bool(mask[k]==label),
                 before_self=r["before_self"])
        if task!="seen":
            # Frozen RASP parent rank: latest first-visit time among predicted eligible.
            rec.update(parent=bool(mask.any() and int(r["pos"].masked_fill(~mask,-1).argmax())==r["gold"]),
                       retained=bool(mask[r["gold"]]),tp=int((mask&r["mask"]).sum()),n_pred=int(mask.sum()),n_gold=int(r["mask"].sum()))
        output.append(rec)
    return output

def summary(rows,task):
    pairs=list(zip(rows[::2],rows[1::2]))
    return dict(flip=float(np.mean([a["correct"] and b["correct"] for a,b in pairs])),
                order=float(np.mean([(a["score"]>b["score"] if task!="seen" else a["score"]<b["score"]) for a,b in pairs])),
                parent=float(np.mean([r["parent"] for r in rows])) if task!="seen" else None)

def probe(bank,position,task):
    d=design(bank,position,task)
    X,y,w,_=d["train"];w/=w.sum()
    mu=(X*w[:,None,None]).sum(0); sd=((X-mu).square()*w[:,None,None]).sum(0).sqrt().clamp_min(.001)
    base=w@y
    variants=[("single",[i]) for i in range(9)]+[("early",list(range(3))),("mid",list(range(3,6))),
        ("late",list(range(6,9))),("early_late",[0,1,2,6,7,8]),("concat",list(range(9))),("mean",list(range(9)))]
    winners={}
    for family,layers in variants:
        def make(split):
            z=(d[split][0][:,layers]-mu[layers])/sd[layers]
            return z.mean(1) if family=="mean" else z.flatten(1)
        x=make("train"); xv=make("val")
        # Primal or dual ridge, whichever is smaller.
        A=x*w.sqrt()[:,None]; b=(y-base)*w.sqrt()
        primal=A.shape[1]<=len(A)
        gram=A.T@A if primal else A@A.T
        rhs=A.T@b if primal else b
        for reg in (.03,.3,3.):
            L=torch.linalg.cholesky(gram+reg*torch.eye(len(gram)))
            v=torch.cholesky_solve(rhs[:,None],L).flatten()
            if not primal:v=A.T@v
            logits=xv@v+base
            for threshold in (.25,.4,.5,.6,.75):
                rv=evaluate(logits,bank["val"],d["val"][3],threshold,task)
                met=summary(rv,task)
                score=(met["flip"],met["order"],met["parent"] or 0.)
                if family not in winners or score>winners[family][0]:
                    winners[family]=(score,dict(layers=[l+1 for l in layers],reg=reg,threshold=threshold),
                                     v.clone())
    result={}
    for family,(score,spec,v) in winners.items():
        ls=[l-1 for l in spec["layers"]];z=(d["test"][0][:,ls]-mu[ls])/sd[ls]
        pred=(z.mean(1) if family=="mean" else z.flatten(1))@v+base
        rows=evaluate(pred,bank["test"],d["test"][3],spec["threshold"],task)
        result[family]=dict(spec=spec,validation=score,metrics=summary(rows,task),events=rows)
    return result

def run(seed,smoke,directory):
    cfg,tok,m,prior=load("dfs_nodes",seed)
    bank,eff,graphs=build(m,cfg,tok,prior,smoke)
    assert eff["val"] and eff["test"]
    layer=int(np.argmax(np.mean([np.subtract(*np.array(r["values"]).T) for r in eff["val"]],axis=0)))
    res=dict(seed=seed,smoke=smoke,graphs=graphs,counts={s:len(rs)//2 for s,rs in bank.items()},
             intervention=dict(layer=layer+1,validation=eff["val"],test=eff["test"]))
    for pos,task in (("current","eligibility"),("history","eligibility"),("current","seen")):
        res[pos+"_"+task]=probe(bank,pos,task)
    save(directory/f"s{seed}.json",res)
    return res

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--smoke",action="store_true");args=ap.parse_args()
    directory=HERE/("multi_smoke" if args.smoke else "multi_formal")
    directory.mkdir(exist_ok=True)
    import fcntl
    lock=(directory/"lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if not args.smoke:assert json.loads((HERE/"multi_smoke"/"verified.json").read_text())["code"]==code
    torch.set_num_threads(2)
    with torch.inference_mode():
        old=None
        for seed in (0,1):
            save(directory/"progress.json",dict(pid=os.getpid(),seed=seed,state="running",code=code))
            r=run(seed,args.smoke,directory)
            keys=[(e["g"],e["q"],e["u"],e["v"]) for e in r["history_eligibility"]["single"]["events"]]
            if old is not None:assert old==keys
            old=keys
            print(seed,r["counts"],flush=True)
    save(directory/"verified.json",dict(code=code,seeds=[0,1],test_pairs=len(old)//2))

if __name__=="__main__":
    try: main()
    except Exception: traceback.print_exc();sys.exit(1)
