"""Matched progress, action and branch controls; consumes the supplement panels."""
import json
from collections import defaultdict,Counter
import torch
from supplement import load,corpus,Trace,annotate,sites,out,fit,free_prefix

def state_controls(seed):
    cfg,tok,m,_=load("dfs_state",seed);used=set();data=defaultdict(lambda:defaultdict(list))
    for split,count in (("train",64),("val",24),("test",64)):
        for g,row,adj,src,dst in corpus(cfg,tok,"dfs_state",split,count,used):
            t=row.tokens; es=annotate(row,tok,"dfs_state");tr=Trace(m,torch.tensor([t[:-1]]))
            def record(task,e,y,v=None):
                x=tr.x(e.q)
                if v is not None:x=x*m.embed.weight[v]
                data[task][split].append((g,x.half(),y))
            groups=defaultdict(list)
            for e in es:
                if e.phase=="action":
                    action=e.values["action"]
                    if not e.values["has_candidate"] and action in ("POP","EXHAUST"):
                        record("POP_vs_EXHAUST",e,action=="EXHAUST")
                    if e.values["has_candidate"] and action in ("PUSH","FOUND"):
                        record("FOUND_vs_PUSH",e,action=="FOUND")
                if e.phase=="candidates":
                    groups[e.values["record"]].append(e)
            for group in groups.values():
                if len(group)<3:continue
                a,b,c=group[:3];v=a.candidates[0]
                # The last printed node at c differs from v; v remains a member.
                assert v not in a.values["printed"] and v in c.values["printed"] and t[c.q]!=v
                for e in (a,c):
                    record("remaining_same_v",e,v in e.values["remaining"],v)
                    decoy=next(n for n in row.meta["node_token"] if n not in e.values["neighbor"])
                    record("complete_member",e,True,v);record("complete_member",e,False,decoy)
                break
            for group in groups.values():
                if len(group)<4:continue
                start=group[0].q+1
                v,w,x=group[0].candidates[:3]
                for prior in (v,w):
                    seq=t[:start]+[prior,x]
                    alt=Trace(m,torch.tensor([seq]))
                    data["remaining_matched_cursor"][split].append((g,(alt.x(-1)*m.embed.weight[v]).half(),prior!=v))
                break
            pop=[e for e in es if e.phase=="stack" and e.values.get("stop")]
            visits=[e for e in es if e.phase=="visited" and e.values.get("old_action")=="POP" and not e.values["close"]]
            for e in pop:
                v=next((z for z in visits if t[z.q]==t[e.q] and z.values["record"]==e.values["record"]),None)
                if v:
                    record("POP_stack_vs_POP_visited",e,True);record("POP_stack_vs_POP_visited",v,False)
                    break
            if split=="train" and not any(e.phase=="action" and e.values["action"]=="EXHAUST" for e in es):
                # Additional legal negative query on the same training graph; the
                # primary train shard can contain only reachable queries.
                from cot_navigation.protocols.render import render_task
                names=row.meta["node_token"];prompt=t[:row.prompt_len].copy()
                seen={src};queue=[src]
                for u in queue:
                    for v in adj[u]:
                        if v not in seen:seen.add(v);queue.append(v)
                dst=next((i for i in range(len(names)) if i not in seen),None)
                if dst is not None:
                    prompt[-2]=names[dst]
                    neg=render_task(tok,"dfs_state",0,prompt,adj,src,dst,names)
                    if len(neg.tokens)<=4096:
                        tr=Trace(m,torch.tensor([neg.tokens[:-1]]))
                        action=next(e for e in annotate(neg,tok,"dfs_state") if e.phase=="action" and e.values["action"]=="EXHAUST")
                        record("POP_vs_EXHAUST",action,True)
    res={}
    for name,splits in data.items():
        counts={s:dict(Counter(int(y) for _,_,y in rows)) for s,rows in splits.items()}
        if any(len(counts.get(s,{}))!=2 for s in ("train","val","test")):
            res[name]=dict(counts=counts,status="insufficient");continue
        def design(split):
            rows=splits[split]
            return torch.stack([x for g,x,y in rows]).float(),torch.tensor([y for g,x,y in rows]).float()
        x,y=design("train")
        clf=fit(x,y[:,None],torch.where(y>0,1/y.sum(),1/(1-y).sum()))
        metrics={}
        for s in ("val","test"):
            x,y=design(s);pred=clf(x).squeeze(-1)>=.5
            rates=torch.stack([(pred[:,y==z]==z).float().mean(1) for z in (0,1)])
            if s=="val":site=int(rates.mean(0).argmax())
            metrics[s]=rates[:,site].tolist()
        res[name]=dict(counts=counts,site=sites[site],metrics=metrics)
    return res

def correct_edges(seed,proto):
    cfg,tok,m,prior=load(proto,seed)
    casefile=json.loads((out/f"edge{proto}_s{seed}.json").read_text())
    cases={r["graph"]:r for r in casefile["cases"]}
    l,off=casefile["layer"]-1,casefile["offset"]
    used=set(json.loads((prior/"test_graphs.json").read_text()));matches=[]
    for g,row,adj,src,dst in corpus(cfg,tok,proto,"test",96,used):
        if g not in cases:continue
        c=cases[g];z=c["z"];bad=c["q"]
        full,err=free_prefix(m,row,adj,src,dst,tok,proto);assert err[:2]==(bad,z)
        es=annotate(full,tok,proto);t=full.tokens
        def candidates(e):
            return [v for v in e.candidates if v in e.values["remaining"]]
        fail=next(e for e in es if e.q==bad and e.candidates)
        pool=[e for e in es if e.q<bad and e.phase==fail.phase and len(candidates(e))>=2 and
              z not in e.values["neighbor"] and t[e.q+1] in candidates(e)]
        if not pool:continue
        e=min(pool,key=lambda e:(abs(len(candidates(e))-len(candidates(fail))),bad-e.q))
        tr=Trace(m,torch.tensor([t[:e.q+1]])); assert int(tr.logits[-1].argmax())==t[e.q+1]
        pair=candidates(e)[:2]; js=[next(j for j in e.edges if t[j]==target)+off for target in pair]
        w,v=tr.attention(l,e.q)
        def delta(idx):
            diff=tr.rerun(l,e.q,-(w[idx,None]*v[idx]).sum(0))-tr.logits[e.q]
            return float(diff[z]-diff[pair].mean())
        a,b,both=delta(js[:1]),delta(js[1:]),delta(js)
        matches.append(dict(g=g,bad=bad,correct_q=e.q,control=both-a-b,error=c["interaction"]))
    return matches

if __name__=="__main__":
    import sys
    torch.set_num_threads(2)
    with torch.inference_mode():
        for task in sys.argv[1:]:
            for seed in (0,1):
                for proto in (("dfs_nodes","dfs_state") if task=="matched" else ("",)):
                    r=correct_edges(seed,proto) if proto else state_controls(seed)
                    (out/f"{task}{proto}_s{seed}.json").write_text(json.dumps(r))
                    print(task,proto,seed,flush=True)

