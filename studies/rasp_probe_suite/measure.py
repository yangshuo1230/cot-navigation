from collections import defaultdict
import math
import random
import torch
from cot_navigation.models.attention import apply_rope


class Trace:
    def __init__(self,model,tokens):
        self.model=model
        self.tokens=tokens
        self.pre=[]
        self.delta=[]
        self.post=[]
        hooks=[]
        for b in model.blocks:
            hooks.append(b.register_forward_pre_hook(lambda m,args:self.pre.append(args[0][0])))
            hooks.append(b.attn.register_forward_hook(lambda m,args,out:self.delta.append(out[0][0])))
            hooks.append(b.register_forward_hook(lambda m,args,out:self.post.append(out[0][0])))
        try:
            self.logits=model(tokens)[0]
        finally:
            for h in hooks:
                h.remove()
        self.features=[self.pre[0]]
        self.qkv=[]
        pos=torch.arange(tokens.shape[1],device=tokens.device)[None]
        for i,b in enumerate(model.blocks):
            self.features.extend((self.delta[i],self.pre[i]+self.delta[i],self.post[i]))
            q,k,v=b.attn.qkv(b.norm1(self.pre[i])).chunk(3,dim=-1)
            self.qkv.append((apply_rope(q[None,None],pos,b.attn.rope_base)[0,0],
                             apply_rope(k[None,None],pos,b.attn.rope_base)[0,0],
                             b.attn.proj(v)))

    def x(self,i):
        return torch.stack([x[i] for x in self.features])

    def attention(self,i,q):
        Q,K,V=self.qkv[i]
        return (K[:q+1]@Q[q]/math.sqrt(K.shape[-1])).softmax(0),V

    def rerun(self,layer,q,change):
        def patch(m,args,out):
            updated=out[0].clone()
            updated[0,q]+=change
            return updated,out[1]
        h=self.model.blocks[layer].attn.register_forward_hook(patch)
        try:
            return self.model(self.tokens[:,:q+1])[0,-1]
        finally:
            h.remove()


def selected(events,rng,cap,first_error):
    groups=defaultdict(list)
    for e in events:
        groups[e.phase].append(e)
    out=[]
    for group in groups.values():
        subset=rng.sample(group,min(cap,len(group)))
        for condition in (lambda e:e.values.get("multiple_ancestors") and e.phase=="backtrack",
                          lambda e:len(e.candidates)>=2 and len(e.values.get("remaining",()))>=2,
                          lambda e:e.values.get("stop") and e.phase=="stack"):
            eligible=[e for e in group if condition(e)]
            if eligible and not any(condition(e) for e in subset):
                subset.append(rng.choice(eligible))
        if first_error is not None:
            subset.extend(e for e in group if e.q==first_error and all(e is not s for s in subset))
        out.extend(subset)
    return out


def measure(trace,events,row,bank,graph,rng,offsets,cap,error,split,route_rows,interventions,layer_choices,donors):
    t,p=row.tokens,row.prompt_len
    maxq=len(trace.logits)-1
    anchors=list(range(2,p-4,3))
    for j in rng.sample(anchors,min(cap*2,len(anchors))):
        for off in offsets:
            u=j+off
            if 0<=u<=maxq:
                bank.add(trace.x(u),{f"C1_source_{off}":t[j-1],f"C1_destination_{off}":t[j]},graph,"edge")
    # Counterfactual binding control: exchange two sources while preserving the
    # edge multiset of endpoint identities and the known topological ordering.
    topo={v:i for i,v in enumerate(row.meta["node_token"])}
    pairs={(t[j-1],t[j]) for j in anchors}
    for _ in range(60):
        a,b=rng.sample(anchors,2)
        u,v=t[a-1],t[a]
        s,d=t[b-1],t[b]
        if u==s or v==d or topo[s]>=topo[v] or topo[u]>=topo[d] or (s,v) in pairs or (u,d) in pairs:
            continue
        prefix=trace.tokens[:,:p].clone()
        prefix[0,a-1],prefix[0,b-1]=s,u
        changed=Trace(trace.model,prefix)
        for off in offsets:
            if 0<=a+off<p:
                key=f"C1_repair_{off}"
                bank.add(trace.x(a+off),{key:u},graph,"original")
                bank.add(changed.x(a+off),{key:s},graph,"swapped")
        break
    sample=selected([e for e in events if e.q<=maxq],rng,cap,error[0] if error else None)
    for e in sample:
        q=e.q
        labels=dict(e.values)
        labels.update(position=q,visible_token=t[q])
        for key in ("j","E"):
            if key in labels:
                labels[key+"_absolute"]=q+labels[key]
        if "stop" in labels and "raw_content" in labels:
            labels["stop_vs_copy"]=labels["stop"]
        for field in ("stack_slots","visited_slots"):
            slots=labels.pop(field,{})
            for k,value in slots.items():
                # Per-slot categorical prediction, retaining printed/unprinted state.
                labels[f"{field}_{k}"]=value
                if e.phase==field.split("_")[0]:
                    suffix="printed" if k<e.values["rank"] else "unprinted"
                    labels[f"{field}_{k}_{suffix}"]=value
        if "candidate" in labels:
            # Balanced hard contrasts; candidate-specific class outputs score the
            # same identities across all four neighbor x seen cells.
            labels["neighbor_and_seen"]=labels["neighbor"] & labels["seen"]
            labels["seen_non_neighbor"]=labels["seen"]-labels["neighbor"]
        if e.phase in ("backtrack","expand"):
            labels["baseline_last_parent_correct"]=(t[q]==e.parent)
            labels["parent_"+e.phase+("_multi" if labels["multiple_ancestors"] else "_single")]=e.parent
        x=trace.x(q)
        # Literal input and absolute-position baselines are fitted in the same head family.
        bank.add(x,labels,graph,e.phase,1/sum(z.phase==e.phase for z in sample))
        bank.controls[len(bank.features)-1]=(t[q],q//8,(q-p+1)//8)
        if split in ("test","free") and len(e.candidates)>=2:
            pred=int(trace.logits[q].argmax())
            wrong=sorted(set(row.meta["node_token"])-e.values["neighbor"])
            if wrong:
                z=max(wrong,key=lambda v:float(trace.logits[q,v]))
                ids=list(dict.fromkeys([*e.candidates[:2],z,e.parent]))
                bank.cases[len(bank.features)-1]=dict(graph=graph,q=q,phase=e.phase,nodes=ids,
                    native=[float(trace.logits[q,v]) for v in ids],prediction=pred,
                    first_error=bool(error and error[0]==q and error[2]=="illegal"))
        if not e.routes:
            continue
        aw=[trace.attention(i,q) for i in range(len(trace.qkv))]
        # Verify the decomposition used by causal edits against the native head.
        if not interventions.get(("verified",graph,False)):
            for layer,(weights,values) in enumerate(aw):
                torch.testing.assert_close(weights@values[:q+1],trace.delta[layer][q],rtol=.005,atol=.002)
            interventions["verified",graph,False]={"decomposition_checked":True}
        for route,source in e.routes.items():
            src=sorted(set(source))
            if not src:
                continue
            assert min(src)>=0 and max(src)<=q
            for off in offsets:
                js=sorted({j+off for j in src if 0<=j+off<=q})
                if not js:
                    continue
                mass=[float(w[js].sum()) for w,_ in aw]
                ranks=[float(torch.isin(w.topk(len(js)).indices,torch.tensor(js,device=w.device)).float().mean()) for w,_ in aw]
                route_rows.append((graph,e.phase,route,off,mass,ranks))
            # Paired learned selector: same receiver, candidate of same visible role/token when available.
            j=rng.choice(src)
            bad=[k for k in range(q+1) if k not in src and t[k]==t[j]]
            if not bad:
                bad=[k for k in range(q+1) if k not in src]
            if bad:
                for k,valid in ((j,True),(rng.choice(bad),False)):
                    bank.add(x*trace.x(k),{"route_"+route:valid},graph,e.phase)
            if route in ("stack_close","successor","stop_marker","old_arg","first_candidate","target"):
                field={"stack_close":"current","successor":"next_token","stop_marker":"stop",
                       "old_arg":"old_arg","first_candidate":"first_candidate","target":"target"}[route]
                if field in e.values:
                    for off in offsets:
                        if 0<=j+off<=q:
                            bank.add(trace.x(j+off),{f"source_{route}_{off}":e.values[field]},graph,e.phase)
        if e.edges:
            j=rng.choice(e.edges)
            vals=torch.stack([v[j] for _,v in aw])
            contrib=torch.stack([w[j]*v[j] for w,v in aw])
            # Replicate the source metric across residual-site slots for common storage;
            # only the corresponding layer is interpretable, as stated in metadata.
            def align(a):
                return torch.cat((torch.zeros_like(a[:1]),a.repeat_interleave(3,dim=0)))
            bank.add(align(vals),{"C3_value_destination":t[j]},graph,e.phase)
            bank.add(align(contrib),{"C3_contribution_destination":t[j]},graph,e.phase)
        if split not in ("test","free") or not layer_choices:
            continue
        routes=[r for r in ("edge_read","stop_marker","parent","successor") if e.routes.get(r)]
        for r in routes:
            if r not in layer_choices:
                continue
            failure=bool(error and error[0]==q and error[2]=="illegal")
            category=(graph,r+("_free" if split=="free" else ""),failure)
            if category in interventions:
                continue
            layer,off=layer_choices[r]
            w,v=aw[layer]
            predicted=int(trace.logits[q].argmax())
            targets=list(dict.fromkeys(t[j] for j in e.edges if t[j] in e.candidates))
            if r=="edge_read":
                if len(targets)<2:
                    continue
                if failure and (predicted in e.values.get("neighbor",set()) or predicted not in row.meta["node_token"]):
                    continue
                js=[next(j for j in e.edges if t[j]==target)+off for target in targets[:2]]
            else:
                js=[e.routes[r][0]+off]
            if any(j<0 or j>q for j in js):
                continue
            z=predicted if predicted not in targets else next((k for k in row.meta["node_token"] if k not in e.values.get("neighbor",set()) and k not in targets),0)
            correct=targets[:2] if r=="edge_read" else [t[q+1]]
            if z in correct:
                z=int(trace.logits[q].masked_fill(torch.arange(len(trace.logits[q]),device=w.device)==z,-torch.inf).argmax())
            def margin(log):
                return float(log[z]-log[correct].mean())
            baseline=margin(trace.logits[q])
            controls=[k for k in range(q+1) if k not in js and k not in e.routes[r]]
            conditions={"single_"+str(a):[j] for a,j in enumerate(js)}
            conditions["joint"]=js
            if len(controls)>=len(js):
                conditions["unrelated"]=rng.sample(controls,len(js))
            changes={}
            for key,indices in conditions.items():
                diff=-(w[indices,None]*v[indices]).sum(0)
                changes[key]=margin(trace.rerun(layer,q,diff))-baseline
            signed={}
            if r=="edge_read" and e.routes.get("visited"):
                # Opposite source roles for the SAME visited neighbor identity.
                for j in anchors:
                    node=t[j]
                    if t[j-1]!=e.parent or node not in e.values["seen"]:
                        continue
                    vis_pos=next((h for h in e.routes["visited"] if t[h]==node),None)
                    ep=j+off
                    vp=vis_pos+layer_choices.get("visited",(layer,0))[1] if vis_pos is not None else -1
                    if not(0<=ep<=q and 0<=vp<=q):
                        continue
                    for role,k in (("edge",ep),("visited",vp)):
                        delta=trace.rerun(layer,q,-w[k]*v[k])-trace.logits[q]
                        signed[role]=float(delta[node]-delta[correct].mean())
                    break
            interventions[category]=dict(phase=e.phase,q=q,split=split,layer=layer+1,offset=off,
                prediction=predicted,z=z,correct=correct,baseline=baseline,changes=changes,
                signed_role_effect=signed,interaction=changes["joint"]-changes["single_0"]-changes["single_1"] if len(js)==2 else None)
    if split in ("test","free"):
        valid=[e for e in events if e.q<=maxq]
        if "parent" in layer_choices:
            layer,_=layer_choices["parent"]
            pool=donors[split]
            for a in valid:
                if a.phase!="backtrack" or not a.candidates:
                    continue
                prior=[d for d in pool if d[0]!=graph and d[1]==t[a.q] and d[2]!=a.parent
                       and not set(a.candidates).intersection(d[3])]
                if prior:
                    g,_,par,cs,activation=prior[0]
                    diff=activation-trace.delta[layer][a.q]
                    def shift(change):
                        log=trace.rerun(layer,a.q,change)-trace.logits[a.q]
                        return float(log[list(cs)].mean()-log[list(a.candidates)].mean())
                    interventions[graph,"matched_parent",split=="free"]=dict(q=a.q,donor_graph=g,
                        donor_parent=par,original_parent=a.parent,delta=shift(diff),sham=shift(diff*0),
                        permuted_control=shift(diff.roll(len(diff)//2)),split=split)
                    break
            pool.extend((graph,t[a.q],a.parent,a.candidates,trace.delta[layer][a.q].clone())
                        for a in valid if a.phase=="backtrack" and a.candidates)
        for route,phase in (("parent","backtrack"),("successor","stack"),("successor","visited")):
            if route not in layer_choices:
                continue
            layer,_=layer_choices[route]
            pairs=[]
            pool=[e for e in valid if e.phase==phase]
            for a in pool:
                for b in pool:
                    if b.q>=a.q or t[a.q]!=t[b.q]:
                        continue
                    if phase=="backtrack":
                        if len(a.candidates)==0 or len(b.candidates)==0 or a.parent==b.parent or set(a.candidates)&set(b.candidates):
                            continue
                        desired=b.candidates[0]
                    else:
                        if a.values["close"]==b.values["close"] or t[b.q+1]==t[a.q+1]:
                            continue
                        desired=t[b.q+1]
                    pairs.append((a,b,desired))
                    break
                if pairs:
                    break
            for a,b,desired in pairs:
                diff=trace.delta[layer][b.q]-trace.delta[layer][a.q]
                base=trace.logits[a.q]
                gold=t[a.q+1]
                def effect(delta):
                    log=trace.rerun(layer,a.q,delta)
                    return float((log[desired]-log[gold])-(base[desired]-base[gold]))
                sham=effect(torch.zeros_like(diff))
                assert abs(sham)<.02
                interventions[graph,"donor_"+phase,split=="free"]=dict(q=a.q,donor=b.q,
                    desired=desired,original=gold,delta=effect(diff),sham=sham,
                    permuted_control=effect(diff.roll(len(diff)//2)),layer=layer+1,split=split)
