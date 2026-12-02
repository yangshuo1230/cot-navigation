"""Fit train-only standardized linear ridge probes. Select sites on validation."""
from collections import defaultdict
import numpy as np
import torch


class Bank:
    def __init__(self):
        self.features=[]
        self.tasks=defaultdict(list)
        self.meta=[]
        self.cases={}
        self.controls={}

    def add(self,x,labels,graph,phase,weight=1):
        idx=len(self.features)
        self.features.append(x.detach().cpu().half())
        self.meta.append((graph,phase,weight))
        for name,value in labels.items():
            if value is not None:
                self.tasks[name].append((idx,value))


def encode(values,kind,classes):
    y=torch.zeros(len(values),len(classes))
    idx={v:i for i,v in enumerate(classes)}
    for r,value in enumerate(values):
        if kind=="set":
            for v in value:
                if v in idx:
                    y[r,idx[v]]=1
        elif kind=="dict":
            for k,v in value.items():
                if k in idx:
                    y[r,idx[k]]=v
        elif kind=="number":
            y[r,0]=value
        elif value in idx:
            y[r,idx[value]]=1
    return y


NUMERIC={"j","E","j_absolute","E_absolute","position","boundary_distance","rank","record","visit_index","edges","node_count",
         "edge_count","bar_count","stack_len","visited_len","best_time"}


def metrics(pred,y,kind):
    if kind=="number":
        return {"negative_mae":-float((pred-y).abs().mean())}
    if kind=="dict":
        mask=y!=0
        if not mask.any():
            return {}
        if pred.shape[1]>1:
            diff=y[:,1:]-y[:,:-1]
            valid=mask[:,1:]&mask[:,:-1]&(diff!=0)
        result={"negative_mae":-float((pred[mask]-y[mask]).abs().mean())}
        if pred.shape[1]>1 and valid.any():
            result["pair_order"]=float(((pred[:,1:]-pred[:,:-1])[valid]*diff[valid]>0).float().mean())
        return result
    if kind=="set":
        mask=y.bool()
        if not mask.any():
            return {}
        rank=pred.argsort(descending=True).argsort()
        scores,order=pred.flatten().sort(descending=True)
        tp=y.flatten()[order].cumsum(0)
        ends=torch.cat((torch.where(scores[:-1]!=scores[1:])[0],torch.tensor([len(scores)-1])))
        increments=torch.diff(tp[ends],prepend=torch.zeros(1))
        ap=((tp[ends]/(ends+1))*increments).sum()/tp[-1]
        return {"ap":float(ap),
                "exact_known_k":float(((rank<mask.sum(1,keepdim=True))==mask).all(1).float().mean()),
                "exact_threshold":float(((pred>.5)==mask).all(1).float().mean())}
    ok=y.gather(1,pred.argmax(1,keepdim=True)).flatten()
    return {"top1":float(ok.mean())}


def fit(banks,sites):
    pack={split:torch.stack(b.features).float() for split,b in banks.items() if b.features}
    results={}
    for name,train in banks["train"].tasks.items():
        vals=[y for _,y in train]
        sample=vals[0]
        kind="set" if isinstance(sample,set) else "dict" if isinstance(sample,dict) else "number" if name in NUMERIC else "class"
        classes=(sorted(set().union(*(set(v) for v in vals))) if kind in ("set","dict")
                 else [0] if kind=="number" else sorted(set(vals)))
        if kind=="set":
            classes=list(range(272))
        if kind=="dict" and name in ("time","priorities"):
            classes=list(range(272))
        if not classes:
            continue
        d={}
        for split,x in pack.items():
            entries=banks[split].tasks.get(name,[])
            if entries:
                indices,values=zip(*entries)
                d[split]=(x[list(indices)],encode(values,kind,classes),
                          torch.tensor([banks[split].meta[i][2] for i in indices],dtype=torch.float))
        if not {"train","val","test"}<=d.keys():
            results[name]={"counts":{s:len(v[1]) for s,v in d.items()},"status":"insufficient_split"}
            continue
        x,y,w=d["train"]
        graph_keys=[banks["train"].meta[i][0] for i,_ in train]
        totals=defaultdict(float)
        for graph,weight in zip(graph_keys,w.tolist()):
            totals[graph]+=weight
        w=w/torch.tensor([totals[g] for g in graph_keys])
        w=w/w.sum()
        mean=(x*w[:,None,None]).sum(0)
        x=x-mean
        scale=(x.square()*w[:,None,None]).sum(0).sqrt().clamp_min(1e-3)
        x=x/scale
        intercept=w@y
        xt=x.permute(1,2,0)*w
        gram=xt@x.transpose(0,1)
        coef=torch.linalg.solve(gram+.05*torch.eye(gram.shape[-1]),xt@(y-intercept))
        reports={}
        for split,(test,gold,_) in d.items():
            if split=="train":
                continue
            pred=((test-mean)/scale).transpose(0,1)@coef+intercept
            reports[split]=[metrics(z,gold,kind) for z in pred]
        key=next(iter(next((r for r in reports["val"] if r),{})),None)
        winner=max(range(len(sites)),key=lambda i:reports["val"][i].get(key,-np.inf))
        idx=[i for i,_ in banks["test"].tasks[name]]
        selected=((d["test"][0][:,winner]-mean[winner])/scale[winner])@coef[winner]+intercept
        gold=d["test"][1]
        meta=[banks["test"].meta[i] for i in idx]
        def panel(groups):
            panel_scores={}
            for group,indices in groups.items():
                panel_scores[group]=metrics(selected[indices],gold[indices],kind)
            return panel_scores
        graphs,phases=defaultdict(list),defaultdict(list)
        for i,(g,p,_) in enumerate(meta):
            graphs[g].append(i)
            phases[p].append(i)
        graph_scores=[m[key] for m in panel(graphs).values() if key in m]
        ci=None
        control_reports={}
        train_idx=[i for i,_ in train]
        if all(i in banks["train"].controls for i in train_idx) and all(i in banks["test"].controls for i in idx):
            for c,key_name in enumerate(("literal","position_bin","prefix_length_bin")):
                lookup=defaultdict(list)
                for k,i in enumerate(train_idx):
                    lookup[banks["train"].controls[i][c]].append(k)
                lookup={a:y[ks].mean(0) for a,ks in lookup.items()}
                base=torch.stack([lookup.get(banks["test"].controls[i][c],intercept) for i in idx])
                control_reports[key_name]=metrics(base,gold,kind)
        if len(graph_scores)>1:
            boot=np.random.default_rng(211).choice(graph_scores,(500,len(graph_scores))).mean(1)
            ci=np.quantile(boot,[.025,.975]).tolist()
        cases=[]
        if name in ("candidate","neighbor","remaining","seen","parent","current"):
            for sp in ("test","free"):
                if sp not in d:
                    continue
                for k,(index,_) in enumerate(banks[sp].tasks[name]):
                    case=banks[sp].cases.get(index)
                    if not case:
                        continue
                    raw=((d[sp][0][k]-mean)/scale).permute(0,1).unsqueeze(1).bmm(coef).squeeze(1)+intercept
                    ids={v:classes.index(v) for v in case["nodes"] if v in classes}
                    cases.append(dict(**case,split=sp,
                                      scores={str(v):raw[:,j].tolist() for v,j in ids.items()}))
        results[name]={"counts":{s:len(v[1]) for s,v in d.items()},"validation_site":sites[winner],
                       "scores":reports,"test_phase":panel(phases),"graph_mean_ci95":ci,
                       "train_mean_baseline":metrics(intercept.expand_as(gold),gold,kind),"controls":control_reports,
                       "cases":cases,"status":"fit","single_training_value":len(classes)==1 and kind=="class"}
    return results
