"""Score archived free traces and frozen milestones on the same N64 prompts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import random
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path.cwd()/"src"))
from cot_navigation.config import load_config
from cot_navigation.models.transformer import build_model
from cot_navigation.protocols.search_replay import reference
from cot_navigation.protocols.tokenizer import Tokenizer


def add(counts, key, ok):
    counts[key][0] += int(ok)
    counts[key][1] += 1


def graph(prompt):
    adj=defaultdict(list)
    for i in range(0,len(prompt)-4,3):
        adj[prompt[i+1]].append(prompt[i+2])
    return adj,prompt[-3],prompt[-2]


def format_ok(tokens,tok):
    # ID type and record grammar only; node identity and DFS choices are free.
    i=0
    while i<len(tokens):
        for _ in range(3):
            while i<len(tokens) and tok.node_lo<=tokens[i]<tok.node_lo+tok.n_node_tokens:
                i+=1
            if i>=len(tokens) or tokens[i]!=tok.id("|"):return False
            i+=1
        if i>=len(tokens):return False
        act=tokens[i];i+=1
        if act==tok.id("<PUSH>"):
            if i>=len(tokens) or not tok.node_lo<=tokens[i]<tok.node_lo+tok.n_node_tokens:return False
            i+=1
        elif act not in (tok.id("<POP>"),tok.id("<FOUND>"),tok.id("<EXHAUST>")):return False
        if i>=len(tokens) or tokens[i]!=tok.id(";"):return False
        i+=1
        if act in (tok.id("<FOUND>"),tok.id("<EXHAUST>")):return i==len(tokens)
    return False


class BudgetCut(Exception):
    pass


def score(proto,row,tok,counts,tf=None):
    # tf supplies native argmaxes at canonical reference prefixes; in free mode
    # consume actual generated tokens and count fields only through first failure.
    prompt=row["prompt_tokens"];adj,src,dst=graph(prompt)
    tokens=row["trace_tokens"];i=0
    if tf is None and proto=="dfs_state":add(counts,"format",format_ok(tokens,tok))
    def take(allowed,reference_token):
        nonlocal i
        if tf is None and (row.get("first_error") or {}).get("kind")=="budget_termination" and i>=row["first_error"]["token_index0"]:
            raise BudgetCut
        actual=tf[i] if tf is not None else (tokens[i] if i<len(tokens) else None)
        i+=1
        return actual in allowed, reference_token if tf is not None or actual not in allowed else actual

    stack=[src];visited=[src];prev="init"
    if proto=="dfs_nodes":
        ok,_=take([src],src);add(counts,"start",ok)
        if tf is None and not ok:return False
    while True:
        cur=stack[-1];cs=[v for v in adj[cur] if v not in visited]
        act="FOUND" if cur==dst else "PUSH" if cs else "POP" if len(stack)>1 else "EXHAUST"
        if proto=="dfs_state":
            for field,items in (("stack",stack),("visited",visited),("candidates",cs)):
                good=True;remaining=items.copy();printed=[]
                for k in range(len(items)+1):
                    end=k==len(items)
                    allowed=[tok.id("|")] if end else remaining if field=="candidates" else [items[k]]
                    ok,value=take(allowed,allowed[0])
                    good=good and ok
                    if field=="candidates":
                        add(counts,"candidate_close" if end else "candidate_first" if k==0 else "candidate_more",ok)
                        if not end:remaining.remove(value);printed.append(value)
                    if tf is None and not ok:break
                add(counts,field,good)
                sub=("nonempty" if items else "empty") if field=="candidates" else prev
                add(counts,field+"_"+sub,good)
                if tf is None and not good:return False
            at=tok.id("<"+act+">");ok,_=take([at],at)
            add(counts,"action",ok);add(counts,"action_"+act,ok)
            if tf is None and not ok:return False
            if act=="PUSH":
                ok,v=take([printed[0]],printed[0]);add(counts,"argument",ok)
                if tf is None and not ok:return False
            ok,_=take([tok.id(";")],tok.id(";"));add(counts,"semicolon",ok)
            if tf is None and not ok:return False
        elif act=="PUSH":
            phase="forward" if cur==visited[-1] else "backtrack"
            ok,v=take(cs,cs[0]);add(counts,phase,ok)
            add(counts,phase+("_single" if len(cs)==1 else "_multi"),ok)
            if tf is None and not ok:return False
        if act=="PUSH":
            stack.append(v);visited.append(v)
        elif act=="POP":
            stack.pop()
        else:
            if tf is None:return i==len(tokens)
            assert i+1==len(tf)
            add(counts,"answer",tf[i]==tok.label_id(int(act=="FOUND")))
            return True
        prev=act


def canonical(proto,prompt,tok):
    adj,src,dst=graph(prompt);body=[src] if proto=="dfs_nodes" else []
    for stack,vis,cs,act,arg in reference(adj,src,dst):
        if proto=="dfs_state":
            for f in [stack,vis,cs]:body.extend(f);body.append(tok.id("|"))
            body.append(tok.id("<"+act+">"))
            if arg is not None:body.append(arg)
            body.append(tok.id(";"))
        elif arg is not None:body.append(arg)
    return prompt+body


ROOT=Path("outputs/dfs_n64_short300k_20261122")
STEPS=(20000,40000,50000,60000,80000,120000,160000,220000,300000)


def free_counts(rows,proto,tok):
    counts=defaultdict(lambda:[0,0])
    for r in rows:
        try:
            valid=score(proto,r,tok,counts)
        except BudgetCut:
            valid=False
        if valid!=r["semantic_valid"]:
            assert r["budget_terminated"] or (r["first_error"] or {}).get("kind")=="terminal_inconsistent",(r["query_uid"],valid,r["first_error"])
        add(counts,"trace",r["semantic_valid"])
        add(counts,"limited",r["budget_terminated"])
        if not r["reference_budget_exceeded"]:
            add(counts,"trace_ref_fits",r["semantic_valid"])
        if proto=="dfs_state" and not r["budget_terminated"]:
            add(counts,"format_no_budget",format_ok(r["trace_tokens"],tok))
    return dict(counts)


def fingerprint(rows):
    return hashlib.sha256(json.dumps([(r["query_uid"],r["graph_id"],r["label"],r["prompt_tokens"]) for r in rows]).encode()).hexdigest()


def teacher_panel(rows,proto,tok):
    pool=sorted(rows,key=lambda r:r["query_uid"]);random.Random(20261125).shuffle(pool)
    subset=[];graphs=set();counts=[0,0]
    for r in pool:
        y=r["label"]
        if counts[y]>=24 or r["graph_id"] in graphs:continue
        # Use identical questions for both protocols, including the same length filter.
        if len(canonical("dfs_state",r["prompt_tokens"],tok))+2>4096:continue
        t=canonical(proto,r["prompt_tokens"],tok)
        subset.append((r,torch.tensor([t])))
        graphs.add(r["graph_id"]);counts[y]+=1
        if counts==[24,24]:break
    assert counts==[24,24]
    return subset


def job(args):
    entry,out=args;name=entry["name"]
    dest=out/(name.replace("/","__")+".json")
    if dest.exists():return name
    base=Path(entry["output"]);fam,proto,depth,seed,pool=name.split("/")
    cfg=load_config([entry["config"]]);tok=Tokenizer.from_config(cfg)
    model=build_model(cfg.model,len(tok),tok.pad).eval().requires_grad_(False)
    steps={}; panel=None;aux={}
    with torch.inference_mode():
        for step in STEPS:
            path=base/"eval"/(f"predictions_panel_{step:08d}_{fam}_n64_{pool}.jsonl" if step<=40000 else f"predictions_val_{step:08d}.jsonl")
            rows=list(map(json.loads,path.open()))
            assert len(rows)==512 and sum(r["label"] for r in rows)==256
            assert all(r["checkpoint_step"]==step and r["query_uid"].startswith(fam+":n64:") for r in rows)
            fp=fingerprint(rows)
            if panel is None:
                panel=teacher_panel(rows,proto,tok);master=fp
            assert fp==master
            cp=base/"checkpoints"/f"milestone_{step:08d}.pt"
            ck=torch.load(cp,map_location="cpu",weights_only=False)
            assert ck["step"]==step
            model.load_state_dict(ck["model"]);del ck
            teacher=defaultdict(lambda:[0,0])
            for r,t in panel:
                predictions=model(t)[0,len(r["prompt_tokens"])-1:].argmax(-1).tolist()
                score(proto,r,tok,teacher,predictions)
            steps[step]=dict(free=free_counts(rows,proto,tok),teacher=dict(teacher))
        for step,n in [(10000,16),(20000,16),(30000,36),(40000,36)]:
            path=base/"eval"/f"predictions_val_{step:08d}.jsonl"
            rows=list(map(json.loads,path.open()))
            assert len(rows)==512 and all(r["query_uid"].startswith(f"{fam}:n{n}:") and r["checkpoint_step"]==step for r in rows)
            aux[step]=dict(panel=fingerprint(rows),n=n,free=free_counts(rows,proto,tok))
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(name=name,panel=master,teacher_ids=[r["query_uid"] for r,t in panel],steps=steps,aux=aux)))
    tmp.replace(dest)
    return name


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=12)
    parser.add_argument("--only")
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    jobs=json.loads((ROOT/"manifest.json").read_text())["jobs"]
    inputs=[(e,args.output) for e in jobs if not args.only or e["name"]==args.only]
    assert inputs
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in pool.map(job,inputs):print(name,flush=True)


