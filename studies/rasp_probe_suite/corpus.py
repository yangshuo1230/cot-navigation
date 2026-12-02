import hashlib
from pathlib import Path

import numpy as np
import torch
from cot_navigation.protocols.render import context_prompt, render_task
from cot_navigation.protocols.dfs import Step
from cot_navigation.protocols.bfs import first_expansion_order
from cot_navigation.protocols.render import render_steps
from cot_navigation.protocols.search_replay import reference
from oracle import annotate


def corpus(cfg, tok, protocol, split, count, used):
    rng = np.random.default_rng(3151)
    for shard in sorted(Path(cfg.data.root, split).glob("*.npz")):
        with np.load(shard) as data:
            for i in rng.permutation(len(data["label"])):
                names = [tok.node_id(int(x)) for x in data["node_token"][i]]
                edges = list(zip(data["edge_src"][i].tolist(), data["edge_dst"][i].tolist()))
                digest = hashlib.sha256(str(sorted((names[u], names[v]) for u,v in edges)).encode()).hexdigest()
                if digest in used:
                    continue
                src, dst = int(data["s_topo"][i]), int(data["t_topo"][i])
                adj = [[] for _ in names]
                for u,v in edges:
                    adj[u].append(v)
                prompt = context_prompt(tok,names,edges,src,dst)
                row = render_task(tok,protocol,int(data["label"][i]),prompt,adj,src,dst,names)
                if len(row.tokens)>4096:
                    continue
                independent = reference(adj,src,dst)
                assert [(list(s.stack),list(s.visited),list(s.cands),s.action,s.arg) for s in row.meta["reference_steps"]]==independent
                used.add(digest)
                yield digest,row,adj,src,dst
                count-=1
                if not count:
                    return
    raise RuntimeError(f"insufficient graphs: {count} missing")


def free_prefix(model,row,adj,src,dst,tok,protocol):
    """Exact greedy prefixes, accepting arbitrary legal candidate order."""
    names=row.meta["node_token"]
    prompt=row.tokens[:row.prompt_len]
    prefix=prompt.copy()
    stack,visited=[src],[src]
    records=[]
    error=None
    cache=model.new_cache(1,next(model.parameters()).device,torch.float32)
    device=next(model.parameters()).device
    prediction=model(torch.tensor([prefix],device=device),cache=cache,cache_mode="prefill")[0,-1].argmax().item()
    def emit(options):
        nonlocal error,prediction
        if error is None and prediction not in options:
            error=(len(prefix)-1,prediction,"illegal")
        value=prediction if error is None else options[0]
        prefix.append(value)
        if error is None and len(prefix)<4096:
            q=torch.tensor([[len(prefix)-1]],device=device)
            prediction=model(torch.tensor([[value]],device=device),positions=q,cache=cache,cache_mode="decode")[0,0].argmax().item()
        elif error is None:
            error=(len(prefix)-1,None,"context_limit")
        return value
    if protocol=="dfs_nodes":
        emit([names[src]])
    while True:
        cur=stack[-1]
        cs=[v for v in adj[cur] if v not in visited]
        action="FOUND" if cur==dst else "PUSH" if cs else "POP" if len(stack)>1 else "EXHAUST"
        if protocol=="dfs_state":
            for field in (stack,visited):
                for v in field:
                    emit([names[v]])
                emit([tok.id("|")])
            ordered=[]
            while len(ordered)<len(cs):
                v=emit([names[x] for x in cs if x not in ordered])
                ordered.append(names.index(v))
            cs=ordered
            emit([tok.id("|")])
            emit([tok.id("<"+action+">")])
        if action=="PUSH":
            arg=names.index(emit([names[cs[0]]] if protocol=="dfs_state" else [names[v] for v in cs]))
            cs=[arg]+[v for v in cs if v!=arg]
        else:
            arg=None
        records.append(Step(cur,tuple(cs),tuple(stack),tuple(visited),action,arg))
        if protocol=="dfs_state":
            emit([tok.id(";")])
        if action in ("FOUND","EXHAUST"):
            break
        if arg is None:
            stack.pop()
        else:
            visited.append(arg)
            stack.append(arg)
    emit([tok.label_id(int(action=="FOUND"))])
    emit([tok.id("<EOS>")])
    import copy
    result=copy.copy(row)
    result.meta=dict(row.meta,reference_steps=records)
    result.tokens=prefix
    result.answer_index=len(prefix)-2
    body=(render_steps(records,names,tok) if protocol=="dfs_state" else
          [names[v] for v in first_expansion_order(records)])
    assert prefix[len(prompt):-2]==body
    return result,error
