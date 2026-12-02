import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

root=Path.cwd()
sys.path.insert(0,str(root/"src"))
from cot_navigation.config import load_config
from cot_navigation.models.transformer import build_model
from cot_navigation.protocols.tokenizer import Tokenizer
from corpus import corpus,free_prefix
from measure import Trace,measure
from oracle import annotate
from readouts import Bank,fit


def save(path,obj):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,allow_nan=False))
    temp.replace(path)


def summarize(rows):
    by_graph=defaultdict(list)
    for graph,phase,route,off,mass,rank in rows:
        by_graph[(route,off,graph)].append([mass,rank])
    groups=defaultdict(list)
    for (r,o,g),data in by_graph.items():
        groups[r,o].append(np.mean(data,axis=0))
    return {f"{r}:{o}":dict(graphs=len(a),mass=np.mean(a,axis=0)[0].tolist(),
                           recall=np.mean(a,axis=0)[1].tolist()) for (r,o),a in groups.items()}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    cp=args.run/"checkpoints/step_01000000.pt"
    cfg=load_config([args.run/"resolved_config.yaml"])
    protocol=args.run.parents[1].name
    assert protocol in ("dfs_state","dfs_nodes")
    tok=Tokenizer.from_config(cfg)
    torch.set_num_threads(2)
    model=build_model(cfg.model,len(tok),tok.pad).eval().requires_grad_(False)
    state=torch.load(cp,map_location="cpu",weights_only=False)
    assert state["step"]==1000000 and cfg.model.heads==1
    model.load_state_dict(state["model"])
    del state
    receipt=dict(run=str(args.run),sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),
                 step=1000000,protocol=protocol,smoke=args.smoke)
    save(out/"loaded.json",receipt)
    (out/"free_errors.jsonl").write_text("")
    sizes=(3,2,2) if args.smoke else (64,24,32)
    banks={s:Bank() for s in ("train","val","test","free")}
    choices={}
    interventions={}
    donors=defaultdict(list)
    used=set()
    sites=["embedding"]+[f"L{i}.{site}" for i in range(1,len(model.blocks)+1)
                          for site in ("head","post_attention","post_mlp")]
    with torch.inference_mode():
        for split,count in zip(("train","val","test"),sizes):
            routes=[]
            free_routes=[]
            graphs=[]
            for n,(graph,row,adj,src,dst) in enumerate(corpus(cfg,tok,protocol,split,count,used)):
                graphs.append(graph)
                for group in ([split,"free"] if split=="test" and n<(1 if args.smoke else 16) else [split]):
                    example,error=(free_prefix(model,row,adj,src,dst,tok,protocol) if group=="free" else (row,None))
                    limit=min(error[0]+1 if error else len(example.tokens)-1,4096)
                    tokens=torch.tensor([example.tokens[:limit]])
                    trace=Trace(model,tokens)
                    if error and error[2]=="illegal":
                        # Independent teacher-forced recomputation of the exact KV decode decision.
                        assert int(trace.logits[error[0]].argmax())==error[1]
                    events=annotate(example,tok,protocol)
                    measure(trace,events,example,banks[group],graph,random.Random(112+n),range(-2,4),
                            2 if args.smoke else 4,error,group,routes if group!= "free" else free_routes,
                            interventions,choices,donors)
                    if error:
                        with (out/"free_errors.jsonl").open("a") as f:
                            f.write(json.dumps([graph,error])+"\n")
                save(out/"progress.json",dict(split=split,graphs=n+1,goal=count))
            save(out/(split+"_graphs.json"),graphs)
            summary=summarize(routes)
            save(out/(split+"_routes.json"),summary)
            if split=="val":
                for key,stat in summary.items():
                    r,o=key.split(":")
                    layer=int(np.argmax(stat["recall"]))
                    best=choices.get(r)
                    score=stat["recall"][layer]
                    if best is None or score>best[2]:
                        choices[r]=(layer,int(o),score)
                choices={r:(l,o) for r,(l,o,s) in choices.items()}
                save(out/"selection.json",choices)
            if free_routes:
                save(out/"free_routes.json",summarize(free_routes))
    save(out/"interventions.json",[dict(graph=r if g=="verified" else g,route="decomposition" if g=="verified" else r,
                                         first_error=f if not r.startswith("donor") and r!="matched_parent" else None,**x)
                                    for (g,r,f),x in interventions.items()])
    result=fit(banks,sites)
    assert "next_token" in result and "C1_source_0" in result
    save(out/"readouts.json",dict(sites=sites,tasks=result))
    save(out/"COMPLETE.json",dict(**receipt,graphs=sizes,tasks=len(result),
                                 fitted=sum(v["status"]=="fit" for v in result.values())))


if __name__=="__main__":
    main()
