"""First illegal greedy DFS Node step, with exposure counts on the legal prefix."""
from collections import Counter
from pathlib import Path
import sys

import torch

from common import annotate, panels, save
from corpus import free_prefix


def run(seed):
    tok, model, groups, manifest = panels("dfs_nodes", seed)
    results = []
    for graph,row,adj,src,dst in groups["confirm"]:
        sample,error = free_prefix(model,row,adj,src,dst,tok,"dfs_nodes")
        assert error is None or error[2]=="illegal"
        events = [e for e in annotate(sample,tok,"dfs_nodes") if "next_token" in e.values]
        exposures = Counter()
        failure = None
        for e in events:
            group = e.phase
            if group in ("expand","backtrack"):
                assert len(e.candidates)>0
                group += "_multi" if len(e.candidates)>1 else "_single"
            exposures[group]+=1
            if error and e.q==error[0]:
                pred=error[1]
                assert pred not in (e.candidates or [e.values["next_token"]])
                failure=dict(group=group,q=e.q,choices=len(e.candidates),pred=pred)
                if e.candidates:
                    visited=e.values["visited"]
                    if pred in visited:
                        kind="revisit"
                    elif pred in (tok.label_id(0),tok.label_id(1)):
                        kind="early_answer"
                    elif pred not in row.meta["node_token"]:
                        kind="outside_graph_or_format"
                    elif any(pred in {row.meta["node_token"][x] for x in adj[i]}
                             for i,v in enumerate(row.meta["node_token"]) if v in visited):
                        kind="other_visited_source"
                    else:
                        kind="no_visited_source"
                    failure["kind"]=kind
                break
        assert (failure is None)==(error is None)
        results.append(dict(graph=graph,n=len(adj),exposures=dict(exposures),failure=failure))
    return dict(seed=seed,checkpoint=manifest["checkpoint"],graphs=results)


if __name__=="__main__":
    torch.set_num_threads(2)
    with torch.inference_mode():
        save(Path(sys.argv[2]),run(int(sys.argv[1])))
