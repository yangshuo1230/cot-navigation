"""Frozen simple/L9 position counterfactuals. Run from the remote repository root."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import sys

import torch

sys.path.insert(0, str(Path.cwd()/"studies/n64_behavior_20261125"))
import check as replay
from cot_navigation.evaluation.rollout import generate
from cot_navigation.protocols.clean_audit import audit_clean_trace


def panel(rows):
    rows = list(rows)
    random.Random(20261126).shuffle(rows)
    chosen = []
    used = set()
    labels = Counter()
    for row in rows:
        y = row["label"]
        if row["graph_id"] in used or labels[y] >= 64:
            continue
        chosen.append(row)
        used.add(row["graph_id"])
        labels[y] += 1
    assert labels == {0: 64, 1: 64}
    return sorted(chosen, key=lambda r: r["query_uid"])


def worker(seed, distractor=False, free=False):
    torch.set_num_threads(2)
    jobs = json.loads((replay.ROOT/"manifest.json").read_text())["jobs"]
    job = next(j for j in jobs if j["name"] == f"simple/dfs_nodes/L9/s{seed}/large")
    cfg = replay.load_config([job["config"]])
    tok = replay.Tokenizer.from_config(cfg)
    model = replay.build_model(cfg.model, len(tok), tok.pad).eval().requires_grad_(False)
    model.load_state_dict(torch.load(Path(job["output"])/"checkpoints/milestone_00300000.pt", map_location="cpu",weights_only=False)["model"])
    result = {}
    with torch.inference_mode():
        for n in ((24,48) if distractor else (24,48,64,100)):
            path = replay.ROOT/"evaluations"/job["name"]/f"step_00300000/eval/predictions_test_milestone-simple_n{n}.jsonl"
            rows = panel(map(json.loads,path.open()))
            prompt_len = len(rows[0]["prompt_tokens"])
            graph_len = prompt_len-4
            counts = defaultdict(Counter)
            outcomes=defaultdict(list)
            for start in range(0,len(rows),8):
                batch=rows[start:start+8]
                assert all(len(r["prompt_tokens"])==prompt_len for r in batch)
                seqs=[replay.canonical("dfs_nodes",r["prompt_tokens"],tok) for r in batch]
                if distractor:
                    target_edges = {24:54,48:96}[n]
                    modes = ("native","prefix_minus","prefix_match","prefix_plus","suffix_match")
                else:
                    modes = ("native","shift","span48","span64")
                if free:
                    modes=("native","prefix_match","prefix_plus")
                for mode in modes:
                    inputs = seqs
                    extension = 0
                    if distractor and mode!="native":
                        extra = target_edges - graph_len//3 + {"prefix_minus":-1,"prefix_match":0,"prefix_plus":1,"suffix_match":0}[mode]
                        extension = 3*extra
                        inputs = []
                        for r,seq in zip(batch,seqs):
                            used=set(r["prompt_tokens"])
                            spare=[v for v in range(tok.node_lo,tok.node_lo+tok.n_node_tokens) if v not in used]
                            random.Random(r["query_uid"]).shuffle(spare)
                            chain=[t for j in range(extra) for t in (tok.id("<EDGE>"),spare[j],spare[j+1])]
                            at=graph_len if mode=="suffix_match" else 0
                            inputs.append(seq[:at]+chain+seq[at:])
                    if free:
                        prompts=[seq[:prompt_len+extension] for seq in inputs]
                        gens=generate(model,prompts,"dfs_nodes",tok,cot_margin=cfg.protocol.cot_margin,max_new_tokens=n+2)
                        for r,g,prompt in zip(batch,gens,prompts):
                            adj={tok.node_id(j):[] for j in range(tok.n_node_tokens)}
                            for j in range(0,len(prompt)-4,3):
                                adj[prompt[j+1]].append(prompt[j+2])
                            verdict=audit_clean_trace(g["trace_tokens"],r["label"],"dfs_nodes",adj,prompt[-3],prompt[-2],tok,g["generation_limit_reached"] or g["cot_interrupted"])
                            outcomes[mode].append(int(verdict["valid"]))
                            counts[mode]["legal"]+=int(verdict["valid"])
                            counts[mode]["joint"]+=int(verdict["valid"] and r["label"]==g["pred"])
                            counts[mode]["archive_agreement"]+=int(verdict["valid"]==r["semantic_valid"])
                        continue
                    x=torch.nn.utils.rnn.pad_sequence([torch.tensor(seq) for seq in inputs],batch_first=True,padding_value=tok.pad)
                    pos=torch.arange(x.shape[1],dtype=torch.float32)
                    if mode.startswith("span"):
                        target_graph_len={ "span48":216,"span64":288 }[mode]
                        # Stretch graph coordinates, retaining query and DFS history spacing.
                        coords=torch.where(pos<graph_len,pos*target_graph_len/graph_len,pos+target_graph_len-graph_len)
                    else:
                        coords=pos+(32 if mode=="shift" else 0)
                    pred=model(x,positions=coords[None,:].expand_as(x)).argmax(-1)
                    c=counts[mode]
                    for i,r in enumerate(batch):
                        t=pred[i,prompt_len+extension-1].item()
                        c["start"] += int(t==r["prompt_tokens"][-3])
                        if r["trace_tokens"]:
                            c["archive_nonempty"]+=1
                            c["matches_archive"]+=int(t==r["trace_tokens"][0])
                        if r["label"]==1:
                            assert seqs[i][-1]==r["prompt_tokens"][-2]
                            t_last=pred[i,len(inputs[i])-1].item()
                            c["stop_yes"]+=int(t_last==tok.yes)
                            c["stop_binary"]+=int(t_last in (tok.yes,tok.no))
            result[n]={"names":[r["query_uid"] for r in rows],"counts":counts,"outcomes":outcomes}
    return seed,result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--distractor",action="store_true")
    parser.add_argument("--free",action="store_true")
    args=parser.parse_args()
    assert not args.free or args.distractor
    with ProcessPoolExecutor(max_workers=4) as executor:
        data=dict(executor.map(worker,range(4),[args.distractor]*4,[args.free]*4))
    for n in data[0]:
        assert len({tuple(data[s][n]["names"]) for s in range(4)})==1
    Path(args.output).write_text(json.dumps(data))
