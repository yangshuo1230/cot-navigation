"""Clamp downstream writes after removing a single L8 source at the receiver.

Run from the remote repository root with history_v2 on the import path.
Arguments: SEED ARCHIVED_ANCESTOR_RESULT OUTPUT.
"""
from collections import defaultdict
from pathlib import Path
import sys

import torch

from common import Trace, interval, panels, read, save


def read_logits(model, state):
    return model.lm_head(model.final_norm(state))


def source_preferences(model, values, j, k, high, low, seen, t, q, kind):
    # The centered direction before the common final-LN scale. A positive
    # attention weight cannot change the within-vector ranking of output IDs.
    vectors = values[[j,k]]
    centered = vectors - vectors.mean(dim=-1, keepdim=True)
    z = model.lm_head(centered * model.final_norm.weight)

    def more(a, b):
        diff = a[:,None] - b[None,:]
        return float(((diff>0).float()+.5*(diff==0).float()).mean())

    if kind=="child":
        others = sorted(seen - {t[j],t[k],t[q]})
        if not others:
            return {}
        return dict(child_lower_than_seen=more(z[0,others],z[0,high]),
                    control_child_lower_than_seen=more(z[1,others],z[1,high]))
    return dict(winner_own_over_rival=more(z[0,low],z[0,high]),
                rival_own_over_winner=more(z[1,high],z[1,low]))


def paths(trace, q, removals, high, low):
    # Batch the two source removals. Only position q is ever modified.
    model = trace.model
    block8, block9 = model.blocks[-2:]
    clean8 = trace.pre[7][q] + trace.delta[7][q]
    perturbed8 = clean8 - removals
    clean_ff8 = trace.post[7][q] - clean8
    clean_ff9 = trace.post[8][q] - trace.pre[8][q] - trace.delta[8][q]
    positions = torch.arange(q + 1)[None].expand(len(removals), -1)
    result = {}
    for ff8 in (0, 1):
        write8 = block8.ffn(block8.norm2(perturbed8)) if ff8 else clean_ff8
        residual8 = perturbed8 + write8
        prefix = trace.pre[8][:q+1].expand(len(removals), -1, -1).clone()
        prefix[:, q] = residual8
        new_attn = block9.attn(block9.norm1(prefix), positions)[0][:, q]
        for att9 in (0, 1):
            residual9 = residual8 + (new_attn if att9 else trace.delta[8][q])
            for ff9 in (0, 1):
                write9 = block9.ffn(block9.norm2(residual9)) if ff9 else clean_ff9
                z = read_logits(model, residual9 + write9)
                # Difference between removing the relevant and comparator source.
                contrast = z[0] - z[1]
                pos = float(contrast[high].mean())
                neg = float(contrast[low].mean())
                result[f"{ff8}{att9}{ff9}"] = pos - neg
                if ff8 and att9 and ff9:
                    result.update(high=pos, low=neg)
    return result


def run(seed, archive):
    _, model, groups, manifest = panels("dfs_nodes", seed)
    assert manifest["checkpoint"] == archive["checkpoint"] and manifest["graphs"] == archive["graphs"]
    assert len(model.blocks)==9 and model.n_heads==1 and not model.swa_records
    records = defaultdict(list)
    for r in archive["interventions"]["confirm"]:
        if r["legal_base"]:
            records[r["g"]].append(r)
    out = []
    for graph, row, *_ in groups["confirm"]:
        if graph not in records:
            continue
        t, p = row.tokens, row.prompt_len
        adj = defaultdict(set)
        for pos in range(2, p-4, 3):
            adj[t[pos-1]].add(t[pos])
        end = max(r["q"] for r in records[graph]) + 1
        trace = Trace(model, torch.tensor([t[:end]]))
        for r in records[graph]:
            q, j = r["q"], r["j"]
            seen = set(t[p:q+1])
            if r["kind"] == "child":
                k = r["control"]
                par = next(v for v in reversed(t[p:q+1]) if adj[v]-seen)
                high, low = [t[j]], sorted(adj[par]-seen)
                ref = r["child"]
            else:
                k = r["k"]
                high = sorted(adj[t[k]] - seen - adj[t[j]])
                low = sorted(adj[t[j]] - seen - adj[t[k]])
                ref = r["specific"]
            assert high and low and not set(high).intersection(low)
            weights, values = trace.attention(7, q)
            pair = weights[[j,k],None]*values[[j,k]]
            effects = paths(trace, q, pair, high, low)
            assert abs(effects["111"] - ref) < .025, (graph, effects["111"], ref)
            norms = pair.norm(dim=-1,keepdim=True)
            assert norms.min()>0
            matched = pair * (norms.min()/norms)
            # Match the residual edit norm; keep each original message direction.
            z = torch.stack([trace.rerun(7,q,-v) for v in matched])
            delta = z[0]-z[1]
            effects["matched_norm"] = float(delta[high].mean()-delta[low].mean())
            effects["att9_increment_direct"] = effects["010"]-effects["000"]
            effects["att9_necessity"] = effects["111"]-effects["101"]
            effects["ff8_necessity"] = effects["111"]-effects["011"]
            effects["ff9_necessity"] = effects["111"]-effects["110"]
            effects.update(source_preferences(model,values,j,k,high,low,seen,t,q,r["kind"]))
            out.append(dict(g=graph,kind=r["kind"],q=q,j=j,comparator=k,**effects))
    stats = {}
    for kind in ("child","parent"):
        subset = [r for r in out if r["kind"]==kind]
        assert len(subset)==len({r["g"] for r in subset})
        metrics = set().union(*(r.keys() for r in subset))-{"g","kind","q","j","comparator"}
        stats[kind] = {key:interval(subset,key) for key in sorted(metrics)}
    assert len(out)==sum(map(len,records.values()))
    return dict(checkpoint=manifest["checkpoint"],seed=seed,criteria="original confirm legal_base",
                mask_order=["L8 FFN","L9 attention","L9 FFN"],stats=stats,events=out)


if __name__=="__main__":
    torch.set_num_threads(2)
    with torch.inference_mode():
        save(sys.argv[3],run(int(sys.argv[1]),read(Path(sys.argv[2]))))
