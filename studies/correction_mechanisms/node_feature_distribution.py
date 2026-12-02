"""Collect paired node geometry from frozen, legal DFS candidate prefixes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from edge_candidate_risk import exposures
from edge_mixture_study import AnalysisModel, ContextStore, ROOT, SOURCE, prompt, read


def sample(row, store, tok, rng, include_stop=False):
    trace = row["trace"]
    records = row["audit"]["events"]
    nodes = store.node_vocab_ids(row["query_id"], tok)
    graph = {nodes[i]: {nodes[j] for j in vs} for i, vs in enumerate(store.adj(row["query_id"]))}
    groups = {1: [], 2: [], 0: []}
    for e in exposures(row, store, tok):
        if e["unit"] != "token" or (not include_stop and not e["remaining"]) or e["token"] + row["prompt_len"] > 2048:
            continue
        pos = e["token"]
        start = records[e["record"] - 1]["start"] if e["record"] <= len(records) else (records[-1]["end"] if records else 0)
        left, right = [i for i in range(start, pos) if trace[i] == tok.id("|")]
        allowed = graph[trace[left - 1]] - set(trace[left + 1:right]) - set(trace[right + 1:pos])
        assert len(allowed) == e["remaining"]
        groups[min(2, len(allowed))].append((pos, sorted(n - tok.node_lo for n in allowed)))
    return sorted(values[i] for values in groups.values()
                  for i in rng.choice(len(values), min(6, len(values)), replace=False))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--full-vocab", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    plan = json.loads((SOURCE / "plan.json").read_text())
    entries = sorted((m for m in plan["models"] if m["layers"] == 6 and m["seed"] == args.seed and m["error_rate"] in (0, .3)), key=lambda m: m["error_rate"])
    assert len(entries) == 2
    store = ContextStore(ROOT / plan["tasks"]["main"]["root"])
    assert store.fingerprint == plan["tasks"]["main"]["fingerprint"]
    source = SOURCE / "results" / f"{entries[0]['id']}__main.json.gz"
    data = read(source)
    assert data["complete"]
    rows = data["rows"]
    rng = np.random.default_rng(20261109)
    result = {}
    batches = []
    checkpoints = []
    for arm, entry in enumerate(entries):
        am = AnalysisModel(entry, ROOT, "cuda:0")
        assert am.checkpoint["sha256"] == entry["checkpoint_sha256"]
        tok = am.tok
        weight = am.model.embed.weight[tok.node_lo:tok.node_lo + tok.n_node_tokens]
        assert am.model.lm_head.weight is am.model.embed.weight
        result[f"W{arm}"] = weight.cpu().numpy()
        checkpoints.append(am.checkpoint)
        if arm == 0:
            queries, labels, counts, targets, masks = [], [], [], [], []
            for row in rows:
                selected = sample(row, store, tok, rng, include_stop=args.full_vocab)
                if not selected:
                    continue
                q = row["query_id"]
                pp = prompt(store, q, tok)
                assert len(pp) == row["prompt_len"]
                batches.append((pp + row["trace"][:selected[-1][0]], selected, q, row["label"]))
            batches.sort(key=lambda item: len(item[0]))
            for pp, sites, q, label in batches:
                for pos, allowed in sites:
                    queries.append(q)
                    labels.append(label)
                    counts.append(len(allowed))
                    targets.append(allowed[0] if len(allowed) == 1 else -1)
                    mask = np.zeros(tok.n_node_tokens, dtype=bool)
                    mask[allowed] = True
                    masks.append(mask)
            result.update(query=np.asarray(queries), label=np.asarray(labels), count=np.asarray(counts),
                          target=np.asarray(targets), allowed=np.stack(masks))
        captured = []
        hook = am.model.final_norm.register_forward_hook(lambda module, inputs, output: captured.append(output))
        features = []
        full_predictions = []
        for start in range(0, len(batches), 8):
            batch = batches[start:start + 8]
            ids = torch.full((len(batch), max(len(x[0]) for x in batch)), tok.pad, device=am.device, dtype=torch.long)
            for i, (seq, _, _, _) in enumerate(batch):
                ids[i, :len(seq)] = torch.tensor(seq, device=am.device)
            logits = am.model(ids)
            for i, (seq, sites, _, _) in enumerate(batch):
                positions = [len(seq) - sites[-1][0] + pos - 1 for pos, _ in sites]
                h = captured[0][i, positions]
                actual = logits[i, positions, tok.node_lo:tok.node_lo + tok.n_node_tokens]
                torch.testing.assert_close(h @ weight.T, actual, atol=1e-4, rtol=1e-4)
                features.append(h.cpu().numpy())
                if args.full_vocab:
                    full_predictions.append(logits[i, positions].argmax(dim=-1).cpu().numpy())
            captured.clear()
        hook.remove()
        result[f"H{arm}"] = np.concatenate(features)
        if args.full_vocab:
            result[f"prediction{arm}"] = np.concatenate(full_predictions)
            result["node_lo"] = tok.node_lo
            result["bar"] = tok.id("|")
        del am, hook, weight, logits, h, actual, ids
    assert result["H0"].shape == result["H1"].shape and len(result["H0"]) == len(result["query"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result, metadata=json.dumps(dict(seed=args.seed, source=str(source), checkpoints=checkpoints,
                        selection="All 512 frozen ordinary N100 queries. Up to six sites per query per candidate-count group, from baseline natural prefixes through the first error prediction. Prefix cap 2048. Identical model inputs. FP32.",
                        includes_stop=args.full_vocab)))
    print("sites", len(result["query"]), "queries", len(set(result["query"])), "single", sum(result["count"] == 1))


if __name__ == "__main__":
    main()
