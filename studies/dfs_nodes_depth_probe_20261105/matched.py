"""Same graph, same current node, different legal histories.

The score is whether each hidden state prefers its own label over the swapped
label. Ties count as one half. The reported number is a macro average over
queries. DAG ancestors of a fixed node do not change; that pair count is a check.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from common import CODE_VERSION, SET_TASKS, STUDY, TASKS, dump_json, load_json, log
from corpus import load_corpus
from probes import _candidate_matrix, probe_logits


def _pairs(corpus):
    test = np.flatnonzero(corpus["pos_split"] == 2)
    groups = {}
    occupied = {}
    for index in test:
        query = int(corpus["pos_query"][index])
        local = int(corpus["pos_local"][index])
        variant = int(corpus["pos_variant"][index])
        key = (query, variant, local)
        if key in occupied:
            raise RuntimeError(f"duplicate expansion {key}")
        occupied[key] = int(index)
        groups.setdefault((query, local), []).append(int(index))
    left, right = [], []
    for idxs in groups.values():
        by_var = {}
        for index in idxs:
            by_var[int(corpus["pos_variant"][index])] = index
        ids = [by_var[key] for key in sorted(by_var)]
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                left.append(ids[a])
                right.append(ids[b])
    if not left:
        empty = np.zeros(0, np.int64)
        return empty, empty
    left = np.asarray(left, np.int64)
    right = np.asarray(right, np.int64)
    if not np.array_equal(corpus["pos_query"][left], corpus["pos_query"][right]):
        raise RuntimeError("matched pair crosses queries")
    if not np.array_equal(corpus["pos_raw"][left], corpus["pos_raw"][right]):
        raise RuntimeError("matched pair raw ids differ")
    raw_left = corpus["seq_raw"][corpus["pos_seq"][left]]
    raw_right = corpus["seq_raw"][corpus["pos_seq"][right]]
    if not np.array_equal(raw_left, raw_right):
        raise RuntimeError("matched pair graphs differ")
    return left, right


def _macro(match, swap, query):
    match = match.detach().float().cpu().numpy()
    swap = swap.detach().float().cpu().numpy()
    correct = np.where(np.abs(match - swap) <= 1e-5, 0.5, np.where(match > swap, 1.0, 0.0))
    order = np.argsort(query, kind="mergesort")
    grouped = query[order]
    values = correct[order]
    change = np.empty(len(grouped), dtype=bool)
    change[0] = True
    change[1:] = grouped[1:] != grouped[:-1]
    starts = np.flatnonzero(change)
    sums = np.add.reduceat(values, starts)
    counts = np.diff(np.append(starts, len(values)))
    return float((sums / counts).mean()), int(len(starts))


def _layer_scores(logits, cand, labels, parent_gold, left, right, queries, parent, device):
    left_i = torch.as_tensor(left, device=device)
    right_i = torch.as_tensor(right, device=device)
    if parent:
        masked = logits.masked_fill(~cand, -1e9)
        logp = F.log_softmax(masked, dim=-1)
        gold_l = torch.as_tensor(parent_gold[left], device=device)
        gold_r = torch.as_tensor(parent_gold[right], device=device)
        match = logp[left_i, gold_l] + logp[right_i, gold_r]
        swap = logp[left_i, gold_r] + logp[right_i, gold_l]
        return _macro(match, swap, queries)
    y = torch.as_tensor(labels, device=device, dtype=logits.dtype)
    log_pos = F.logsigmoid(logits)
    log_neg = F.logsigmoid(-logits)
    left_y = y[left_i]
    right_y = y[right_i]
    left_c = cand[left_i].to(logits.dtype)
    right_c = cand[right_i].to(logits.dtype)
    own_l = ((left_y * log_pos[left_i] + (1 - left_y) * log_neg[left_i]) * left_c).sum(1)
    own_r = ((right_y * log_pos[right_i] + (1 - right_y) * log_neg[right_i]) * right_c).sum(1)
    cross_l = ((right_y * log_pos[left_i] + (1 - right_y) * log_neg[left_i]) * left_c).sum(1)
    cross_r = ((left_y * log_pos[right_i] + (1 - left_y) * log_neg[right_i]) * right_c).sum(1)
    return _macro(own_l + own_r, cross_l + cross_r, queries)


def evaluate(spec, size, device, force=False):
    meta, corpus = load_corpus(spec["difficulty"], size)
    path = STUDY / "matched" / f"{spec['id']}_{size}.json"
    if path.exists() and not force:
        old = load_json(path)
        if (
            old.get("code_version") == CODE_VERSION
            and old.get("align_sha256") == meta["align_sha256"]
            and old.get("complete")
            and old.get("parent_set_pair_rule") == "both_active"
        ):
            log(f"reuse matched {spec['id']} {size}")
            return old
    left, right = _pairs(corpus)
    dag_i = SET_TASKS.index("dag_ancestors")
    dag_differ = 0 if left.size == 0 else int(np.any(corpus["y"][left, dag_i] != corpus["y"][right, dag_i], axis=1).sum())
    if dag_differ:
        raise RuntimeError(f"{spec['id']} {size} dag ancestors differ on {dag_differ} same-node pairs")
    payload = {
        "code_version": CODE_VERSION,
        "align_sha256": meta["align_sha256"],
        "complete": True,
        "id": spec["id"],
        "size": size,
        "n_same_node_pairs": int(left.size),
        "dag_ancestor_differing_pairs": dag_differ,
        "parent_set_pair_rule": "both_active",
        "kinds": {},
    }
    if left.size == 0:
        log(f"matched {spec['id']} {size} has no same-node pairs")
        dump_json(path, payload)
        return payload
    query = corpus["pos_query"][left].astype(np.int64)
    parent = corpus["pos_parent_raw"].astype(np.int64)
    active = corpus["pos_parent_active"].astype(bool) & (parent >= 0)
    cand = torch.as_tensor(_candidate_matrix(corpus), device=device)
    acts = np.load(STUDY / "acts" / f"{spec['id']}_{size}.npz")
    kinds = ("linear", "mlp", "embedding")
    embed_checked = False
    for kind in kinds:
        fit_path = STUDY / "fits" / f"{spec['id']}_{size}_{kind}.npz"
        fit = np.load(fit_path)
        mu = np.asarray(fit["mu"], np.float32)
        sd = np.asarray(fit["sd"], np.float32)
        n_init = int(fit["w1"].shape[2] if "w1" in fit.files else fit["weight"].shape[2])
        layer_ids = [int(v) for v in fit["layers"]]
        kind_out = {}
        for task_i, task in enumerate(TASKS):
            parent_task = task == "parent_next"
            if parent_task:
                differ = active[left] & active[right] & (parent[left] != parent[right])
                labels = None
            else:
                labels = corpus["y"][:, task_i]
                differ = np.any(labels[left] != labels[right], axis=1)
                # parent_out / parent_open are undefined once the search has stopped.
                # Both sides must still have a next expansion. The archived JSON
                # from the first run does not have this filter.
                if task in ("parent_out", "parent_open"):
                    differ = differ & active[left] & active[right]
            take = np.flatnonzero(differ)
            support = int(take.size)
            entry = {"support_pairs": support, "support_queries": 0, "layers": {}}
            if support == 0:
                kind_out[task] = entry
                continue
            ia = left[take]
            ib = right[take]
            iq = query[take]
            entry["support_queries"] = int(len(np.unique(iq)))
            if kind == "embedding":
                column = acts["emb"].astype(np.float32)
                if mu.ndim == 1:
                    mu = mu[None]
                    sd = sd[None]
                columns = [(column - mu[0]) / sd[0]]
            else:
                hidden = acts["h"]
                columns = None
            scores = {str(layer_id): [] for layer_id in layer_ids}
            for layer, layer_id in enumerate(layer_ids):
                if kind == "embedding":
                    features = torch.as_tensor(columns[0], device=device)
                else:
                    column = (hidden[:, layer].astype(np.float32) - mu[layer]) / sd[layer]
                    features = torch.as_tensor(column, device=device)
                for init in range(n_init):
                    logits = probe_logits(fit, features, task_i, layer, init)
                    macro, _n_queries = _layer_scores(
                        logits, cand, labels, parent, ia, ib, iq, parent_task, device
                    )
                    scores[str(layer_id)].append(macro)
                vals = np.asarray(scores[str(layer_id)], np.float64)
                entry["layers"][str(layer_id)] = {
                    "mean": round(float(vals.mean()), 4),
                    "min": round(float(vals.min()), 4),
                    "max": round(float(vals.max()), 4),
                }
            if kind == "embedding" and support >= 1:
                worst = max(abs(item["mean"] - 0.5) for item in entry["layers"].values())
                if worst > 0.02:
                    raise RuntimeError(f"embedding swap for {task} is {worst} away from a tie")
                embed_checked = True
            kind_out[task] = entry
        fit.close()
        payload["kinds"][kind] = kind_out
    acts.close()
    payload["embedding_swap_checked"] = embed_checked
    dump_json(path, payload)
    log(f"matched {spec['id']} {size} pairs={left.size}")
    return payload
