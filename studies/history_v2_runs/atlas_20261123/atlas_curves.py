"""Per-site confirmation curves, using the immutable experiment's validation threshold."""
from collections import defaultdict

import numpy as np


def graph_mean(graphs, values):
    groups = defaultdict(list)
    for graph, value in zip(graphs, values, strict=True):
        groups[graph].append(value)
    per_graph = [np.nanmean(a, axis=0) for a in groups.values()]
    return np.mean(per_graph, axis=0).tolist()


def relation(rows, scores, layer, threshold, count_layer):
    by_pair = defaultdict(dict)
    errors, winners, eligible_graphs = [], [], []
    for r, a in zip(rows, scores, strict=True):
        mask = a[:, :, 0] >= threshold
        by_pair[r["g"], r["pair"]][r["label"]] = mask[r["ids"].index(r["u"])] == r["label"]
        errors.append(np.abs(a[:, :, 1] - np.array(r["counts"])[:, None]).mean(axis=0))
        if r["label"] == 0 and r["mask"].sum() >= 2:
            last = np.where(mask, np.arange(len(mask))[:, None], -1).max(axis=0)
            winners.append(last == r["parent"])
            eligible_graphs.append(r["g"])
    paired = graph_mean([g for g, _ in by_pair], [p[0] & p[1] for p in by_pair.values()])
    return dict(expandable=dict(values=paired, site=layer),
                visited_children=dict(values=graph_mean([r["g"] for r in rows], errors), site=count_layer),
                j_star=dict(values=graph_mean(eligible_graphs, winners), site=layer))


def binary(graphs, truth, decisions, site):
    truth = np.asarray(truth, dtype=bool).reshape(-1)
    graphs = np.asarray(graphs)
    predictions = np.asarray(decisions).T
    pos = np.array(graph_mean(graphs[truth], predictions[truth]))
    neg = np.array(graph_mean(graphs[~truth], ~predictions[~truth]))
    return dict(values=((pos + neg) / 2).tolist(), site=site,
                positive=float(pos[site]), negative=float(neg[site]))
