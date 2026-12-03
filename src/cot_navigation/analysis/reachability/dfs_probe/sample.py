"""Graph-level splits and position caps.

Each context row is one graph and one query. The pre-rename ``struct_hash``
is the graph identity, so a renamed copy cannot cross splits. Position caps
are applied after that split is fixed; they do not move a query between splits.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from cot_navigation.analysis.reachability.dfs_probe.labels import FIELDS
from cot_navigation.protocols.render import context_prompt


def intersections(groups):
    keys = list(groups)
    found = []
    for index, left in enumerate(keys):
        for right in keys[index + 1:]:
            both = set(groups[left]) & set(groups[right])
            if both:
                found.append({'left': left, 'right': right, 'n': len(both)})
    return found


def query_weights(query):
    """Equal total weight per query, then rescaled to mean 1."""
    query = np.asarray(query)
    _keys, counts = np.unique(query, return_counts=True)
    table = dict(zip(_keys.tolist(), counts.tolist()))
    weights = np.array([1.0 / table[int(item)] for item in query], dtype=np.float32)
    return weights / weights.mean()


def label_counts(labels):
    labels = [int(item) for item in labels]
    positive = sum(item == 1 for item in labels)
    negative = sum(item == 0 for item in labels)
    return {'n': len(labels), 'positive': positive, 'negative': negative,
            'positive_fraction': None if not labels else positive / len(labels)}


def select_indices(indices, labels, distances, count, seed):
    """Stratify by label and distance. ``count is None`` keeps the whole split."""
    indices = [int(item) for item in indices]
    if count is None or count >= len(indices):
        return sorted(indices)
    rng = np.random.default_rng(seed)
    buckets = defaultdict(list)
    for index, label, distance in zip(indices, labels, distances):
        buckets[(int(label), int(distance))].append(int(index))
    keys = sorted(buckets)
    for key in keys:
        rng.shuffle(buckets[key])
    chosen = []
    while len(chosen) < count and any(buckets[key] for key in keys):
        for key in keys:
            if buckets[key] and len(chosen) < count:
                chosen.append(buckets[key].pop())
    return sorted(chosen)


def prompt_row(store, tok, index, split):
    """Canonical in-context prompt. Edge order is the stored presentation order."""
    nodes = store.node_vocab_ids(index, tok)
    edges = list(zip(store.arrays['edge_src'][index].astype(int).tolist(),
                     store.arrays['edge_dst'][index].astype(int).tolist()))
    source = int(store.arrays['s_topo'][index])
    target = int(store.arrays['t_topo'][index])
    prompt = context_prompt(tok, nodes, edges, source, target)
    return {
        'index': int(index), 'split': split,
        'label': int(store.arrays['label'][index]),
        'distance': int(store.arrays['distance'][index]),
        'struct_hash': int(store.arrays['struct_hash'][index]),
        'sample_id': int(store.arrays['sample_id'][index]),
        'prompt': prompt, 'adj': store.adj(index), 'nodes': nodes,
        'source': source, 'target': target,
    }


def cap_positions(marks, *, seed, query, cap_field, cap_shared):
    """Keep at most ``cap_field`` positions in each field, then at most ``cap_shared`` overall.

    Sampling is round-robin across records so one long record cannot fill the cap.
    The same indices are later reused for every layer.
    """
    rng = np.random.default_rng(np.array([seed, int(query), 17], dtype=np.uint64))
    by_field = defaultdict(list)
    for mark in marks:
        if mark['next_token'] is None:
            continue
        by_field[mark['field']].append(mark)
    chosen = {}
    for field, group in by_field.items():
        chosen[field] = _round_robin(group, cap_field, rng)
    present = [field for field in FIELDS if chosen.get(field)]
    reserved = [chosen[field][0] for field in present]
    if len(reserved) >= cap_shared:
        shared = reserved[:cap_shared]
    else:
        rest = [mark for field in present for mark in chosen[field][1:]]
        shared = reserved + _round_robin(rest, cap_shared - len(reserved), rng)
    return {'by_field': chosen, 'shared': shared}


def _round_robin(marks, cap, rng):
    if len(marks) <= cap:
        return list(marks)
    buckets = defaultdict(list)
    for mark in marks:
        buckets[mark['record']].append(mark)
    # Sorted record keys would silently restrict capped samples to the first
    # few records. Random order gives late search/error states equal chance.
    keys = list(rng.permutation(sorted(buckets)))
    for key in keys:
        order = rng.permutation(len(buckets[key]))
        buckets[key] = [buckets[key][int(i)] for i in order]
    chosen = []
    while len(chosen) < cap and any(buckets[key] for key in keys):
        for key in keys:
            if buckets[key] and len(chosen) < cap:
                chosen.append(buckets[key].pop())
    return chosen


def cap_separator_positions(marks, *, seed, query, cap_records):
    """Select the same records for all four boundaries, including empty fields.

    Missing/extra separators and incomplete records do not define four matched
    grammatical boundaries. Semantic errors do not exclude a record.
    """
    by_record = defaultdict(dict)
    for mark in marks:
        site = mark.get('separator_site', -1)
        if site >= 0 and mark['next_token'] is not None:
            by_record[mark['record']][site] = mark
    records = sorted(r for r,v in by_record.items() if set(v) == {0,1,2,3})
    rng = np.random.default_rng(np.array([seed, int(query), 23], dtype=np.uint64))
    if len(records) > cap_records:
        records = sorted(rng.choice(records, cap_records, replace=False).tolist())
    selected = [by_record[r][site] for r in records for site in range(4)]
    return {'by_field': {'separator': selected}, 'shared': []}
