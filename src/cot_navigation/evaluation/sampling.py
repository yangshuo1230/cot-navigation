"""Fixed, stratified evaluation subsets independent of training RNG and protocol."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def stratified_ids(ids, shapes, distances, labels, limit: int, seed: int) -> list[int]:
    """Round-robin shape/label, then distance, before taking a second bucket row.

    Stored arrays are sorted by quota. Taking a prefix would evaluate only one
    positive bucket. Small subsets cover shapes/classes first; a sufficiently
    large subset visits every nonempty shape/distance/class bucket once.
    """
    rng = np.random.default_rng(seed)
    buckets = defaultdict(list)
    for i in ids:
        i = int(i)
        buckets[(str(shapes[i]), int(labels[i]), int(distances[i]))].append(i)
    groups = defaultdict(list)
    for key in sorted(buckets):
        rng.shuffle(buckets[key])
        groups[key[:2]].append(key)
    schedule = []
    for level in range(max((len(g) for g in groups.values()), default=0)):
        for group in sorted(groups):
            if level < len(groups[group]):
                schedule.append(groups[group][level])
    target = len(ids) if limit <= 0 else min(limit, len(ids))
    # Equal class quotas must not depend on the number of distance buckets.
    by_label = {label:[key for key in schedule if key[1]==label] for label in sorted({key[1] for key in schedule})}
    cursor = {label:0 for label in by_label}
    used = {key:0 for key in schedule}
    selected = []
    while len(selected) < target:
        progressed = False
        for label, keys in by_label.items():
            for _ in keys:
                key=keys[cursor[label] % len(keys)];cursor[label]+=1
                if used[key] < len(buckets[key]):
                    selected.append(buckets[key][used[key]]);used[key]+=1;progressed=True
                    break
            if len(selected)==target:return selected
        if not progressed:break
    return selected
