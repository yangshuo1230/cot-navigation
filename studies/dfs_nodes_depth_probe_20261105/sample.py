"""Query allocation. Labels may influence the quota; probe scores must not."""

from __future__ import annotations

import numpy as np


def allocate(records, count, rng):
    """Balance reachability label and whether any variant has a multi-pop step.

    Buckets that are smaller than count/4 contribute every query. The remainder
    is filled from the other buckets. ``rng`` is a numpy Generator.
    """

    buckets = {(0, 0): [], (0, 1): [], (1, 0): [], (1, 1): []}
    for record in records:
        buckets[(int(record["label"]), int(bool(record["has_multi"])))].append(record)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    target = count // 4
    chosen = []
    rest = []
    for key in ((0, 0), (0, 1), (1, 0), (1, 1)):
        bucket = buckets[key]
        chosen.extend(bucket[:target])
        rest.extend(bucket[target:])
    rng.shuffle(rest)
    if len(chosen) < count:
        chosen.extend(rest[: count - len(chosen)])
    if len(chosen) > count:
        chosen = chosen[:count]
    return chosen


def bucket_counts(records):
    counts = {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0}
    for record in records:
        counts[(int(record["label"]), int(bool(record["has_multi"])))] += 1
    return {f"{label}|{flag}": value for (label, flag), value in counts.items()}


def quota_rng(difficulty, size, split, sizes):
    diff_code = 0 if difficulty == "simple" else 1
    size_code = sizes.index(size)
    split_code = {"train": 0, "val": 1, "test": 2}[split]
    return np.random.default_rng(20261105 + split_code * 17 + size_code * 1009 + diff_code * 10007)
