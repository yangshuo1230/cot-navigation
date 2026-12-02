"""Candidate and label edits. Dropping a node removes it from both."""

from __future__ import annotations

import numpy as np

from common import PHASES, SET_TASKS

MASKS = ("full", "drop_current", "drop_current_source")


def candidate_matrix(corpus):
    raws = corpus["seq_raw"][corpus["pos_seq"]].astype(np.int64)
    cand = np.zeros((raws.shape[0], 256), dtype=bool)
    cand[np.arange(raws.shape[0])[:, None], raws] = True
    return cand, raws


def _drop_one(label, cand, ids):
    out_l = np.array(label, dtype=np.float32, copy=True)
    out_c = np.array(cand, dtype=bool, copy=True)
    ids = np.asarray(ids, dtype=np.int64)
    rows = np.flatnonzero(ids >= 0)
    if rows.size:
        out_l[rows, ids[rows]] = 0
        out_c[rows, ids[rows]] = False
    return out_l, out_c


def edited_task(corpus, cand, task, mask):
    """Return label [N,256] and candidate mask for one set task and one edit.

    ``drop_current`` removes the current node from the label and from the
    candidate list. ``drop_current_source`` also removes the query source.
    A removed node is not left in the candidate list as a negative.
    """

    label = corpus["y"][:, SET_TASKS.index(task)].astype(np.float32)
    if mask == "full":
        return label, np.array(cand, dtype=bool, copy=True)
    label, edited = _drop_one(label, cand, corpus["pos_raw"].astype(np.int64))
    if mask == "drop_current_source":
        label, edited = _drop_one(label, edited, corpus["pos_source_raw"].astype(np.int64))
    elif mask != "drop_current":
        raise ValueError(mask)
    return label, edited


def expansion_index(corpus):
    seq = corpus["pos_seq"].astype(np.int64)
    tok = corpus["pos_tok"].astype(np.int64)
    order = np.lexsort((tok, seq))
    index = np.empty(len(seq), np.int32)
    counts = np.zeros(int(seq.max()) + 1, np.int32)
    for row in order:
        which = int(seq[row])
        index[row] = counts[which]
        counts[which] += 1
    return index


def row_keys(bits):
    packed = np.packbits(np.asarray(bits, dtype=np.uint8), axis=1)
    return packed.view(np.dtype((np.void, packed.shape[1]))).ravel()


def pair_index(corpus):
    """Test pairs that share a query and a current node. Probe scores are not used."""

    test = np.flatnonzero(corpus["pos_split"] == 2)
    groups = {}
    occupied = {}
    for index in test:
        key = (int(corpus["pos_query"][index]), int(corpus["pos_variant"][index]), int(corpus["pos_local"][index]))
        if key in occupied:
            raise RuntimeError(f"duplicate expansion {key}")
        occupied[key] = int(index)
        groups.setdefault((int(corpus["pos_query"][index]), int(corpus["pos_local"][index])), []).append(int(index))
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
    left = np.asarray(left, np.int64)
    right = np.asarray(right, np.int64)
    if left.size and not np.array_equal(corpus["pos_raw"][left], corpus["pos_raw"][right]):
        raise RuntimeError("same local node produced different raw ids")
    if left.size and not np.array_equal(corpus["seq_raw"][corpus["pos_seq"][left]], corpus["seq_raw"][corpus["pos_seq"][right]]):
        raise RuntimeError("matched pair graphs differ")
    phase = corpus["pos_phase"].astype(np.int64)
    step = expansion_index(corpus)
    visited = corpus["y"][:, SET_TASKS.index("visited")]
    stack = corpus["y"][:, SET_TASKS.index("stack_set")]
    ancestors = corpus["y"][:, SET_TASKS.index("search_ancestors")]
    active = corpus["pos_parent_active"].astype(bool) & (corpus["pos_parent_raw"].astype(np.int64) >= 0)
    parent = corpus["pos_parent_raw"].astype(np.int64)
    multi = int(PHASES.index("backtrack_multi"))
    payload = {
        "left": left,
        "right": right,
        "same_phase": phase[left] == phase[right] if left.size else np.zeros(0, dtype=bool),
        "same_step": step[left] == step[right] if left.size else np.zeros(0, dtype=bool),
        "same_visited_count": visited[left].sum(1) == visited[right].sum(1) if left.size else np.zeros(0, dtype=bool),
        "same_stack": np.array([], dtype=bool),
        "same_visited": np.array([], dtype=bool),
        "same_ancestors": np.array([], dtype=bool),
        "both_active": active[left] & active[right] if left.size else np.zeros(0, dtype=bool),
        "parent_differ": parent[left] != parent[right] if left.size else np.zeros(0, dtype=bool),
        "both_multi": (phase[left] == multi) & (phase[right] == multi) if left.size else np.zeros(0, dtype=bool),
        "step": step,
    }
    if left.size:
        payload["same_stack"] = row_keys(stack[left]) == row_keys(stack[right])
        payload["same_visited"] = row_keys(visited[left]) == row_keys(visited[right])
        payload["same_ancestors"] = row_keys(ancestors[left]) == row_keys(ancestors[right])
        sizes = {}
        for task_i, task in enumerate(SET_TASKS):
            sizes[task] = corpus["y"][left, task_i].sum(1) == corpus["y"][right, task_i].sum(1)
        payload["same_set_size"] = sizes
    else:
        payload["same_set_size"] = {task: np.zeros(0, dtype=bool) for task in SET_TASKS}
    return payload


def condition_mask(index, name, task):
    """Boolean over pairs. Conditions are nested only where the request says so."""

    if index["left"].size == 0:
        return np.zeros(0, dtype=bool)
    both = np.ones(index["left"].shape[0], dtype=bool)
    if name == "A":
        return both
    if name == "B":
        return index["same_phase"]
    if name == "C":
        # parent_next is one id, so it has no set cardinality to match.
        chosen = index["same_phase"] & index["same_step"] & index["same_visited_count"]
        if task in index["same_set_size"]:
            chosen = chosen & index["same_set_size"][task]
        return chosen
    if name == "D":
        return index["same_stack"] & ~index["same_visited"]
    if name == "E":
        return index["same_visited"] & (~index["same_stack"] | ~index["same_ancestors"])
    if name == "F":
        return index["both_active"] & index["both_multi"] & index["parent_differ"]
    if name == "same_parent_diff_visited":
        return index["both_active"] & ~index["parent_differ"] & ~index["same_visited"]
    if name == "parent_set_before":
        return both
    if name == "parent_set_after":
        return index["both_active"]
    raise ValueError(name)
