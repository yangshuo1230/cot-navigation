"""Hand checks for candidate edits, empty labels, and the two AUPRC averages."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from edits import condition_mask, edited_task, pair_index
from common import SET_TASKS
from probes import balanced_weights


def _corpus():
    y = np.zeros((4, len(SET_TASKS), 256), np.uint8)
    # positions: two variants of one query at the same current node 3, plus a second query.
    raw = np.array([3, 3, 3, 1], np.int16)
    source = np.array([0, 0, 0, 1], np.int16)
    stack = SET_TASKS.index("stack_set")
    visited = SET_TASKS.index("visited")
    ancestors = SET_TASKS.index("search_ancestors")
    y[0, stack, [0, 3]] = 1
    y[1, stack, [0, 2, 3]] = 1
    y[2, stack, [3]] = 1
    y[3, stack, [1]] = 1
    y[:, visited] = y[:, stack]
    y[0, ancestors, [0]] = 1
    y[1, ancestors, [0, 2]] = 1
    seq_raw = np.array([[0, 2, 3], [0, 2, 3], [0, 2, 3], [1, 4, 5]], np.int16)
    corpus = {
        "y": y,
        "pos_raw": raw,
        "pos_source_raw": source,
        "pos_seq": np.array([0, 1, 2, 3], np.int32),
        "pos_tok": np.array([10, 10, 12, 8], np.int32),
        "pos_local": np.array([2, 2, 2, 0], np.int16),
        "pos_query": np.array([7, 7, 7, 8], np.int32),
        "pos_variant": np.array([0, 1, 2, 0], np.int8),
        "pos_split": np.array([2, 2, 2, 2], np.int8),
        "pos_phase": np.array([0, 0, 2, 0], np.int8),
        "pos_parent_raw": np.array([3, 2, 0, 1], np.int16),
        "pos_parent_active": np.array([1, 1, 1, 0], np.uint8),
        "seq_raw": seq_raw,
    }
    return corpus


def test_drop_removes_candidate_and_label():
    corpus = _corpus()
    cand = np.zeros((4, 256), dtype=bool)
    cand[:, [0, 2, 3]] = True
    label, edited = edited_task(corpus, cand, "stack_set", "drop_current")
    assert label[0, 3] == 0 and not edited[0, 3]
    assert label[0, 0] == 1 and edited[0, 0]
    assert set(np.flatnonzero(label[0])) == {0}
    label_c, edited_c = edited_task(corpus, cand, "stack_set", "drop_current_source")
    assert label_c[0].sum() == 0 and not edited_c[0, 0] and not edited_c[0, 3]
    # The root position becomes an empty label and stays in the table.
    assert label_c[2].sum() == 0
    ancestors, anc_cand = edited_task(corpus, cand, "search_ancestors", "drop_current")
    assert ancestors[0, 3] == 0
    assert not anc_cand[0, 3]
    assert ancestors[0, 0] == 1


def test_query_weights_do_not_reward_length():
    query = np.array([1, 1, 1, 2])
    variant = np.array([0, 0, 1, 0])
    weights = balanced_weights(query, variant, np.array([1, 1, 1, 1]))
    assert abs(weights[:3].sum() - 1) < 1e-9
    assert abs(weights[3] - 1) < 1e-9
    assert abs(weights[0] - weights[1]) < 1e-9


def test_pairs_do_not_use_scores():
    corpus = _corpus()
    index = pair_index(corpus)
    # variants 0,1,2 at local 2 form three pairs. The other query has one variant.
    assert index["left"].size == 3
    both = condition_mask(index, "A", "stack_set")
    assert both.sum() == 3
    multi = condition_mask(index, "F", "parent_next")
    # only one side is backtrack_multi, so no multi/multi pair
    assert multi.sum() == 0
    inactive = corpus["pos_parent_active"].astype(bool)
    # The single-variant query is inactive and is not paired with anyone.
    assert index["both_active"].all()


def test_position_ap_differs_from_pooled():
    import torch
    from metrics_ext import position_average_precision, query_macro
    from probes import _auprc

    score = torch.tensor([[0.9, 0.1], [0.2, 0.8]], dtype=torch.float32)
    label = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    cand = torch.ones(2, 2, dtype=torch.bool)
    ap = position_average_precision(score, label, cand).numpy()
    assert abs(ap[0] - 1.0) < 1e-6
    assert abs(ap[1] - 0.5) < 1e-6
    macro, n_queries = query_macro(ap, np.array([1, 2]), np.array([0, 0]), np.array([True, True]))
    assert n_queries == 2 and abs(macro - 0.75) < 1e-6
    flat_s, flat_y, flat_w = score.reshape(-1), label.reshape(-1), torch.ones(4)
    pooled = _auprc(flat_s, flat_y, flat_w)
    assert abs(pooled - macro) > 1e-6
    empty = position_average_precision(score[:1], torch.zeros(1, 2), cand[:1])
    assert torch.isnan(empty).all()


def test_identical_logits_tie():
    import torch
    from torch.nn import functional as F

    logits = torch.tensor([[0.2, -0.4], [0.2, -0.4]])
    y = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    log_pos, log_neg = F.logsigmoid(logits), F.logsigmoid(-logits)
    own = (y * log_pos + (1 - y) * log_neg).sum(1)
    swap_left = (y[1] * log_pos[0] + (1 - y[1]) * log_neg[0]).sum()
    swap_right = (y[0] * log_pos[1] + (1 - y[0]) * log_neg[1]).sum()
    assert torch.allclose(own.sum(), swap_left + swap_right)


if __name__ == "__main__":
    test_drop_removes_candidate_and_label()
    test_query_weights_do_not_reward_length()
    test_pairs_do_not_use_scores()
    test_position_ap_differs_from_pooled()
    test_identical_logits_tie()
    print("audit tests passed")
