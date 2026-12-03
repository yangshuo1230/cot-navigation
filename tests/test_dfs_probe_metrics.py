import numpy as np

from cot_navigation.analysis.reachability.dfs_probe.metrics import (
    answer_metrics, choose_threshold, classification_metrics, set_metrics,
)
from cot_navigation.analysis.reachability.dfs_probe.labels import FIELDS
from cot_navigation.analysis.reachability.dfs_probe.sample import cap_positions, intersections, query_weights
from cot_navigation.analysis.reachability.probes import shuffled_labels


def test_answer_invalid_is_not_recoded_as_negative():
    labels = [1, 1, 1, 0, 0, 0]
    preds = [1, 0, None, 0, 1, None]
    got = answer_metrics(labels, preds)
    assert (got['tp'], got['fn'], got['tn'], got['fp']) == (1, 1, 1, 1)
    assert got['invalid_positive'] == 1 and got['invalid_negative'] == 1
    assert got['precision'] == 0.5 and got['recall'] == 0.5
    assert got['specificity'] == 0.5 and got['full_accuracy'] == 2 / 6
    assert got['answer_coverage'] == 4 / 6
    assert got['positive_support_recall'] == 1 / 3
    only = answer_metrics([1, 1], [1, None])
    assert only['tn'] == 0 and only['specificity'] is None and only['balanced_accuracy'] is None
    assert only['positive_only'] and only['full_accuracy'] == 0.5


def test_set_metrics_use_none_for_empty_positive_class():
    y = np.zeros((2, 3), dtype=bool)
    pred = np.zeros_like(y)
    mask = np.ones_like(y)
    got = set_metrics(y, pred, mask, query=np.array([0, 1]), sizes=np.array([0, 0]))
    assert got['tp'] == 0 and got['tn'] == 6
    assert got['recall'] is None and got['precision'] is None and got['f1'] is None
    assert got['specificity'] == 1
    assert got['empty_rows'] == 2 and got['empty_exact_accuracy'] == 1
    y[0, 0] = True
    pred[0, 0] = True
    pred[0, 1] = True
    mixed = set_metrics(y, pred, mask, query=np.array([7, 8]), record=np.array([1, 1]), sizes=y.sum(1))
    assert (mixed['tp'], mixed['fp'], mixed['fn'], mixed['tn']) == (1, 1, 0, 4)
    assert mixed['exact_set_accuracy'] == 0.5
    assert mixed['macro_query']['n_groups'] == 2


def test_threshold_is_chosen_without_a_test_split_and_ties_stay_near_half():
    y = np.array([[1, 0], [0, 1]])
    prob = np.array([[0.9, 0.2], [0.2, 0.9]])
    chosen = choose_threshold(y, prob, np.ones_like(y, dtype=bool), np.array([0, 1]), [0.4, 0.5, 0.6])
    assert chosen['threshold'] == 0.5
    assert 'test' not in chosen


def test_hash_intersections_and_query_weights():
    assert intersections({'train': {1, 2}, 'val': {3}, 'test': {4}}) == []
    found = intersections({'train': {1}, 'test': {1, 2}})
    assert found == [{'left': 'train', 'right': 'test', 'n': 1}]
    weights = query_weights(np.array([3, 3, 9]))
    totals = {3: weights[0] + weights[1], 9: weights[2]}
    assert abs(totals[3] - totals[9]) < 1e-6
    assert abs(weights.mean() - 1) < 1e-6


def test_shuffle_changes_training_labels_only():
    y = np.array([1, 2, 3, 4])
    original = y.copy()
    data = {'y': y.reshape(-1, 1), 'query': np.arange(4), 'mask': np.ones((4, 1))}
    shuffled = shuffled_labels(data, 0)
    assert list(original) == [1, 2, 3, 4]
    assert sorted(shuffled[:, 0]) == [1, 2, 3, 4]
    rows = np.array([[1, 0, 0], [0, 1, 1]], dtype=float)
    mask = np.ones_like(rows)
    moved = shuffled_labels({'y': rows.copy(), 'query': np.arange(2), 'mask': mask}, 1)
    assert [sorted(row) for row in moved] == [sorted(row) for row in rows]


def test_shared_cap_keeps_every_field_and_is_stable():
    marks = []
    for field in FIELDS:
        for i in range(10):
            marks.append({'field': field, 'record': i % 3, 'next_token': 1, 't': len(marks)})
    out = cap_positions(marks, seed=1, query=3, cap_field=8, cap_shared=24)
    again = cap_positions(marks, seed=1, query=3, cap_field=8, cap_shared=24)
    assert {mark['field'] for mark in out['shared']} == set(FIELDS)
    assert len(out['shared']) == 24
    assert [mark['t'] for mark in out['shared']] == [mark['t'] for mark in again['shared']]
    for field in FIELDS:
        assert 1 <= len(out['by_field'][field]) <= 8


def test_complete_misses_count_as_zero_f1_in_threshold_selection():
    y = np.array([[1, 0], [0, 1]], bool)
    prob = np.array([[.9, .1], [.2, .4]])
    mask = np.ones_like(y)
    # Threshold .5 perfectly finds query 0 but completely misses query 1.
    # Omitting the missed query would incorrectly give macro-F1=1 at .5.
    chosen = choose_threshold(y, prob, mask, np.array([0, 1]), [.3, .5])
    assert chosen['threshold'] == .3
    missed = set_metrics(y, np.zeros_like(y), mask, np.array([0, 1]))
    assert missed['precision'] is None and missed['f1'] == 0
    assert missed['macro_query']['f1'] == 0


def test_record_sampling_does_not_always_choose_the_first_records():
    marks = [{'field': 'frontier', 'record': r, 'next_token': 1, 't': r} for r in range(100)]
    sampled = cap_positions(marks, seed=1, query=3, cap_field=8, cap_shared=24)
    assert max(m['record'] for m in sampled['by_field']['frontier']) > 20
