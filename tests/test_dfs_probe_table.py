import numpy as np

from cot_navigation.analysis.reachability.dfs_probe.extract import pack, vocabulary_labels
from cot_navigation.analysis.reachability.dfs_probe.train import population


def _mark(**overrides):
    mark = {
        'split': 'train', 'query': 3, 'graph': 9, 'record': 0, 'field': 'frontier', 'shared': True,
        't': 4, 'cot': 1, 'token': 20, 'next_token': 21, 'index_in_field': 0,
        'stratum': 'clean', 'field_error': False, 'input_node': 0, 'reach': 1, 'distance': 2,
        'true_defined': True, 'lm_correct': True,
        'phase': {'frontier': 'inside', 'visited': 'before', 'candidates': 'before', 'action': 'before'},
        'closed_before': (False, False, False, False),
        'members_before': (False, None, None, None),
        'true_top': 0, 'true_prev_op': 'NONE', 'true_prev_arg': -1,
        'printed_top': -1, 'printed_prev_op': 'NONE', 'printed_prev_arg': -1,
        'true_stack': {0}, 'true_visited': {0}, 'true_succ': {1}, 'true_unsucc': set(),
        'printed_stack': set(), 'printed_visited': None, 'printed_succ': None,
        'printed_unsucc': None, 'printed_candidates': None,
    }
    mark.update(overrides)
    return mark


def test_pack_keeps_empty_printed_stack_and_drops_undefined_true_state():
    defined = _mark()
    censored = _mark(split='test', query=4, true_defined=False, true_stack={0}, true_top=0,
                     true_prev_op='NONE', stratum='after_illegal', lm_correct=False, shared=False)
    _x, table = pack([defined, censored], [np.zeros((7, 4), np.float16), np.ones((7, 4), np.float16)], 3)
    assert table['printed_stack_ok'][0] and table['printed_stack'][0].sum() == 0
    assert table['printed_top'][0] == -1 and not table['printed_succ_ok'][0]
    assert table['true_unsucc_ok'][0] and table['true_unsucc'][0].sum() == 0
    assert table['true_stack_ok'][0] and table['true_stack'][0, 0]
    assert not table['true_stack_ok'][1]
    assert table['true_top'][1] == -2
    assert bool(table['lm_correct'][0]) and not bool(table['lm_correct'][1])


def test_population_respects_split_field_and_defined_labels():
    table = {
        'split': np.array([0, 0, 1, 2, 2], np.int8),
        'shared': np.array([1, 0, 1, 1, 1], np.bool_),
        'field': np.array([0, 0, 0, 0, 1], np.int8),
        'phase': np.zeros((5, 4), np.int8),
        'next': np.array([3, 4, 5, -1, 6], np.int16),
        'true_stack_ok': np.array([1, 1, 1, 0, 1], np.bool_),
        'query': np.arange(5),
        'record': np.zeros(5, np.int16),
    }
    shared = {'source': 'shared', 'field': None, 'target': 'next_token'}
    assert list(population(table, shared, 2, 'inside')) == [4]
    stack = {'source': 'true', 'field': 'frontier', 'target': 'stack'}
    assert list(population(table, stack, 0, 'inside')) == [0, 1]
    assert list(population(table, stack, 2, 'inside')) == []
    assert list(population(table, stack, 2, 'all')) == [4]


def test_node_targets_use_displayed_vocabulary_and_mask_absent_nodes():
    # Local nodes 0/1/2 are displayed as vocab-node names 5/1/7.
    a = vocabulary_labels(_mark(), [25, 21, 27], 20, 8)
    assert a['true_stack'] == {5} and a['true_succ'] == {1}
    assert a['true_top'] == 5 and a['input_node'] == 5
    assert a['true_prev_arg'] == -1 and a['printed_top'] == -1
    assert np.flatnonzero(a['node_mask']).tolist() == [1, 5, 7]
    _, table = pack([a], [np.zeros((7, 4), np.float16)], 8)
    assert table['true_stack'][0, 5] and not table['true_stack'][0, 0]
    assert table['node_mask'].sum() == 3
    from cot_navigation.analysis.reachability.dfs_probe.train import score_rows, exclude_current
    spec = {'kind': 'set', 'source': 'true', 'target': 'stack'}
    pred = np.zeros((1, 8), bool)
    pred[0, [0, 5]] = True  # absent node 0 must not create a false positive.
    got = score_rows(spec, table, [0], pred, 8, detail=False)
    assert (got['tp'], got['tn'], got['fp'], got['fn']) == (1, 2, 0, 0)
    excluded = exclude_current(spec, table, np.array([0]), pred, 8)
    assert excluded['tp'] == 0 and excluded['tn'] == 2 and excluded['fp'] == 0
