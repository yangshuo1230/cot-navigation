import pytest

from cot_navigation.protocols.clean_audit import audit_clean_trace
from cot_navigation.protocols.render import render_task
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.protocols.trace_audit import validate_trace

PROTOCOL = 'dfs_nodes_backtrack'
TOK = Tokenizer(enable_stop=True)
GRAPH = [[1, 2], [3], [], [], []]
NODES = [TOK.node_id(i) for i in range(len(GRAPH))]
ADJ = {NODES[u]: [NODES[v] for v in vs] for u, vs in enumerate(GRAPH)}


@pytest.mark.parametrize('target,label,expected', [
    (2, 1, [0, 1, 3, 1, 0, 2]), (4, 0, [0, 1, 3, 1, 0, 2, 0]),
    (0, 1, [0]), (3, 1, [0, 1, 3]),
])
def test_render_and_replay(target, label, expected):
    row = render_task(TOK, PROTOCOL, label, [], GRAPH, 0, target, NODES)
    body = row.tokens[:row.answer_index]
    assert body == [NODES[v] for v in expected]
    assert row.tokens[row.answer_index] == TOK.label_id(label)
    assert set(range(len(body))) <= set(row.trace_indices)
    assert validate_trace(body, label, PROTOCOL, ADJ, NODES[0], NODES[target], TOK)['valid']


@pytest.mark.parametrize('trace,target,kind,pos', [
    ([0, 2], 2, None, None),                # alternative legal branch order
    ([0, 1, 3, 0], 2, 'wrong_backtrack_parent', 3),
    ([0, 1, 0], 2, 'premature_backtrack', 2),
    ([0, 1, 3, 1, 0, 2], 4, 'early_stop', 6),
    ([0, 2, 0], 2, 'goal_stop_error', 2),
    ([0, 2, 0, 1, 3, 1, 0, 2], 4, 'continued_after_exhaustion', 7),
    ([1], 2, 'wrong_start', 0),
])
def test_first_error(trace, target, kind, pos):
    body = [NODES[v] for v in trace]
    result = audit_clean_trace(body, int(target != 4), PROTOCOL, ADJ, NODES[0], NODES[target], TOK)
    assert result['valid'] == (kind is None)
    assert result['first'] == (dict(kind=kind, token_index0=pos, search_step0=pos) if kind else None)


def test_merge_and_budget():
    adj = [[1, 2], [3], [3], [], []]
    row = render_task(TOK, PROTOCOL, 0, [], adj, 0, 4, NODES)
    body = row.tokens[:row.answer_index]
    graph = {NODES[u]: [NODES[v] for v in vs] for u, vs in enumerate(adj)}
    assert body == [NODES[v] for v in (0, 1, 3, 1, 0, 2, 0)]
    assert audit_clean_trace(body, 0, PROTOCOL, graph, NODES[0], NODES[4], TOK)['valid']
    cut = body[:3] + [TOK.id('<STOP>')]
    assert audit_clean_trace(cut, 0, PROTOCOL, graph, NODES[0], NODES[4], TOK)['first']['kind'] == 'budget_termination'
