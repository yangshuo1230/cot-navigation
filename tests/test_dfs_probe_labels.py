"""Hand-checkable DFS label alignment. No probe is trained."""
from cot_navigation.analysis.reachability.dfs_probe.labels import annotate
from cot_navigation.analysis.reachability.error_continuation import audit_continuation
from cot_navigation.protocols.tokenizer import Tokenizer


def _tok():
    return Tokenizer(8)


def _ids(tok):
    nodes = [tok.node_id(i) for i in range(4)]
    return nodes, tok.id('|'), tok.id(';'), tok.id('<PUSH>'), tok.id('<POP>'), tok.id('<FOUND>'), tok.id('<EXHAUST>')


def _at(marks, t):
    return next(mark for mark in marks if mark['t'] == t)


def test_next_token_is_the_following_token_and_semicolon_does_not_execute():
    tok = _tok()
    (a, b, c, _d), bar, semi, push, _pop, found, _ex = _ids(tok)
    # prompt tokens are not part of the trace. Record: stack A, visited A, candidate B, PUSH B.
    body = [a, bar, a, bar, b, bar, push, b, semi, a, b, bar, a, b, bar, bar, found, semi]
    tokens = [tok.id('<QUERY>'), a, b, tok.id('|')] + body
    prompt = 4
    out = annotate(tokens, prompt, [[1], [2], []], 0, 2, tok, [a, b, c])
    marks = out['positions']
    for mark in marks:
        if mark['t'] + 1 < len(tokens):
            assert mark['next_token'] == tokens[mark['t'] + 1]
        else:
            assert mark['next_token'] is None
    assert all(mark['token'] == tokens[mark['t']] for mark in marks)
    first = _at(marks, prompt)
    assert first['field'] == 'frontier' and first['true_stack'] == {0} and first['true_top'] == 0
    assert first['true_visited'] == {0} and first['true_succ'] == {1} and first['true_unsucc'] == {1}
    assert first['true_prev_op'] == 'NONE' and first['true_prev_arg'] == -1
    assert first['next_token'] == bar
    semi_pos = prompt + body.index(semi)
    at_semi = _at(marks, semi_pos)
    assert at_semi['field'] == 'separator' and 1 not in at_semi['true_stack']
    after = _at(marks, semi_pos + 1)
    assert after['true_stack'] == {0, 1} and after['true_top'] == 1
    assert after['true_visited'] == {0, 1} and after['true_succ'] == {2}
    assert after['true_prev_op'] == 'PUSH' and after['true_prev_arg'] == 1
    assert after['phase']['frontier'] == 'inside'
    assert at_semi['phase']['action'] == 'after'
    # The pushed node is not a member of the printed stack before it is written.
    assert first['members_before'][0] is False
    assert _at(marks, prompt + 1)['closed_before'][0] is False
    assert after['closed_before'][0] is False


def test_printed_field_error_does_not_change_true_state():
    tok = _tok()
    (a, b, c, _d), bar, semi, push, _pop, found, _ex = _ids(tok)
    # Visited prints C, which was never visited. PUSH B is still a real edge.
    # The next record is the real post-action state and then finds the goal.
    first = [a, bar, c, bar, b, bar, push, b, semi]
    second = [a, b, bar, a, b, bar, c, bar, push, c, semi]
    third = [a, b, c, bar, a, b, c, bar, bar, found, semi]
    tokens = first + second + third
    out = annotate(tokens, 0, [[1], [2], []], 0, 2, tok, [a, b, c])
    marks = out['positions']
    marked = _at(marks, 2)
    assert marked['field_error'] and marked['stratum'] == 'current_field_error_action_legal'
    assert marked['true_visited'] == {0} and marked['printed_visited'] == {2}
    assert marked['true_stack'] == {0}
    nxt = _at(marks, len(first))
    assert nxt['true_visited'] == {0, 1} and 2 not in nxt['true_visited']
    assert nxt['stratum'] == 'prior_field_error_action_legal'
    assert nxt['printed_visited'] == {0, 1}


def test_illegal_action_censors_only_the_following_positions():
    tok = _tok()
    (a, b, c, _d), bar, semi, push, _pop, _found, _ex = _ids(tok)
    # C is not a child of A. The argument token is the commitment point.
    bad = [a, bar, a, bar, c, bar, push, c, semi, a, bar, a, bar, bar, tok.id('<POP>'), semi]
    out = annotate(bad, 0, [[1], [], []], 0, 1, tok, [a, b, c])
    arg = bad.index(c, bad.index(push))
    committed = _at(out['positions'], arg)
    assert committed['true_defined'] and committed['true_stack'] == {0}
    assert c not in [tok.node_id(i) for i in committed['true_stack']]
    assert not _at(out['positions'], arg + 1)['true_defined']
    assert _at(out['positions'], arg + 1)['stratum'] == 'current_action_illegal'
    later = [mark for mark in out['positions'] if mark['record'] == 1]
    assert later and all(not mark['true_defined'] and mark['stratum'] == 'after_illegal' for mark in later)
    assert out['censored'] == 'illegal'
    audit = audit_continuation(bad, {a: [b], b: [], c: []}, a, b, tok)
    assert audit['stopped_on_illegal_action'] and len(audit['records']) == 1
    assert audit['records'][0]['search_depth'] == len(committed['true_order'])


def test_second_eligible_child_is_legal_and_empty_successor_is_not_missing():
    tok = _tok()
    (a, b, c, _d), bar, semi, push, pop, _found, exhaust = _ids(tok)
    # A has children B and C. Printing them in either order is the same set.
    # Pushing C is legal even though B is the first adjacency entry.
    first = [a, bar, a, bar, c, b, bar, push, c, semi]
    second = [a, c, bar, a, c, bar, bar, pop, semi]
    out = annotate(first + second, 0, [[1, 2], [], []], 0, 3, tok, [a, b, c])
    after_push = _at(out['positions'], len(first))
    assert after_push['true_top'] == 2 and after_push['true_stack'] == {0, 2}
    assert after_push['stratum'] == 'clean'
    # 0 -> 1, and 1 is a dead end. After popping back to 0, 1 is visited, so
    # the direct successors are nonempty while the unvisited ones are empty.
    dead = [a, bar, a, bar, b, bar, push, b, semi, a, b, bar, a, b, bar, bar, pop, semi,
            a, bar, a, b, bar, bar, exhaust, semi]
    terminal = annotate(dead, 0, [[1], []], 0, 2, tok, [a, b])['positions']
    exhaust_at = len(dead) - 1 - dead[::-1].index(exhaust)
    marked = _at(terminal, exhaust_at)
    assert marked['true_top'] == 0 and marked['true_succ'] == {1} and marked['true_unsucc'] == set()
    assert marked['true_prev_op'] == 'POP' and marked['true_prev_arg'] == -1


def test_empty_printed_stack_is_marked_and_not_repaired():
    tok = _tok()
    (a, b, _c, _d), bar, semi, push, _pop, _found, _ex = _ids(tok)
    body = [bar, a, bar, b, bar, push, b, semi]
    marks = annotate(body, 0, [[1], []], 0, 1, tok, [a, b])['positions']
    opening = _at(marks, 0)
    assert opening['printed_stack'] == set() and opening['printed_top'] == -1
    assert opening['printed_succ'] is None
    assert opening['true_top'] == 0
    assert _at(marks, 1)['closed_before'][0] is True
    # A non-node inside a closed field makes that printed target missing.
    bad = [tok.id('<EDGE>'), bar, a, bar, b, bar, push, b, semi]
    broken = _at(annotate(bad, 0, [[1], []], 0, 1, tok, [a, b])['positions'], 0)
    assert broken['printed_stack'] is None and broken['printed_top'] is None


def test_frontier_readout_after_the_field_closes():
    tok = _tok()
    (a, b, _c, _d), bar, semi, push, _pop, _found, _ex = _ids(tok)
    body = [a, bar, a, bar, b, bar, push, b, semi]
    marks = annotate(body, 0, [[1], [], []], 0, 1, tok, [a, b])['positions']
    inside = _at(marks, 0)
    copied = _at(marks, 2)
    assert inside['phase']['frontier'] == 'inside' and inside['closed_before'][0] is False
    assert copied['phase']['frontier'] == 'after' and copied['closed_before'][0] is True
    assert copied['printed_stack'] == {0} and copied['field'] == 'visited'
