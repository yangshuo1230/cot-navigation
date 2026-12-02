"""Hand-written DFS label expectations. Expected sets are literals, not copies of the labeler."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/ningxuefei/yangshuo/cot-navigation-unified")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from labels import isolation_problems, parent_task_active, reference_agreement_errors, replay_prefix


def _check(adj, src, dst, nodes, expected, terminals):
    states, illegal = replay_prefix(adj, src, dst, nodes)
    assert illegal is None, illegal
    assert len(states) == len(expected)
    for state, want, terminal in zip(states, expected, terminals):
        assert state.local == want["local"], state.as_dict()
        assert list(state.stack) == want["stack"], state.as_dict()
        assert state.visited == set(want["visited"]), state.as_dict()
        assert state.ancestors == set(want["ancestors"]), state.as_dict()
        assert state.n_pops == want["n_pops"], state.as_dict()
        assert state.parent_next == want["parent_next"], state.as_dict()
        assert state.discovery_parent == want["discovery_parent"], state.as_dict()
        assert state.out_neighbors == set(want["out"]), state.as_dict()
        assert state.out_open == set(want["open"]), state.as_dict()
        assert state.parent_out == set(want["parent_out"]), state.as_dict()
        assert state.parent_open == set(want["parent_open"]), state.as_dict()
        assert state.dag_ancestors == set(want["dag"]), state.as_dict()
        assert state.phase == want["phase"], state.as_dict()
        assert parent_task_active(state, terminal) is want["active"], state.as_dict()
        assert state.local not in state.ancestors
        assert set(state.ancestors) == set(state.stack) - {state.local}
        assert state.visited >= set(state.stack)


def test_down_parent_is_current_and_terminal_mask():
    # 0 -> 1 -> 2, target 2. Every nonterminal step expands downward.
    adj = [[1], [2], []]
    _check(
        adj, 0, 2, [0, 1, 2],
        [
            dict(local=0, stack=[0], visited=[0], ancestors=[], n_pops=0, parent_next=0,
                 discovery_parent=None, out=[1], open=[1], parent_out=[1], parent_open=[1],
                 dag=[], phase="down", active=True),
            dict(local=1, stack=[0, 1], visited=[0, 1], ancestors=[0], n_pops=0, parent_next=1,
                 discovery_parent=0, out=[2], open=[2], parent_out=[2], parent_open=[2],
                 dag=[0], phase="down", active=True),
            dict(local=2, stack=[0, 1, 2], visited=[0, 1, 2], ancestors=[0, 1], n_pops=3,
                 parent_next=None, discovery_parent=1, out=[], open=[], parent_out=[],
                 parent_open=[], dag=[0, 1], phase="found", active=False),
        ],
        [False, False, True],
    )


def test_backtrack_to_parent_keeps_visited():
    # 0 -> 1, 0 -> 2. Node 1 is a dead end. Next expansion's parent is 0, not 1.
    # 1 stays visited after it leaves the stack. 1 and 2 are not adjacent.
    adj = [[1, 2], [], []]
    assert 2 not in adj[1]
    _check(
        adj, 0, 2, [0, 1, 2],
        [
            dict(local=0, stack=[0], visited=[0], ancestors=[], n_pops=0, parent_next=0,
                 discovery_parent=None, out=[1, 2], open=[1, 2], parent_out=[1, 2],
                 parent_open=[1, 2], dag=[], phase="down", active=True),
            dict(local=1, stack=[0, 1], visited=[0, 1], ancestors=[0], n_pops=1, parent_next=0,
                 discovery_parent=0, out=[], open=[], parent_out=[1, 2], parent_open=[2],
                 dag=[0], phase="backtrack_1", active=True),
            dict(local=2, stack=[0, 2], visited=[0, 1, 2], ancestors=[0], n_pops=2,
                 parent_next=None, discovery_parent=0, out=[], open=[], parent_out=[],
                 parent_open=[], dag=[0], phase="found", active=False),
        ],
        [False, False, True],
    )
    states, illegal = replay_prefix(adj, 0, 2, [0, 1, 2])
    assert illegal is None
    assert 1 in states[2].visited and 1 not in states[2].stack
    # Pre-pop stack still holds the dead end. The post-pop frame is only the source.
    assert list(states[1].stack) == [0, 1]
    assert states[1].parent_next == 0
    assert states[1].parent_next != states[1].local


def test_multilevel_backtrack_skips_exhausted_parent():
    # 0 -> 1 -> 2 -> 3, and 0 -> 4. From 3 the direct parent 2 is exhausted,
    # as is 1. Resume at 0. Adjacent outputs 3, 4 have no edge.
    adj = [[1, 4], [2], [3], [], []]
    assert 4 not in adj[3]
    _check(
        adj, 0, 4, [0, 1, 2, 3, 4],
        [
            dict(local=0, stack=[0], visited=[0], ancestors=[], n_pops=0, parent_next=0,
                 discovery_parent=None, out=[1, 4], open=[1, 4], parent_out=[1, 4],
                 parent_open=[1, 4], dag=[], phase="down", active=True),
            dict(local=1, stack=[0, 1], visited=[0, 1], ancestors=[0], n_pops=0, parent_next=1,
                 discovery_parent=0, out=[2], open=[2], parent_out=[2], parent_open=[2],
                 dag=[0], phase="down", active=True),
            dict(local=2, stack=[0, 1, 2], visited=[0, 1, 2], ancestors=[0, 1], n_pops=0,
                 parent_next=2, discovery_parent=1, out=[3], open=[3], parent_out=[3],
                 parent_open=[3], dag=[0, 1], phase="down", active=True),
            dict(local=3, stack=[0, 1, 2, 3], visited=[0, 1, 2, 3], ancestors=[0, 1, 2],
                 n_pops=3, parent_next=0, discovery_parent=2, out=[], open=[],
                 parent_out=[1, 4], parent_open=[4], dag=[0, 1, 2], phase="backtrack_multi",
                 active=True),
            dict(local=4, stack=[0, 4], visited=[0, 1, 2, 3, 4], ancestors=[0], n_pops=2,
                 parent_next=None, discovery_parent=0, out=[], open=[], parent_out=[],
                 parent_open=[], dag=[0], phase="found", active=False),
        ],
        [False, False, False, False, True],
    )
    states, _ = replay_prefix(adj, 0, 4, [0, 1, 2, 3, 4])
    assert states[3].n_pops >= 2
    assert states[3].discovery_parent not in (states[3].parent_next, states[3].local)
    assert 1 in states[4].visited and 1 not in states[4].stack
    assert 2 in states[4].visited and 2 not in states[4].stack


def test_exhaust_and_stop_mask():
    adj = [[1], []]
    _check(
        adj, 0, 2, [0, 1],
        [
            dict(local=0, stack=[0], visited=[0], ancestors=[], n_pops=0, parent_next=0,
                 discovery_parent=None, out=[1], open=[1], parent_out=[1], parent_open=[1],
                 dag=[], phase="down", active=True),
            dict(local=1, stack=[0, 1], visited=[0, 1], ancestors=[0], n_pops=2,
                 parent_next=None, discovery_parent=0, out=[], open=[], parent_out=[],
                 parent_open=[], dag=[0], phase="exhaust", active=False),
        ],
        [False, True],
    )
    # Mid-search STOP: the state still knows the next parent, but the task is masked.
    chain = [[1], [2], []]
    states, illegal = replay_prefix(chain, 0, 2, [0, 1])
    assert illegal is None
    assert states[1].phase == "down" and states[1].parent_next == 1
    assert parent_task_active(states[1], True) is False
    assert parent_task_active(states[1], False) is True


def test_illegal_prefix_is_truncated():
    adj = [[1], []]
    states, illegal = replay_prefix(adj, 0, 1, [0, 1, 0])
    assert illegal == 2
    assert [s.local for s in states] == [0, 1]
    assert states[1].phase == "found"
    states, illegal = replay_prefix(adj, 0, 1, [0, 5])
    assert illegal == 1 and [s.local for s in states] == [0]
    states, illegal = replay_prefix(adj, 0, 1, [1])
    assert illegal == 0 and states == []
    # Continuing after the target is illegal even if the next node is a graph neighbor.
    branched = [[1, 2], [], []]
    states, illegal = replay_prefix(branched, 0, 1, [0, 1, 2])
    assert illegal == 2
    assert [s.local for s in states] == [0, 1]


def test_same_prefix_ignores_sibling_order():
    left = [[1, 2], [3], [], []]
    right = [[2, 1], [3], [], []]
    a, ia = replay_prefix(left, 0, 3, [0, 1, 3])
    b, ib = replay_prefix(right, 0, 3, [0, 1, 3])
    assert ia is None and ib is None
    for x, y in zip(a, b):
        assert x.stack == y.stack
        assert x.visited == y.visited
        assert x.parent_next == y.parent_next
        assert x.ancestors == y.ancestors


def test_search_ancestors_are_not_dag_ancestors():
    # 0 -> 1, 0 -> 2, 1 -> 2. At node 2 via the direct edge, the search ancestor
    # is only 0. The DAG also contains 1, which was not on this discovery path.
    adj = [[1, 2], [2], []]
    states, illegal = replay_prefix(adj, 0, 2, [0, 2])
    assert illegal is None
    assert states[1].ancestors == {0}
    assert states[1].dag_ancestors == {0, 1}
    assert states[1].ancestors != states[1].dag_ancestors


def test_reference_search_agreement():
    graphs = [
        ([[1], [2], []], 0, 2),
        ([[1, 2], [], []], 0, 2),
        ([[1, 4], [2], [3], [], []], 0, 4),
        ([[1], []], 0, 2),
        ([[1, 2], [2], []], 0, 2),
    ]
    rng = np.random.default_rng(0)
    for _ in range(30):
        n = int(rng.integers(3, 8))
        adj = [[] for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < 0.45:
                    adj[i].append(j)
        graphs.append((adj, 0, n - 1))
    for adj, src, dst in graphs:
        errors = reference_agreement_errors(adj, src, dst)
        assert errors == [], (errors, adj, src, dst)


def test_profile_matches_replay_phases():
    from labels import expansion_profile

    rng = np.random.default_rng(1)
    graphs = [
        ([[1], [2], []], 0, 2),
        ([[1, 2], [], []], 0, 2),
        ([[1, 4], [2], [3], [], []], 0, 4),
        ([[1], []], 0, 2),
    ]
    for _ in range(20):
        n = int(rng.integers(3, 9))
        adj = [[] for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < 0.4:
                    adj[i].append(j)
        graphs.append((adj, 0, n - 1))
    for adj, src, dst in graphs:
        from cot_navigation.protocols.bfs import first_expansion_order
        from cot_navigation.protocols.dfs import dfs_search

        order = first_expansion_order(dfs_search(adj, src, dst))
        states, illegal = replay_prefix(adj, src, dst, order)
        assert illegal is None
        counts = expansion_profile(adj, src, dst)
        got = {name: 0 for name in ("down", "backtrack_1", "backtrack_multi", "found", "exhaust")}
        for state in states:
            got[state.phase] += 1
        assert counts == got, (counts, got, adj)


def test_split_isolation():
    clean = [
        dict(difficulty="simple", size="n12", split="train", sample_id=1, variant=0,
             struct_hash="a", traj_id="1:0"),
        dict(difficulty="simple", size="n12", split="train", sample_id=1, variant=1,
             struct_hash="a", traj_id="1:1"),
        dict(difficulty="simple", size="n12", split="test", sample_id=2, variant=0,
             struct_hash="b", traj_id="2:0"),
    ]
    assert isolation_problems(clean) == []
    crossed = [dict(clean[0]), dict(clean[0], split="test", variant=2, traj_id="1:2")]
    problems = isolation_problems(crossed)
    assert any("sample" in item or "struct_hash" in item for item in problems)
    split_traj = [dict(clean[2]), dict(clean[2], split="val")]
    assert any("trajectory" in item for item in isolation_problems(split_traj))


def main():
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("ok", test.__name__)
    print(f"{len(tests)} label tests passed")


if __name__ == "__main__":
    main()
