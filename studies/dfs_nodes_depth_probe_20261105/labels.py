"""Independent DFS-nodes labeler.

The snapshot at an expanded node is taken after that node is on the stack and
in the visited set, and before the implicit pops that choose the parent of the
next expansion. Stack membership is a set; the stored tuple keeps root-to-node
order only so the discovery parent can be read off. Nothing here calls the
navigation model or the older ``_dfs_state`` helper, which pops exhausted
frames before it returns and drops prefixes that already contain the target.
"""

from __future__ import annotations

PHASES = ("down", "backtrack_1", "backtrack_multi", "found", "exhaust")
SET_TASKS = (
    "stack_set",
    "visited",
    "search_ancestors",
    "out_neighbors",
    "out_neighbors_open",
    "parent_out",
    "parent_open",
    "dag_ancestors",
)
PARENT_TASKS = ("parent_next", "parent_out", "parent_open")
# dag_ancestors is a named control, not one of the six primary tasks.
PRIMARY_SET_TASKS = (
    "stack_set",
    "visited",
    "search_ancestors",
    "out_neighbors",
    "out_neighbors_open",
    "parent_out",
    "parent_open",
)


class ExpansionState:
    __slots__ = (
        "local",
        "stack",
        "visited",
        "ancestors",
        "n_pops",
        "parent_next",
        "discovery_parent",
        "out_neighbors",
        "out_open",
        "parent_out",
        "parent_open",
        "dag_ancestors",
        "phase",
    )

    def __init__(self, **kwargs):
        for key in self.__slots__:
            setattr(self, key, kwargs[key])

    def stack_set(self):
        return set(self.stack)

    def as_dict(self):
        return {
            "local": self.local,
            "stack": list(self.stack),
            "visited": sorted(self.visited),
            "ancestors": sorted(self.ancestors),
            "n_pops": self.n_pops,
            "parent_next": self.parent_next,
            "discovery_parent": self.discovery_parent,
            "out_neighbors": sorted(self.out_neighbors),
            "out_open": sorted(self.out_open),
            "parent_out": sorted(self.parent_out),
            "parent_open": sorted(self.parent_open),
            "dag_ancestors": sorted(self.dag_ancestors),
            "phase": self.phase,
        }


def _has_open(adj, node, seen):
    return any(v not in seen for v in adj[node])


def _reverse(adj):
    rev = [[] for _ in adj]
    for src, dsts in enumerate(adj):
        for dst in dsts:
            rev[dst].append(src)
    return rev


def _dag_ancestors(rev, node):
    found = set()
    stack = list(rev[node])
    while stack:
        cur = stack.pop()
        if cur in found:
            continue
        found.add(cur)
        stack.extend(rev[cur])
    found.discard(node)
    return found


def _phase(node, dst, parent_next, n_pops):
    if node == dst:
        return "found"
    if parent_next is None:
        return "exhaust"
    if n_pops == 0:
        return "down"
    if n_pops == 1:
        return "backtrack_1"
    return "backtrack_multi"


def parent_task_active(state, next_is_terminal):
    """Parent tasks need a real next expansion.

    YES/NO/EOS/STOP (and any other non-node) mask the task. Reaching the
    target also masks it: the search stops, so there is no parent of a further
    expansion even if the model emits another token. An exhausted stack has no
    parent_next. An illegal node emitted after a still-active search does not
    mask the task and is not used as the label.
    """

    if next_is_terminal:
        return False
    if state.phase == "found":
        return False
    if state.parent_next is None:
        return False
    return True


def replay_prefix(adj, src, dst, nodes):
    """Label every legally consumed expansion. Return (states, illegal_at).

    ``illegal_at`` is the index of the first node that is not a legal next
    expansion. States cover only the legal prefix. The illegal node itself is
    not given a search state. ``nodes`` are local ids. Sibling order is not
    consulted; only the edge set matters once the expansion sequence is fixed.
    """

    src, dst = int(src), int(dst)
    nodes = [int(v) for v in nodes]
    if not nodes or nodes[0] != src:
        return [], 0
    rev = _reverse(adj)
    stack = [src]
    seen = {src}
    states = []

    def snapshot(node):
        pops = 0
        top = list(stack)
        while top and not _has_open(adj, top[-1], seen):
            top.pop()
            pops += 1
        parent_next = top[-1] if top else None
        out = set(int(v) for v in adj[node])
        if parent_next is None:
            parent_out = set()
            parent_open = set()
        else:
            parent_out = set(int(v) for v in adj[parent_next])
            parent_open = {v for v in parent_out if v not in seen}
        return ExpansionState(
            local=node,
            stack=tuple(stack),
            visited=set(seen),
            ancestors=set(stack[:-1]),
            n_pops=pops,
            parent_next=parent_next,
            discovery_parent=stack[-2] if len(stack) > 1 else None,
            out_neighbors=out,
            out_open={v for v in out if v not in seen},
            parent_out=parent_out,
            parent_open=parent_open,
            dag_ancestors=_dag_ancestors(rev, node),
            phase=_phase(node, dst, parent_next, pops),
        )

    states.append(snapshot(src))
    for index, node in enumerate(nodes[1:], start=1):
        if states[-1].local == dst:
            return states, index
        while stack and not _has_open(adj, stack[-1], seen):
            stack.pop()
        if not stack or node in seen or node not in adj[stack[-1]]:
            return states, index
        stack.append(node)
        seen.add(node)
        states.append(snapshot(node))
    return states, None


def label_sets(state):
    """Local-id sets for the eight set-valued targets. Order is not a target."""

    return {
        "stack_set": set(state.stack),
        "visited": set(state.visited),
        "search_ancestors": set(state.ancestors),
        "out_neighbors": set(state.out_neighbors),
        "out_neighbors_open": set(state.out_open),
        "parent_out": set(state.parent_out),
        "parent_open": set(state.parent_open),
        "dag_ancestors": set(state.dag_ancestors),
    }


def expansion_profile(adj, src, dst):
    """Phase counts of one adjacency-ordered DFS, without building Step objects.

    Used only to stratify queries. Labels for the experiment come from
    ``replay_prefix`` on the stored token sequence.
    """

    src, dst = int(src), int(dst)
    stack = [src]
    seen = {src}
    counts = {name: 0 for name in PHASES}
    while True:
        node = stack[-1]
        depth = len(stack)
        while depth > 0 and not _has_open(adj, stack[depth - 1], seen):
            depth -= 1
        pops = len(stack) - depth
        parent_next = stack[depth - 1] if depth else None
        phase = _phase(node, dst, parent_next, pops)
        counts[phase] += 1
        if phase in ("found", "exhaust"):
            return counts
        if pops:
            del stack[depth:]
        parent = stack[-1]
        child = next(v for v in adj[parent] if v not in seen)
        seen.add(child)
        stack.append(child)


def reference_agreement_errors(adj, src, dst):
    """Compare this labeler to dfs_search / replay_nodes on one full trace.

    The generator is a check, not the definition of the snapshot. Mismatches
    are returned as strings.
    """

    from cot_navigation.protocols.bfs import first_expansion_order
    from cot_navigation.protocols.dfs import dfs_search
    from cot_navigation.protocols.search_replay import replay_nodes

    steps = dfs_search(adj, src, dst)
    order = first_expansion_order(steps)
    states, illegal = replay_prefix(adj, src, dst, order)
    errors = []
    if illegal is not None:
        errors.append(f"reference order marked illegal at {illegal}")
        return errors
    if [s.local for s in states] != list(order):
        errors.append("expansion order diverged from dfs_search")
    first = {}
    for step in steps:
        first.setdefault(step.cur, step)
    for state in states:
        step = first[state.local]
        if list(step.stack) != list(state.stack):
            errors.append(f"stack mismatch at {state.local}: {list(step.stack)} vs {list(state.stack)}")
        if set(step.visited) != set(state.visited):
            errors.append(f"visited mismatch at {state.local}")
    inverse = {i: i for i in range(len(adj))}
    replayed = replay_nodes(adj, src, dst, order, inverse)
    if not replayed["valid"]:
        errors.append(f"replay_nodes rejected the reference: {replayed['error']}")
    else:
        parents = {child: parent for parent, child in replayed["push_edges"]}
        for state in states:
            if state.local == src:
                if state.discovery_parent is not None:
                    errors.append("source has a discovery parent")
            elif state.discovery_parent != parents.get(state.local):
                errors.append(f"discovery parent mismatch at {state.local}")
    for prev, nxt in zip(states, states[1:]):
        if prev.parent_next != nxt.discovery_parent:
            errors.append(f"parent_next at {prev.local} is not the next discovery parent")
    return errors


def isolation_problems(rows):
    """Return problems if a query, variant, position, or struct hash crosses splits.

    Each row needs difficulty, size, split, sample_id, variant, struct_hash, traj_id.
    ``sample_id`` and ``traj_id`` must already be globally unique query ids.
    A per-split counter is not unique; the caller passes the store index.
    """

    problems = []
    sample_splits = {}
    traj_splits = {}
    hash_splits = {}
    for row in rows:
        sample = (row["difficulty"], row["size"], str(row["sample_id"]))
        traj = (row["difficulty"], row["size"], str(row["traj_id"]))
        digest = (row["difficulty"], row["size"], str(row["struct_hash"]))
        sample_splits.setdefault(sample, set()).add(row["split"])
        traj_splits.setdefault(traj, set()).add(row["split"])
        hash_splits.setdefault(digest, set()).add(row["split"])
    for key, splits in sample_splits.items():
        if len(splits) > 1:
            problems.append(f"sample {key} crosses {sorted(splits)}")
    for key, splits in traj_splits.items():
        if len(splits) > 1:
            problems.append(f"trajectory {key} crosses {sorted(splits)}")
    for key, splits in hash_splits.items():
        if len(splits) > 1:
            problems.append(f"struct_hash {key} crosses {sorted(splits)}")
    return problems
