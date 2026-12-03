"""Reachability questions, balanced sampling and frontier demonstrations."""
from dataclasses import dataclass
import numpy as np
from cot_navigation.protocols.render import context_prompt


@dataclass
class Query:
    index: int
    prompt: list
    actions: list
    adj: dict
    src: int
    dst: int
    label: int


def query(store, i, tok):
    nodes = store.node_vocab_ids(i, tok)
    assert len(nodes) == store.arrays['node_token'].shape[1] == len(set(nodes))
    a = store.arrays
    edges = list(zip(a['edge_src'][i].tolist(), a['edge_dst'][i].tolist()))
    s, t = int(a['s_topo'][i]), int(a['t_topo'][i])
    prompt = context_prompt(tok, nodes, edges, s, t)
    adj = {v: set() for v in nodes}
    for u, v in edges:
        adj[nodes[u]].add(nodes[v])
    return Query(int(i), prompt, sorted(nodes) + [tok.yes, tok.no], adj,
                 nodes[s], nodes[t], int(a['label'][i]))


def relabel(q,names):
    mapping=dict(zip(q.actions[:-2],names))
    return Query(q.index,[mapping.get(v,v) for v in q.prompt],q.actions,
                 {mapping[u]:{mapping[v] for v in vs} for u,vs in q.adj.items()},
                 mapping[q.src],mapping[q.dst],q.label)


class Sampler:
    def __init__(self, store, split, tok, seed, rename):
        self.store, self.tok, self.rename = store, tok, rename
        self.rng = np.random.default_rng(seed)
        ids = store.indices(split)
        self.pools = [ids[store.arrays['label'][ids] == label] for label in (0, 1)]

    def question(self, label):
        q = query(self.store, int(self.rng.choice(self.pools[label])), self.tok)
        if not self.rename:
            return q
        return relabel(q,self.rng.permutation(q.actions[:-2]).tolist())


def parents_of(q):
    parents={v:set() for v in q.adj}
    for u,children in q.adj.items():
        for v in children:
            parents[v].add(u)
    return parents


def moves(q,parents,seen,u):
    parents_seen=parents[u]&seen
    options=q.adj[u]|parents_seen
    for p in parents_seen:
        options=options|q.adj[p]
    return options-{u}


def route(q,parents,seen,u,dst,rng):
    # BFS over visited waypoints only. Random queue order breaks shortest-path ties.
    queue=[u]
    previous={u:None}
    for here in queue:
        legal=moves(q,parents,seen,here)
        if dst in legal:
            path=[dst]
            while here!=u:
                path.append(here)
                here=previous[here]
            return path[::-1]
        new=sorted((legal & seen)-previous.keys())
        rng.shuffle(new)
        for v in new:
            previous[v]=here
        queue.extend(new)
    raise AssertionError('frontier node unreachable by local navigation')


def demonstration(q,tok,rng,nav_rng,explicit):
    parents=parents_of(q) if explicit else None
    seen={q.src}
    frontier=q.adj[q.src]-seen
    h=[q.src]
    while q.dst not in seen and frontier:
        v=q.dst if q.dst in frontier else rng.choice(sorted(frontier))
        h.extend(route(q,parents,seen,h[-1],v,nav_rng) if explicit else [v])
        seen.add(v)
        frontier=(frontier|q.adj[v])-seen
    assert (q.dst in seen)==bool(q.label)
    return h+[tok.yes if q.dst in seen else tok.no]


def frontier_at(q,seen):
    return set().union(*(q.adj[v] for v in seen))-seen


def allowed(q,h,tok,explicit,parents):
    if not h:return {q.src}
    if h[-1]==q.dst:return {tok.yes}
    seen=set(h)
    frontier=frontier_at(q,seen)
    if not frontier:return {tok.no}
    opts=moves(q,parents,seen,h[-1]) if explicit else frontier
    return {q.dst} if q.dst in opts else opts
