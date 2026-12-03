"""Generate two legal DFS histories for one unchanged graph query and stack."""
from functools import lru_cache

import torch

from .dfs_warm_rl import probe_logp


def history_pair(q, rng):
    adj = q.adj
    order = {u: rng.permutation(sorted(children)).tolist() for u, children in adj.items()}

    @lru_cache(None)
    def subtree(u):
        return {u}.union(*(subtree(v) for v in adj[u]))

    def tour(u, visited, trace):
        visited.add(u)
        trace.append(u)
        for child in order[u]:
            if child not in visited:
                tour(child, visited, trace)
                trace.append(u)

    # Random discovery tree supplies legal paths from the query's original start.
    paths = {q.src: [q.src]}
    def discover(u):
        if u == q.dst:
            return
        for v in order[u]:
            if v not in paths:
                paths[v] = paths[u] + [v]
                discover(v)
    discover(q.src)
    for p in rng.permutation(list(paths)).tolist():
        chain = paths[p]
        if len(chain) < 2 or len(adj[p]) < 2 or q.dst in subtree(p):
            continue
        for last in order[p]:
            others = [v for v in order[p] if v != last]
            if any(last in subtree(v) for v in others):
                continue
            split = int(rng.integers(len(others)))
            common = list(chain)
            common_seen = set(chain)
            for v in others[:split]:
                if v not in common_seen:
                    tour(v, common_seen, common)
                    common.append(p)

            done, done_seen = common.copy(), common_seen.copy()
            for v in others[split:]:
                if v not in done_seen:
                    tour(v, done_seen, done)
                    done.append(p)
            tail = []
            tour(last, done_seen, tail)
            done.extend(tail + [p])

            pending, pending_seen = common.copy(), common_seen.copy()
            partial_tail = []
            tour(last, pending_seen, partial_tail)
            legal = adj[p] - pending_seen
            if not legal or tail != partial_tail:
                continue
            pending.extend(partial_tail + [p])

            # Earlier sibling visits can offset the length of the exhausted
            # history while preserving the stack and the entire final subtree.
            if rng.random() < .75:
                protected = set(chain) | subtree(p) | {q.dst}
                siblings = [(i, v) for i, u in enumerate(chain[:-1]) for v in order[u]
                            if subtree(v).isdisjoint(protected)]
                if siblings:
                    i, v = min(siblings, key=lambda item:
                               abs(2 * len(subtree(item[1])) - (len(done) - len(pending))))
                    prefix = []
                    tour(v, set(chain[:i+1]), prefix)
                    pending[i+1:i+1] = prefix + [chain[i]]
            return ((q, pending, legal, 'history_child'),
                    (q, done, {chain[-2]}, 'history_parent'))
    return None


def sample_pairs(sampler, n):
    pairs = []
    while len(pairs) < n:
        q = sampler.question(int(sampler.rng.integers(2)))
        pair = history_pair(q, sampler.rng)
        if pair:
            pairs.append(pair)
    return pairs


@torch.no_grad()
def pair_metrics(model, pairs, tok):
    counts = {}
    def record(key, hit):
        row = counts.setdefault(key, dict(n=0, correct=0))
        row['n'] += 1
        row['correct'] += int(hit)

    for i in range(0, len(pairs), 24):
        batch = pairs[i:i+24]
        rows = [row for pair in batch for row in pair]
        lp, mask = probe_logp(model, rows, tok)
        hits = mask.gather(1, lp.argmax(1, keepdim=True)).reshape(-1, 2).tolist()
        for ((child, parent), (a, b)) in zip(batch, hits):
            record('history_child', a)
            record('history_parent', b)
            record('history_both', a and b)
            if len(child[1]) >= len(parent[1]):
                record('history_both_child_as_long', a and b)
    for row in counts.values():
        row['rate'] = row['correct'] / row['n']
    return counts
