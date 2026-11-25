import hashlib
import json

import numpy as np
import torch

from one_edge import Bank, alternate_source, make_queries, new_graph, rename_training_batch
from pilot import Tokenizer


def test_edge_bank_matches_physical_edges_after_renaming(tmp_path):
    rng=np.random.default_rng(37)
    nodes,us,vs,_=new_graph(rng,set())
    adj=np.zeros((8,8),bool)
    adj[us,vs]=True
    pairs=make_queries(adj,rng)
    alt=np.array([alternate_source(adj,s,t) for s,t in pairs])
    path=tmp_path/'n8_val.npz'
    np.savez(path,nodes=nodes[None],edges=np.array([[us,vs]]),queries=pairs[None],alt=alt[None])
    (tmp_path/'manifest.json').write_text(json.dumps({'splits':{path.name:{
        'sha':hashlib.sha256(path.read_bytes()).hexdigest()}}}))
    tok=Tokenizer(256,enable_stop=True)
    bank=Bank(path,tok,'cpu')
    assert bank.goal_neighbor.sum()==4 and torch.all(bank.legal.any(1))
    for i,(s,t) in enumerate(pairs):
        names=[tok.node_id(int(x)) for x in nodes]
        assert bank.prompt[i,-5:].tolist()==[tok.id('<QUERY>'),names[s],names[t],tok.id('|'),names[s]]
        assert bank.opts[i].tolist()==sorted(names)
        assert set(bank.opts[i][bank.legal[i]].tolist())=={names[v] for v in vs[us==s]}
        if alt[i]>=0:
            assert bank.alt_token[i]==names[alt[i]]
            assert not (bank.alt_legal[i] & bank.legal[i]).any()

    generator = torch.Generator().manual_seed(191)
    for _ in range(2):
        renamed, legal = rename_training_batch(bank.prompt, bank.opts, bank.legal, len(tok), generator)
        assert (renamed != bank.prompt).any()
        for i, row in enumerate(renamed):
            original = bank.prompt[i].tolist()
            mapping = dict(zip(original, row.tolist()))
            assert [mapping[x] for x in original] == row.tolist()
            assert sorted(mapping[x] for x in names) == sorted(names)
            for marker in ('<EDGE>', '<QUERY>', '|'):
                assert mapping[tok.id(marker)] == tok.id(marker)
            edges = row[:-5].reshape(-1, 3)
            neighbors = edges[edges[:,1] == row[-1], 2]
            assert set(bank.opts[i, legal[i]].tolist()) == set(neighbors.tolist())
            assert bool((neighbors == row[-3]).any()) == bool(bank.goal_neighbor[i])
