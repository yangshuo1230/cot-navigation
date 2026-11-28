from types import SimpleNamespace
import numpy as np
from frontier_factorial import TrainEpisode, is_dead, training_probes, random_mc
from frontier_rl import FrontierEpisode, reference_probe, nodes_only, terminal_reward, random_arrivals


def graph():
    adj={0:{1,2},1:set(),2:{3},3:set()}
    return SimpleNamespace(actions=list(adj),src=0,dst=3,adj=adj)


def test_quota_and_valid_dead_prefixes():
    from pilot import Query
    g=graph()
    q=Query(0,[],g.actions+[50,51],g.adj,0,3,1)
    train=SimpleNamespace(rng=np.random.default_rng(23),question=lambda _:q)
    p=training_probes([nodes_only(q)]*32,train,None,14)
    assert len(p)==32 and sum(row[-1]=='copy' for row in p)==4
    assert sum(map(is_dead,p))>=14
    for row in filter(is_dead,p):
        _,h,legal,_=row
        assert (h==[0,1] and legal=={2}) or (h==[0,2,1] and legal=={3})
    g.index=0
    assert np.allclose(random_mc(g,1),random_arrivals(g),atol=.06)


def test_train_cap_and_reference_preservation():
    g=graph()
    for seed in range(32):
        assert reference_probe(g,np.random.default_rng(seed),None)==reference_probe(g,np.random.default_rng(seed),None,max_expansions=15)
    g.adj={u:{u+1} for u in range(31)}
    g.adj[31]=set();g.dst=31
    for cls in (TrainEpisode,FrontierEpisode):
        e=cls(g)
        for u in range(16):e.take(u,None)
        if cls==TrainEpisode:assert e.error=='budget' and terminal_reward(e)==0
        else:assert not e.error and e.legal=={16}
    g.dst=15;e=TrainEpisode(g)
    for u in range(16):e.take(u,None)
    assert not e.error and e.success and terminal_reward(e)>0
