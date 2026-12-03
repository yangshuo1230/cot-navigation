from types import SimpleNamespace

import numpy as np

from cot_navigation.rl.reachability.baselines.frontier_rl import FrontierEpisode, random_arrivals, reference_probe, terminal_reward


def question():
    # Diamond with a shared child. Node 4 becomes available only after 1 or 2.
    return SimpleNamespace(src=0,dst=4,adj={0:{1,2},1:{3,4},2:{3,4},3:set(),4:set()},
                           actions=list(range(5)))


def replay(q,actions):
    ep=FrontierEpisode(q)
    for a in actions:
        assert not ep.success and not ep.error
        ep.take(a,None)
    return ep


def test_frontier_expansion_and_terminal_reward():
    q=question()
    assert replay(q,[1]).error=='wrong_start'
    assert replay(q,[0,4]).error=='illegal_expansion'
    assert replay(q,[0,1,1]).error=='illegal_expansion'
    assert replay(q,[0,1,2]).legal=={3,4}
    assert replay(q,[0,1,3]).legal=={2,4}
    fast=replay(q,[0,1,4])
    slow=replay(q,[0,1,3,2,4])
    assert fast.success and slow.success
    assert terminal_reward(fast)>terminal_reward(slow)>terminal_reward(replay(q,[0,4]))==0
    rng=np.random.default_rng(5)
    for _ in range(32):
        _,h,legal,_=reference_probe(q,rng,None)
        assert legal==replay(q,h).legal and q.dst not in h


def test_uniform_frontier_samples_unique_nodes_and_gives_exact_hit_times():
    q=question()
    assert np.allclose(random_arrivals(q),[0,0,1/3,1/3,1/3])
    q.dst=q.src
    assert replay(q,[q.src]).success
    assert np.array_equal(random_arrivals(q),[1,0,0,0,0])
