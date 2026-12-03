from types import SimpleNamespace
import numpy as np

from cot_navigation.rl.reachability.baselines.parent_return_ab import ParentEpisode, audited, collect_cases, parent_state
from cot_navigation.rl.reachability.baselines.dfs_warm_rl import Episode, Query, state
from cot_navigation.rl.reachability.baselines.parent_history import history_pair
from cot_navigation.rl.reachability.baselines.parent_return_ab import single_child_returns


tok=SimpleNamespace(yes=50,no=51)


def graph(dst):
    adj={1:{2,5},2:{3},3:{4},4:set(),5:set(),6:set()}
    return Query(0,[],list(adj)+[50,51],adj,1,dst,int(dst!=6))


def replay(q,actions):
    e=ParentEpisode(q)
    for token in actions:
        e.take(token,tok)
        if e.error:break
    assert e.success==audited(q,actions,True,tok)
    return e


def test_immediate_parent_and_goal_priority():
    q=graph(5)
    assert replay(q,[1,2,3,4,3,2,1,5,50]).success
    for bad in ([1,2,3,4,2],[1,2,1],[1,2,3,4,51],[1,5,1],[1,5,51],
                [1,2,3,4,3,2,1,2]):
        assert replay(q,bad).error
    q=graph(6)
    e=replay(q,[1,2,3,4,3,2,1,5,1,51])
    assert e.success and e.prefix==5 and e.seen=={1,2,3,4,5}
    assert replay(q,[1,2,3,4,3,2,1,5,51]).error


def test_maximum_length_and_isolated_start():
    adj={i:{i+1} for i in range(14)}
    adj.update({14:set(),15:set()})
    q=Query(0,[],list(adj)+[50,51],adj,0,15,0)
    assert replay(q,list(range(15))+list(reversed(range(14)))+[51]).success
    q.src=14
    assert replay(q,[14,51]).success
    q.dst=14;q.label=1
    assert replay(q,[14,50]).success


def test_matched_prefixes():
    rng=np.random.default_rng(817)
    covered=set()
    for t in (5,6):
        q=graph(t)
        for _ in range(16):
            for kind,cases in collect_cases(q,tok,rng).items():
                for q,h,e,il,el,_ in cases:
                    covered.add(kind)
                    for cls,history,mask,fn in [(Episode,h,il,state),(ParentEpisode,e,el,parent_state)]:
                        episode=cls(q)
                        for a in history:
                            assert a in fn(episode,tok)[1]
                            episode.take(a,tok)
                        assert fn(episode,tok)[1]==mask
    assert len(covered)==8


def test_history_decision_pair():
    # Two children converge on node 6; an earlier sibling can offset length.
    adj={1:{2,7},2:{3,4,5},3:{6},4:{6},5:set(),6:set(),7:{8},8:set(),9:set()}
    q=Query(0,[],list(adj)+[50,51],adj,1,9,0)
    rng=np.random.default_rng(48)
    lengths=set()
    for _ in range(100):
        pair=history_pair(q,rng)
        assert pair is not None
        episodes=[]
        for (original,h,legal,_),kind in zip(pair,('edge','return')):
            e=ParentEpisode(original)
            for a in h:
                last_kind,allowed=parent_state(e,tok)
                assert a in allowed
                e.take(a,tok)
            assert original is q and last_kind=='return' and parent_state(e,tok)==(kind,legal)
            episodes.append(e)
        a,b=episodes
        assert a.stack==b.stack and a.actions[-2:]==b.actions[-2:]
        lengths.add(len(a.actions)>=len(b.actions))
    assert lengths=={True,False}


def test_single_child_return_replays_from_both_query_labels():
    rng=np.random.default_rng(311)
    for goal in (5,6):
        q=graph(goal)
        cases=[row for _ in range(20) for row in single_child_returns(q,tok,rng)]
        assert cases
        for _,history,legal,_ in cases:
            e=ParentEpisode(q)
            for token in history:
                kind,allowed=parent_state(e,tok)
                assert token in allowed
                e.take(token,tok)
            assert kind=='return' and parent_state(e,tok)==('return',legal)
            assert legal=={e.stack[-2]} and q.adj[e.stack[-1]]=={history[-2]}
