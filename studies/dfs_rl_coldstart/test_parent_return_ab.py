from types import SimpleNamespace
import numpy as np

from parent_return_ab import ParentEpisode, audited, collect_cases, parent_state
from dfs_warm_rl import Episode, Query, state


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
