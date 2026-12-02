import numpy as np
from cot_navigation.protocols.tokenizer import Tokenizer
from studies.correction_mechanisms.edge_candidate_risk import exposures


def setup_case(trace, first, *, complete=False):
    tok=Tokenizer(8,enable_mistake=True,enable_stop=True)
    a,b,c,d=[tok.node_id(i) for i in range(4)]
    class Store:
        arrays={'s_topo':np.array([0])}
        def node_vocab_ids(self,q,tok):return [a,b,c]
        def adj(self,q):return [[1,2],[],[]]
    row=dict(query_id=0,label=1,trace=trace(tok,a,b,c,d),
             audit=dict(first=first,events=([dict(start=0,end=8,cancel=True,action_legal=False)] if complete else []),
                        trailing_partial=not complete))
    return row,Store(),tok


def test_partial_error_counts_but_valid_partial_field_is_censored():
    row,store,tok=setup_case(lambda t,a,b,c,d:[a,t.id('|'),a,t.id('|'),b,d],
                            {'token':6,'kind':'candidate_out_of_graph'})
    got=list(exposures(row,store,tok))
    assert [(r['error'],r.get('remaining')) for r in got if r['unit']=='token']==[(0,2),(1,1)]
    assert [r['error'] for r in got if r['unit']=='record']==[1]
    row['trace']=row['trace'][:-1];row['audit']['first']=None
    got=list(exposures(row,store,tok))
    assert not any(r['unit']=='record' for r in got)
    assert sum(r['unit']=='censored_record' for r in got)==1


def test_closing_bar_is_an_omission_and_post_error_tokens_are_excluded():
    row,store,tok=setup_case(lambda t,a,b,c,d:[a,t.id('|'),a,t.id('|'),b,t.id('|'),t.id('<MISTAKE>'),t.id(';')],
                            {'token':6,'kind':'candidate_omission'},complete=True)
    got=list(exposures(row,store,tok))
    assert [r['error_type'] for r in got if r['unit']=='token']==[None,'candidate_omission']
    assert sum(r['unit']=='record' and r['error'] for r in got)==1
    row['audit']['first']={'token':1,'kind':'frontier_wrong_node'}
    assert list(exposures(row,store,tok))==[]
    assert any(r['error'] for r in exposures(row,store,tok,before_first=False))


def test_all_scorable_counts_repeated_errors_separately_from_first_error():
    row,store,tok=setup_case(lambda t,a,b,c,d:[a,t.id('|'),a,t.id('|'),d,d],
                            {'token':5,'kind':'candidate_out_of_graph'})
    assert sum(r['error'] for r in exposures(row,store,tok) if r['unit']=='token')==1
    all_tokens=[r for r in exposures(row,store,tok,before_first=False) if r['unit']=='token']
    assert [r['error_type'] for r in all_tokens]==['candidate_out_of_graph','candidate_duplicate']
