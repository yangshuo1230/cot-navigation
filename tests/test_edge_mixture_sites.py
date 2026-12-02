import numpy as np
from cot_navigation.protocols.tokenizer import Tokenizer
from studies.correction_mechanisms.edge_mixture_study import candidate_sites


def test_observable_error_in_an_unfinished_candidate_field_is_retained():
    tok=Tokenizer(8,enable_mistake=True,enable_stop=True)
    a,b,c=[tok.node_id(i) for i in range(3)]
    class Store:
        arrays={'s_topo':np.array([0])}
        def node_vocab_ids(self,q,tok):return [a,b]
        def adj(self,q):return [[1],[]]
    row=dict(query_id=0,label=1,trace=[a,tok.id('|'),a,tok.id('|'),c],
        audit=dict(first={'token':5,'kind':'candidate_out_of_graph'},events=[],trailing_partial=True))
    error,normal=candidate_sites(row,Store(),tok,np.random.default_rng(0))
    assert error['token']==4 and error['natural_actual']==c
    assert error['allowed']==[b] and error['current']==a
    assert normal==[]
