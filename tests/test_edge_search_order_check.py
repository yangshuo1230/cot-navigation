import numpy as np
from cot_navigation.protocols.tokenizer import Tokenizer
from studies.correction_mechanisms.edge_search_order_check import compare


def test_exact_prefix_error_and_candidate_order_divergence_are_separated():
    tok=Tokenizer(8,enable_mistake=True,enable_stop=True)
    a,b,c,d=[tok.node_id(i) for i in range(4)];bar=tok.id('|')
    class Store:
        arrays={'s_topo':np.array([0])}
        def node_vocab_ids(self,q,tok):return [a,b,c]
        def adj(self,q):return [[1,2],[],[]]
    def row(candidates,first=None):
        return dict(query_id=0,label=1,trace=[a,bar,a,bar]+candidates,
                    audit=dict(first=first,events=[],trailing_partial=True))
    good=row([b,c,bar]);wrong=row([d],{'token':5,'kind':'candidate_out_of_graph'})
    result=compare([wrong],[good],Store(),tok)
    assert result['initial']['n']==1
    assert result['common_prefix']['base_only']==1
    assert result['common_prefix']['n']==1
    # Both first tokens are legal but disagree in order. The closing delimiter
    # later has identical state with a different token prefix.
    result=compare([good],[row([c,b,bar])],Store(),tok)
    assert result['common_prefix']['n']==1
    assert result['common_prefix']['base_errors']==result['common_prefix']['correction_errors']==0
    assert result['same_state']['n']==2
    assert result['same_state_different_prefix']['n']==1
    assert result['divergence']['both_legal_different_candidate_at_first_token_divergence']==1
