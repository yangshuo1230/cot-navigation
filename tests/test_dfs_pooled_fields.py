import numpy as np
from cot_navigation.analysis.reachability.dfs_probe.pooled_fields import pool_states, expanded_indices, field_groups
from cot_navigation.analysis.reachability.dfs_probe.train import token_x, exclude_current
from cot_navigation.protocols.tokenizer import Tokenizer


def test_pool_uses_all_nodes_and_preserves_final_node():
    states=np.arange(3*2*4,dtype=np.float32).reshape(3,2,4)
    actual=pool_states(states,np.zeros((2,4)))
    assert actual.shape==(2,14)
    assert np.array_equal(actual[:,:4],states.sum(0))
    assert np.array_equal(actual[:,4:8],states.mean(0))
    assert np.array_equal(actual[:,8:12],states[-1])
    assert (actual[:,-2:]==[3,0]).all()
    permuted=pool_states(states[[1,0,2]],np.zeros((2,4)))
    assert np.array_equal(actual,permuted)
    changed=states.copy();changed[0]+=5
    assert not np.array_equal(actual[:,:8],pool_states(changed,states[-1])[:,:8])


def test_empty_pool_uses_boundary_only_as_marked_fallback():
    close=np.arange(8).reshape(2,4)
    z=pool_states(np.zeros((0,2,4)),close)
    assert not z[:,:8].any() and np.array_equal(z[:,8:12],close)
    assert (z[:,-2:]==[0,1]).all()


class Store:
    def __init__(self):
        self.arrays={'label':np.arange(204)%2,'distance':np.arange(204)%5,
                     's_topo':np.zeros(204,int),'t_topo':np.ones(204,int)}
    def indices(self,split):return np.arange(200) if split=='train' else np.arange(200,204)
    def node_vocab_ids(self,index,tok):return [tok.node_id(4),tok.node_id(1)]
    def adj(self,index):return [[1],[]]


def test_expand_includes_small_train_and_keeps_held_out_queries():
    store=Store();small={'train':list(range(12)),'val':[200,201],'test':[202,203]}
    chosen=expanded_indices(store,small,1,count=64)
    assert len(chosen['train'])==64 and set(small['train'])<=set(chosen['train'])
    assert sum(store.arrays['label'][q]==1 for q in chosen['train'])==32
    assert chosen['val']==small['val'] and chosen['test']==small['test']
    assert chosen==expanded_indices(store,small,1,count=64)
    assert not set(chosen['train'])&set(chosen['val']+chosen['test'])


def test_one_sample_per_field_and_all_printed_nodes_are_selected():
    tok=Tokenizer(8);a,b=tok.node_id(4),tok.node_id(1);bar=tok.id('|')
    trace=[a,bar,a,bar,b,bar,tok.id('<PUSH>'),b,tok.id(';'),
           a,b,bar,a,b,bar,bar,tok.id('<FOUND>'),tok.id(';'),tok.yes]
    row={'index':1,'tokens':trace,'prompt_len':0,'source':0,'target':1,
         'label':1,'struct_hash':123,'split':'train','distance':1}
    groups=field_groups(row,Store(),tok,1)
    assert len(groups)==6
    stack2=next(g for g in groups if g['mark']['record']==1 and g['mark']['field']=='frontier')
    assert stack2['positions']==[9,10] and stack2['mark']['printed_stack']=={4,1}
    assert stack2['mark']['true_top']==1 and stack2['mark']['input_node']==-1
    empty=next(g for g in groups if g['mark']['record']==1 and g['mark']['field']=='candidates')
    assert empty['positions']==[] and trace[empty['close']]==bar


def test_observable_content_control_does_not_become_one_token_control():
    table={'token_features':np.arange(20).reshape(2,10),'field_length':np.array([2,0])}
    assert token_x(table,np.array([1]),4).shape==(1,1,10)
    assert np.array_equal(token_x(table,np.array([1]),4)[0,0],table['token_features'][1])
    assert exclude_current({},table,np.array([1]),None,8) is None
