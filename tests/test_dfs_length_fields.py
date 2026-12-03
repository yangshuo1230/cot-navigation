import numpy as np
from cot_navigation.analysis.reachability.dfs_probe.length_fields import concatenate_states


def test_raw_concatenation_preserves_every_node_and_order():
    states=np.arange(3*2*4).reshape(3,2,4)
    x=concatenate_states(states,np.zeros((2,4)))
    assert x.shape==(2,12)
    for slot in range(3):assert np.array_equal(x[:,slot*4:(slot+1)*4],states[slot])
    assert not np.array_equal(x,concatenate_states(states[::-1],np.zeros((2,4))))


def test_distinct_lengths_have_distinct_feature_dimensions_without_padding():
    a=concatenate_states(np.ones((2,7,128)),np.zeros((7,128)))
    b=concatenate_states(np.ones((3,7,128)),np.zeros((7,128)))
    assert a.shape==(7,256) and b.shape==(7,384)
    assert (a==1).all() and (b==1).all()


def test_zero_length_has_a_separate_boundary_only_representation():
    close=np.arange(7*128).reshape(7,128)
    x=concatenate_states(np.zeros((0,7,128)),close)
    assert x.shape==(7,128) and np.array_equal(x,close)
