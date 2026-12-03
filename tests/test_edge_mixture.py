import numpy as np
import torch
from cot_navigation.models.transformer import TransformerLM
from cot_navigation.analysis.reachability.edge_mixture import Receiver,rotate_direction


def test_row_reconstruction_and_batched_suffix_match_full_hook():
    torch.manual_seed(1)
    model=TransformerLM(32,3,2,16,32,64,'standard',attn_impl='sdpa').eval().requires_grad_(False)
    r=Receiver(model,[1,2,3,4,5,6,7])
    for layer in range(3):
        _,error=r.row(layer);assert error<1e-5
        delta=np.random.default_rng(layer).normal(size=16).astype(np.float32)*.1
        logits=r.evaluate(layer,np.stack([np.zeros(16),delta]))
        np.testing.assert_allclose(logits[0],r.logits.numpy(),atol=1e-5)
        np.testing.assert_allclose(logits[1],r.full_hook(layer,delta),atol=1e-5)


def test_direction_controls_preserve_scores_norm_and_edit_size():
    rng=np.random.default_rng(3);mu=rng.normal(size=16);w=rng.normal(size=(16,24))
    result=rotate_direction(mu,w,[0,1,2],10,-1,seed=7)
    assert result is not None
    new,random,errors=result
    assert new@w[:,10]<mu@w[:,10]
    for k in ['true_score_error','norm_error','edit_norm_error']:assert errors[k]<1e-8
