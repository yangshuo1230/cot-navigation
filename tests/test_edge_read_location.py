import sys
from pathlib import Path
import numpy as np
import torch
from cot_navigation.models.transformer import TransformerLM
from cot_navigation.analysis.edge_mixture import Receiver

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'studies/correction_mechanisms'))
from edge_read_location import graph_contributions,full_evaluate


def test_multirow_graph_writes_match_reference_and_causal_mask():
    torch.manual_seed(19)
    model=TransformerLM(32,3,1,16,32,64,'standard',attn_impl='sdpa').eval().requires_grad_(False)
    r=Receiver(model,[1,2,3,4,5,6,7]);start=3
    for layer in range(3):
        # Include future key 6 deliberately: earlier query rows must not read it.
        groups=[np.array([0,4,6]),np.array([1,2])]
        writes,masses=graph_contributions(r,layer,start,3,key_groups=groups,chunk=2)
        block=model.blocks[layer]
        with torch.inference_mode():
            _,weights=block.attn(block.norm1(r.before[layer]),torch.arange(7)[None],return_attn=True)
            messages=r.messages(layer)
        for i,indices in enumerate(groups):
            w=weights[0,0,start:,indices]
            np.testing.assert_allclose(masses[i].numpy(),w.sum(-1).numpy(),atol=1e-6)
            np.testing.assert_allclose(writes[i].numpy(),(w@messages[indices]).numpy(),atol=1e-6)
        delta=torch.zeros(4,16);delta[-1]=torch.arange(16)*.01
        full=full_evaluate(r,layer,start,[torch.zeros_like(delta),delta])
        suffix=r.evaluate(layer,np.stack([np.zeros(16),delta[-1].numpy()]))
        np.testing.assert_allclose(full,suffix,atol=1e-5)
