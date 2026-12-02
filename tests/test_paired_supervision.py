"""Event-count and supervision ablations preserve inputs, pairing, and loss length."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from cot_navigation.data.dataset import collate_examples
from cot_navigation.data.mistakes import records
from cot_navigation.data.paired_natural import PairedNaturalPool, insert_events
from test_natural_mistakes import fixture, event

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'studies/correction_reproduction'))
from trace_weight import weights_from_masks, combine_length_losses


def test_masked_candidates_are_inputs_but_have_zero_direct_generation_gradient():
    tok,row,cfg=fixture()
    events=[event(records(row,tok)[0],[tok.node_id(4),tok.node_id(4)])]
    cfg.protocol.mistake_mask_errors=False
    full=insert_events(row,events,tok,cfg)
    cfg.protocol.mistake_mask_errors=True
    masked=insert_events(row,events,tok,cfg)
    assert full.tokens==masked.tokens and full.answer_index==masked.answer_index
    excluded=set(full.trace_indices)-set(masked.trace_indices)
    e=masked.meta['natural_events'][0]
    assert excluded==set(range(e['candidate_start'],e['candidate_end']+1))
    assert e['mistake_action'] in masked.trace_indices
    assert set(range(e['repair_start'],e['repair_end']))<=set(masked.trace_indices)
    arrays=[collate_examples([r],tok.pad) for r in (full,masked)]
    lengths=[]
    for a in arrays:
        lengths.append(weights_from_masks(torch.from_numpy(a['answer_mask']),torch.from_numpy(a['trace_mask']))[0])
    torch.testing.assert_close(*lengths,rtol=0,atol=0)
    assert lengths[0].item()==full.answer_index-full.prompt_len
    a=arrays[1];logits=torch.randn(1,len(masked.tokens),len(tok),requires_grad=True)
    batch={k:torch.from_numpy(a[k]) for k in ('tokens','answer_mask','trace_mask','walk_mask')}
    combine_length_losses(logits,**batch,n_task=1,n_walk=0)['total_loss'].backward()
    assert torch.count_nonzero(logits.grad[0,sorted(i-1 for i in excluded)])==0
    assert torch.count_nonzero(logits.grad[0,e['mistake_action']-1])>0
    assert torch.count_nonzero(logits.grad[0,masked.answer_index-1])>0


def test_single_event_selection_varies_by_exposure_and_is_reproducible():
    tok,row,cfg=fixture()
    cfg.protocol.paired_max_events=1;cfg.protocol.mistake_seed=0
    recs=records(row,tok)
    source_events=[event(recs[0],[tok.node_id(4)]),event(recs[2],[])]
    original=copy.deepcopy(source_events)
    pool=object.__new__(PairedNaturalPool)
    pool.cfg=cfg;pool.tok=tok;pool.events=lambda i,v:source_events
    positions=set()
    for key in range(30):
        a=pool.apply(row,0,0,event_key=key)
        b=pool.apply(row,0,0,event_key=key)
        assert a.tokens==b.tokens and len(a.meta['natural_events'])==1
        positions.add(a.meta['natural_events'][0]['original_start'])
    assert len(positions)==2 and source_events==original
    cfg.protocol.paired_max_events=0
    assert len(pool.apply(row,0,0).meta['natural_events'])==2


def test_empty_wrong_field_masks_its_premature_end_separator():
    tok,row,cfg=fixture();cfg.protocol.mistake_mask_errors=True
    got=insert_events(row,[event(records(row,tok)[0],[])],tok,cfg)
    e=got.meta['natural_events'][0]
    assert e['candidate_start']==e['candidate_end']
    assert got.tokens[e['candidate_end']]==tok.id('|')
    assert e['candidate_end'] not in got.trace_indices
    assert e['mistake_action'] in got.trace_indices


def test_length_weights_preserve_full_supervision_formula():
    for length in (0,10,128,500,2200):
        answer=torch.zeros(2,length+9);trace=torch.zeros_like(answer)
        trace[:,4:4+length]=1;answer[:,4+length]=1;trace[:,5+length]=1
        got,weights=weights_from_masks(answer,trace)
        expected=torch.full((2,),float(length))
        torch.testing.assert_close(got,expected,rtol=0,atol=0)
        torch.testing.assert_close(weights,(expected/128).clamp(1,16),rtol=0,atol=0)


def test_busy_gpu_requires_explicit_share_and_free_memory():
    from cot_navigation.experiments.scheduler import gpu_available
    row={'index':0,'idle':False,'memory_free_mb':70000}
    assert not gpu_available(row)
    assert gpu_available(row,[0])
    assert not gpu_available({**row,'memory_free_mb':1000},[0])


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_compiled_masked_loss_matches_eager_cuda():
    tok,row,cfg=fixture();cfg.protocol.mistake_mask_errors=True
    masked=insert_events(row,[event(records(row,tok)[0],[tok.node_id(4)])],tok,cfg)
    a=collate_examples([masked],tok.pad)
    batch={k:torch.from_numpy(a[k]).cuda() for k in ('tokens','answer_mask','trace_mask','walk_mask')}
    logits=torch.randn(1,len(masked.tokens),len(tok),device='cuda',requires_grad=True)
    eager=combine_length_losses(logits,**batch,n_task=1,n_walk=0)
    grad=torch.autograd.grad(eager['total_loss'],logits)[0]
    compiled=torch.compile(combine_length_losses,dynamic=True,fullgraph=True)
    got=compiled(logits,**batch,n_task=1,n_walk=0)
    compiled_grad=torch.autograd.grad(got['total_loss'],logits)[0]
    torch.testing.assert_close(got['total_loss'],eager['total_loss'],rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(compiled_grad,grad,rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(got['trace_lengths'],eager['trace_lengths'],rtol=0,atol=0)
