"""Pairing must preserve query, variant, complete clean suffix and split."""
from types import SimpleNamespace

import numpy as np
import pytest

from cot_navigation.data.reachability.mistakes import records
from cot_navigation.data.reachability.paired_natural import insert_events, PairedNaturalPool
from test_natural_mistakes import fixture, event


def test_multiple_insertions_recover_exact_full_clean_trajectory():
    tok,row,cfg=fixture()
    recs=records(row,tok)
    got=insert_events(row,[event(recs[0],[tok.node_id(4)]),event(recs[2],[])],tok,cfg)
    recovered=[];cursor=0
    for e in got.meta['natural_events']:
        recovered.extend(got.tokens[cursor:e['bad_start']]);cursor=e['repair_start']
        assert got.tokens[e['repair_start']:e['repair_end']]==row.tokens[e['original_start']:e['original_end']]
    recovered.extend(got.tokens[cursor:])
    assert recovered==row.tokens
    assert got.meta['index']==row.meta['index'] and got.tokens[:row.prompt_len]==row.tokens[:row.prompt_len]
    assert got.tokens[got.answer_index:]==row.tokens[row.answer_index:]


def test_context_overflow_keeps_clean_suffix_instead_of_truncating():
    tok,row,cfg=fixture()
    cfg.model.max_seq_len=len(row.tokens)
    assert insert_events(row,[event(records(row,tok)[0],[])],tok,cfg) is row


def test_lookup_is_exact_variant_and_rejects_unmined_heldout():
    pool=object.__new__(PairedNaturalPool)
    pool.prepared=SimpleNamespace(arrays={'query_offsets':np.array([0,2,4])},variants=lambda index:2)
    pool.arrays={'covered':np.array([True,True,False,False]),
        'event_offsets':np.array([0,1,2,2,2]),
        'plans':np.array([[1,2,3,4,5],[6,7,8,9,10]]),
        'prediction_offsets':np.array([0,1,3]),'predictions':np.array([21,22,23])}
    assert pool.events(0,0)[0]['predicted']==[21]
    assert pool.events(0,1)[0]['predicted']==[22,23]
    with pytest.raises(ValueError,match='not mined'):pool.events(1,0)


def test_no_natural_error_returns_original_clean_row_without_mutating_metadata():
    _,row,_=fixture()
    pool=object.__new__(PairedNaturalPool)
    pool.events=lambda index,variant:[]
    before=dict(row.meta)
    assert pool.apply(row,0,0) is row
    assert row.meta==before and not row.meta.get('mistake')
