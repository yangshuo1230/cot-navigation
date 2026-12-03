"""Exact actual corruption rates, paired exposure, and checkpoint continuation."""
import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from cot_navigation.data.reachability.paired_natural import insert_events,matched_training_row
from cot_navigation.data.reachability.mistakes import records
from test_natural_mistakes import fixture,event


def make_trainer(rate,completed=0):
    tok,base,cfg=fixture()
    cfg.train.effective_query_batch_size=64
    cfg.protocol.paired_pool_fraction=.6
    cfg.protocol.mistake_rate=rate
    t=SimpleNamespace(cfg=cfg,completed=completed,
        augmentation_rngs={k:np.random.default_rng(v) for k,v in [('mistake',739),('trajectory',727)]})
    def render(index,*,path_index=0):
        t.last_coordinate=(index,path_index)
        return replace(base,meta={**base.meta,'index':index,'variant':path_index})
    t._render_task=render
    def apply(row,index,variant):
        return insert_events(row,[event(records(row,tok)[0],[])],tok,cfg)
    t.correction_catalog=SimpleNamespace(
        sample_coordinates=lambda label,rng:(int(rng.integers(1,8)),int(rng.integers(4))),apply=apply)
    return t


def run(t,count):
    output=[]
    for _ in range(count):
        variant=int(t.augmentation_rngs['trajectory'].integers(4))
        clean=t._render_task(0,path_index=variant)
        row=matched_training_row(t,0,variant,clean)
        output.append((t.last_coordinate,bool(row.meta['matched_pool']),bool(row.meta.get('mistake')),tuple(row.tokens)))
    return output


def test_rates_are_actual_and_all_arms_share_query_variant_exposure():
    results=[run(make_trainer(rate),1000) for rate in [0,.3,.6]]
    for rows,n_bad in zip(results,[0,300,600]):
        assert sum(r[1] for r in rows)==600
        assert sum(r[2] for r in rows)==n_bad
    assert [r[:2] for r in results[0]]==[r[:2] for r in results[1]]==[r[:2] for r in results[2]]


def test_resume_reconstructs_slot_and_restores_same_rng_exposure():
    original=make_trainer(.3)
    run(original,64)
    restored=make_trainer(.3,completed=1)
    for key,rng in original.augmentation_rngs.items():
        restored.augmentation_rngs[key].bit_generator.state=copy.deepcopy(rng.bit_generator.state)
    assert run(original,200)==run(restored,200)
