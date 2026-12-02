"""Continuation may append future stages, never revise past data or reset LR."""
import sys
from pathlib import Path

import pytest
import torch

from cot_navigation.config import AppConfig,DataConfig,ShapeSpec,SplitsSpec
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.training.schedule import WarmupCosine
from cot_navigation.training.trainer import _arch_snapshot, _check_resume, TrainError


def snapshots():
    data=DataConfig('context_graph',16,24,{'main':ShapeSpec(4,4)},SplitsSpec(10,2,2),'unused')
    cfg=AppConfig(output_dir='unused',data=data);cfg.train.max_steps=210000
    cfg.train.scale_roots=('small','large')
    cfg.train.scale_stage_ends=(70000,140000,210000)
    cfg.train.scale_stage_weights=(1.,0.,.3,.7,.1,.9)
    tok=Tokenizer.from_config(cfg)
    old=_arch_snapshot(cfg,tok,'unchanged-manifest')
    cfg.train.max_steps=280000
    cfg.train.scale_stage_ends+=(280000,)
    cfg.train.scale_stage_weights+=(.06,.94)
    return old,_arch_snapshot(cfg,tok,'unchanged-manifest')


def test_append_after_original_horizon_is_allowed():
    old,new=snapshots()
    notes=_check_resume(old,new)
    assert len(notes)==3
    assert any('scale_stage_ends' in n for n in notes)


@pytest.mark.parametrize('field,value',[
    ('scale_stage_ends',[70000,150000,210000,280000]),
    ('scale_stage_weights',[0.,1.,.3,.7,.1,.9,.06,.94]),
    ('scale_roots',['changed','large']),
    ('mistake_rate',.9),
])
def test_continuation_rejects_rewriting_past_or_changing_task(field,value):
    old,new=snapshots();new[field]=value
    with pytest.raises(TrainError):_check_resume(old,new)


def test_lr_continues_at_saved_floor_instead_of_restarting_cosine():
    opt=torch.optim.AdamW(torch.nn.Linear(2,2).parameters(),lr=.001)
    original=WarmupCosine(opt,2000,210000,.001,.0001)
    original.updates=210000
    resumed=WarmupCosine(opt,2000,280000,.001,.0001)
    resumed.load_state_dict(original.state_dict())
    assert resumed.max_steps==210000
    assert resumed.lr_at(210000)==pytest.approx(.0001)
    assert resumed.lr_at(279999)==pytest.approx(.0001)


def test_external_checkpoint_is_used_until_new_output_has_a_resume_checkpoint():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'studies/correction_reproduction'))
    from suite import Job
    job=Job('example',Path('config.yaml'),[],Path('new-output'),280000,
            arm='correction',resume_from=Path('parent/checkpoints/latest.pt'))
    cmd=job.command();assert cmd[cmd.index('--resume')+1]=='parent/checkpoints/latest.pt'
    cmd=job.command(Path('new-output/checkpoints/latest.pt'))
    assert cmd[cmd.index('--resume')+1]=='new-output/checkpoints/latest.pt'
