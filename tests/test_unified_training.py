import copy
import importlib.util
from pathlib import Path

import pytest
import torch

from cot_navigation.config import load_config
from cot_navigation.data.generate import generate_context
from cot_navigation.data.scale_prepared import prepare_variants
from cot_navigation.data.dataset import ContextStore
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.training.trainer import Trainer, TrainError
from cot_navigation.training.length_loss import combine_length_losses
from cot_navigation.training.loss import combine_losses
from test_train import _write_cfg


@pytest.mark.parametrize('protocol', ['dfs_state', 'dfs_nodes'])
def test_flat_training_and_resume(tmp_path, protocol):
    cfg = load_config([_write_cfg(tmp_path/'cfg', tmp_path/'out', 4, tmp_path/'data')])
    cfg.protocol.name = protocol
    cfg.protocol.trajectory_variants = 2
    cfg.train.scale_roots = (cfg.data.root,)
    cfg.train.scale_weights = (1.0,)
    cfg.train.scale_stage_ends = (2,4)
    cfg.train.scale_stage_weights = (1.,1.)
    cfg.train.evaluate_previous_stage = True
    cfg.train.free_eval_interval = 2
    cfg.train.flat_prepared_cache = True
    cfg.train.render_cache_limit = 2
    cfg.train.semantic_evaluation = True
    cfg.train.free_gen_samples = 4
    cfg.train.trace_weight_policy = 'actual_length'
    generate_context(cfg.data, resume=False)
    store=ContextStore(cfg.data.root)
    prepare_variants(store,cfg,Tokenizer.from_config(cfg),protocol)
    t=Trainer(cfg)
    t.fit()
    t._evaluate('free')
    assert (tmp_path/'out/checkpoints/stage_00000002.pt').exists()
    assert list((tmp_path/'out/eval').glob('panel_00000004_*.json'))
    assert len(t.render_cache) <= 2
    resumed=Trainer(cfg,resume=str(tmp_path/'out/checkpoints/step_00000002.pt'))
    resumed.fit()
    for k,v in t.raw.state_dict().items():
        assert torch.equal(v,resumed.raw.state_dict()[k])
    cfg.train.trace_weight_policy='fixed'
    with pytest.raises(TrainError,match='trace_weight_policy'):
        Trainer(cfg,resume=str(tmp_path/'out/checkpoints/latest.pt'))


def test_length_loss_matches_existing_worker():
    root=Path.cwd()
    spec=importlib.util.spec_from_file_location('legacy_length',root/'studies/correction_reproduction/trace_weight.py')
    legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
    logits=torch.randn(3,300,10,requires_grad=True)
    tokens=torch.randint(0,10,(3,300))
    answer=torch.zeros_like(tokens,dtype=torch.bool);answer[:,290]=True
    trace=torch.zeros_like(answer);trace[:,20:290]=True;trace[:,40:55]=False
    walk=torch.zeros_like(answer)
    a=combine_length_losses(logits,tokens,answer,trace,walk,3,0)
    b=legacy.combine_length_losses(logits,tokens,answer,trace,walk,3,0)
    assert torch.equal(a['total_loss'],b['total_loss'])
    ga=torch.autograd.grad(a['total_loss'],logits,retain_graph=True)[0]
    gb=torch.autograd.grad(b['total_loss'],logits)[0]
    assert torch.equal(ga,gb)


