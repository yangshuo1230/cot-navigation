from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import pytest
from cot_navigation.sft.reachability import frontier_curriculum
from cot_navigation.evaluation.reachability import milestone


def test_curriculum_refuses_mismatched_inputs_before_training(tmp_path, monkeypatch):
    parent=tmp_path/'parent.pt'
    parent.write_bytes(b'weights')
    pools={n:str(n) for n in (16,32,64)}
    monkeypatch.setattr(frontier_curriculum,'ContextStore',lambda path:SimpleNamespace(fingerprint=path))
    ref=tmp_path/'config.json'
    expected=dict(depth=6,protocol='explicit',sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
                  pools={str(n):v for n,v in pools.items()})
    for change,message in [({'pools':{}},'pool fingerprints'),({'sha256':'old'},'SHA-256'),({'depth':12},'depth')]:
        ref.write_text(json.dumps({**expected,**change}))
        with pytest.raises(ValueError,match=message):
            frontier_curriculum.train(6,'explicit',ref,parent,pools,tmp_path/'run')
        assert not (tmp_path/'run/config.json').exists()


def test_milestone_reuse_requires_both_files_and_identity(tmp_path):
    report=tmp_path/'report';pred=tmp_path/'pred';receipt=tmp_path/'receipt'
    report.write_text('report');pred.write_text('predictions')
    identity={'step':2,'panel':'tiny'}
    receipt.write_text(json.dumps(dict(identity=identity,report=str(report),
        report_sha256=milestone.file_sha256(report),predictions_sha256=milestone.file_sha256(pred))))
    assert milestone.reusable(receipt,identity,report,pred)
    assert not milestone.reusable(receipt,{**identity,'step':4},report,pred)
    report.write_text('bad')
    assert not milestone.reusable(receipt,identity,report,pred)
    report.write_text('report');pred.unlink()
    assert not milestone.reusable(receipt,identity,report,pred)


def test_tuning_profile_uses_private_cache_and_restores_environment(tmp_path, monkeypatch):
    import os
    key = 'ab/' + '0'*64 + '.best_config'
    profile = tmp_path/'profile.json'
    profile.write_text(json.dumps({key: {'XBLOCK': 128}}))
    monkeypatch.setenv('TORCHINDUCTOR_CACHE_DIR', 'previous')
    with milestone.tuning_cache(profile) as identity:
        private = Path(os.environ['TORCHINDUCTOR_CACHE_DIR'])
        assert identity == hashlib.sha256(profile.read_bytes()).hexdigest()
        assert json.loads((private/key).read_text()) == {'XBLOCK': 128}
    assert not private.exists()
    assert os.environ['TORCHINDUCTOR_CACHE_DIR'] == 'previous'


def test_tuning_profile_rejects_non_cache_paths(tmp_path):
    profile = tmp_path/'invalid.json'
    profile.write_text(json.dumps({'../escape': {}}))
    with pytest.raises(ValueError, match='tuning records'):
        with milestone.tuning_cache(profile):
            pytest.fail('unexpected cache entry')
    assert not (tmp_path/'escape').exists()
