"""Exercise public entry points outside the checkout with explicit output paths."""
from pathlib import Path

from cot_navigation.cli import main
from test_train import _write_cfg


def test_generate_prepare_train_and_evaluate(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    data = tmp_path / 'data'
    unused = tmp_path / 'original-run'
    fit = tmp_path / 'candidate-run'
    cfg = str(_write_cfg(tmp_path / 'config', unused, 2, data))
    for op in ('generate', 'validate', 'prepare'):
        assert main(['data', op, '--config', cfg]) == 0
    assert main(['sft', 'standard', '--config', cfg, '--out', str(fit)]) == 0
    ck = fit / 'checkpoints/latest.pt'
    assert ck.is_file()
    assert main(['evaluation', '--config', cfg, '--out', str(tmp_path / 'evaluation'),
                 '--checkpoint', str(ck)]) == 0
    assert not unused.exists()
