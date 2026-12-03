import pytest

from cot_navigation.rl.reachability.dfs_grpo import validate_run_config


def test_relocated_resume_preserves_provenance_and_checks_identity():
    saved = dict(parent='/old/parent.pt', sha256='weight-id', dataset='pool-id',
                 updates=50000, resume='outputs/grpo_10000.pt')
    moved = {**saved, 'parent': '/new/parent.pt'}
    del moved['resume']
    validate_run_config(saved, moved, continuing=True)
    assert saved['parent'] == '/old/parent.pt'
    for key, value in [('sha256', 'different'), ('dataset', 'other'), ('updates', 20000),
                       ('resume', '/other/branch.pt')]:
        with pytest.raises(ValueError):
            validate_run_config(saved, {**moved, key: value}, continuing=True)
    with pytest.raises(ValueError):
        validate_run_config(saved, moved, continuing=False)
