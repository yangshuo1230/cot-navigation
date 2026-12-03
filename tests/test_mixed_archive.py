import pytest
import torch

from cot_navigation.analysis.reachability.natural_mixed import verify_rows
from cot_navigation.analysis.reachability.retained_checkpoint import checkpoint_for
from cot_navigation.sft.checkpoint import save_training_checkpoint
from cot_navigation.tools.artifacts import sha_file


def test_recover_frozen_pt_archive_name(tmp_path):
    run = tmp_path / "run"
    cache = tmp_path / "weights"
    latest = save_training_checkpoint(run / "checkpoints", {"step": 400000, "model": torch.arange(32)}, 1)
    expected = sha_file(latest)
    latest.unlink()
    periodic = latest.with_name("step_00400000.pt")
    assert sha_file(periodic) != expected
    with pytest.raises(ValueError, match="cannot reproduce"):
        checkpoint_for(run, 400000, "0"*64, cache)
    path = checkpoint_for(run, 400000, expected, cache)
    assert sha_file(path) == expected
    assert not latest.exists()
    periodic.unlink()
    assert checkpoint_for(run, 400000, expected, cache) == path
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="cached checkpoint differs"):
        checkpoint_for(run, 400000, expected, cache)


def test_completed_trace_cannot_skip_identity_or_population_checks():
    ident = {"model":{"id":"model"}, "task":"main", "task_identity":{"queries":[8,9], "labels":[0,1]}}
    result = {"identity":ident, "complete":False, "rows":[{"query_id":8, "label":0}]}
    assert verify_rows(result, ident) == result["rows"]
    result["complete"] = True
    with pytest.raises(ValueError, match="completion count"):
        verify_rows(result, ident)
    result["rows"].append({"query_id":9, "label":1})
    with pytest.raises(ValueError, match="identity differs"):
        verify_rows(result, {**ident,"task":"other"})
    assert verify_rows(result, ident) == result["rows"]
