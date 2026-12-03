import os
from pathlib import Path

import pytest

from cot_navigation import cli
from cot_navigation.tools.prepare_workspace import prepare


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value)
    return path


def test_workspace_combines_variants_and_relocates(tmp_path):
    base = tmp_path / "before"
    snapshot = base / "snapshot"
    for name in ("unified", "rl", "origin"):
        write(snapshot / name / "outputs/run/common", name)
        write(snapshot / name / f"outputs/run/{name}", name)
    write(snapshot / "rl/outputs/file_or_dir/item", "rl")
    write(snapshot / "unified/outputs/file_or_dir", "unified")
    presets = base / "package/configs"
    for root, label in [(presets, "native"), (snapshot / "unified/configs", "archive")]:
        write(root / "experiments/small.yaml", label)
        write(root / "generated/run.yaml", label)
    out = base / "runtime"
    prepare(snapshot, out, presets)
    with pytest.raises(FileExistsError):
        prepare(snapshot, out, presets)
    with pytest.raises(ValueError):
        prepare(snapshot, snapshot / "unsafe", presets)
    with pytest.raises(ValueError):
        prepare(snapshot, presets / "unsafe", presets)
    base.rename(tmp_path / "after")
    out = tmp_path / "after/runtime"
    assert (out / "configs/experiments/small.yaml").read_text() == "native"
    assert (out / "configs/generated/run.yaml").read_text() == "archive"
    assert (out / "outputs/run/common").read_text() == "unified"
    assert (out / "outputs/file_or_dir").read_text() == "unified"
    assert (out / "history/rl/outputs/file_or_dir/item").read_text() == "rl"
    for name in ("unified", "rl", "origin"):
        assert (out / f"outputs/run/{name}").read_text() == name
        assert (out / f"history/{name}/outputs/run/common").read_text() == name
    (out / "configs/generated/run.yaml").write_text("new config")
    assert (out / "history/unified/configs/generated/run.yaml").read_text() == "archive"
    (out / "outputs/new").mkdir()
    assert not (out / "history/unified/outputs/new").exists()


def test_cli_workspace_scopes_cwd_and_environment(tmp_path, monkeypatch):
    start = Path.cwd()
    monkeypatch.setenv("COT_ARTIFACT_ROOT", "prior")
    def dispatch(stage, args):
        assert (stage, args) == ("tools", ["smoke", "--help"])
        assert Path.cwd() == tmp_path
        assert os.environ["COT_ARTIFACT_ROOT"] == str(tmp_path)
        raise RuntimeError("end")
    monkeypatch.setattr(cli, "_dispatch", dispatch)
    with pytest.raises(RuntimeError, match="end"):
        cli.main(["--workspace", str(tmp_path), "tools", "smoke", "--help"])
    assert Path.cwd() == start
    assert os.environ["COT_ARTIFACT_ROOT"] == "prior"


def test_frozen_queue_paths_follow_workspace_without_changing_identity(tmp_path, monkeypatch):
    from cot_navigation.tools.artifacts import ARCHIVED_PROJECT, artifact_path
    from cot_navigation.tools.bfs_queue.evaluate import task_ready, tasks_for
    old = ARCHIVED_PROJECT / "outputs/demo"
    manifest = {"jobs": [{"name": "demo", "host": 0, "output": str(old)}]}
    plan = {"base_global_steps": [300000]}
    task, = tasks_for(manifest, plan, 0)
    monkeypatch.delenv("COT_ARTIFACT_ROOT", raising=False)
    assert artifact_path(old) == old
    monkeypatch.setenv("COT_ARTIFACT_ROOT", str(tmp_path))
    write(tmp_path / "outputs/demo/checkpoints/milestone_00300000.pt", "checkpoint")
    assert task_ready(task)
    assert tasks_for(manifest, plan, 0) == [task]
    assert task["output"] == str(old)
    assert artifact_path(ARCHIVED_PROJECT / "src/trainer.py") == ARCHIVED_PROJECT / "src/trainer.py"
    neighbor = ARCHIVED_PROJECT.with_name(ARCHIVED_PROJECT.name + "-extra") / "data"
    assert artifact_path(neighbor) == neighbor


def test_bfs_retained_milestone_still_requires_final_reports(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from cot_navigation.tools.bfs_queue import jobs, train

    job = jobs.Job("arm", tmp_path / "cfg", [], tmp_path, 300000)
    cfg = SimpleNamespace(
        train=SimpleNamespace(stage="A", eval_interval=10000, free_eval_interval=10000,
                              evaluate_previous_stage=False),
    )
    monkeypatch.setattr(jobs, "load_config", lambda *args: cfg)
    monkeypatch.setattr(jobs, "checkpoint_step", lambda path: int(path.read_text()))
    last = write(tmp_path / "checkpoints/milestone_00300000.pt", "300000")
    for kind in ("teacher_forced", "free"):
        assert not train.completion_ready(job)
        write(tmp_path / f"eval/{kind}_00300000.json", json.dumps({"step": 300000, "overall": {"n": 512}}))
    assert train.completion_ready(job)
    assert not jobs.job_complete(job)
    last.write_text("60000")
    assert not train.completion_ready(job)
