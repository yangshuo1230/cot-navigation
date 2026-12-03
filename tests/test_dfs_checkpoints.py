import json
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import time

import pytest

from cot_navigation.tools.dfs_checkpoints import CHUNK, main


@pytest.mark.parametrize("external_log", [False, True])
def test_follow_archives_complete_log_after_worker_exit(tmp_path, external_log):
    from cot_navigation.tools.dfs_checkpoints import merge_into_staging

    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_bytes(b"{}")
    (run / "grpo_21000.pt").write_bytes(b"checkpoint")
    archive = tmp_path / "archive"
    log = tmp_path / "supervisor.log" if external_log else run / "train.log"
    with ThreadPoolExecutor() as pool, log.open("wb") as stream:
        with subprocess.Popen([sys.executable, "-c", "input(); print('last batch', flush=True)"],
                              stdin=subprocess.PIPE, stdout=stream) as worker:
            args = ["follow", "--run", str(run), "--archive", str(archive), "--pid", str(worker.pid)]
            if external_log:
                args += ["--train-log", str(log)]
            follower = pool.submit(main, args)
            try:
                deadline = time.monotonic() + 10
                while not (archive / "artifacts/grpo_21000.pt").exists():
                    if follower.done():
                        follower.result()
                        pytest.fail("follow returned before worker exit")
                    assert time.monotonic() < deadline
                    time.sleep(0.02)
                assert not (archive / "artifacts/train.log").exists()
            finally:
                worker.communicate(b"finish\n", timeout=10)
            assert follower.result(timeout=10) == 0
    assert main(["snapshot", "--run", str(run), "--archive", str(archive), "--train-log", str(log)]) == 0
    restored = tmp_path / "merged"
    restored.mkdir()
    (restored / "config.json").write_bytes(b"{}")
    merge_into_staging(archive, restored)
    assert (restored / "train.log").read_bytes() == b"last batch\n"


def test_latest_checkpoint_restore_and_corrupt_chunk(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    checkpoint = "grpo_22000.pt"
    files = {"config.json": b"{}", "grpo_21000.pt": b"old",
             checkpoint: b"x" * (CHUNK + 7), "val_22000.json": b"[]"}
    for name, contents in files.items():
        (run / name).write_bytes(contents)
    (run / "grpo_23000.pt.tmp").write_bytes(b"unfinished")
    archive = tmp_path / "archive"
    snapshot = ["snapshot", "--archive", str(archive), "--run", str(run)]
    assert main(snapshot) == main(snapshot) == 0
    out = tmp_path / "restored"
    def restore(dest):
        return main(["restore", "--archive", str(archive), "--out", str(dest)])
    assert restore(out) == 0
    assert {p.name: p.read_bytes() for p in out.iterdir()} == {
        k: files[k] for k in ("config.json", checkpoint, "val_22000.json")}
    stored = archive / "artifacts" / checkpoint
    manifest = json.loads((stored / "manifest.json").read_text())
    assert len(manifest["chunks"]) == 2
    (stored / "00001").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="invalid chunk"):
        restore(tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_freeze_reproduces_receipt_and_rejects_corrupt_chunks(tmp_path, monkeypatch):
    from pathlib import Path
    from cot_navigation.tools.dfs_checkpoints import merge_into_staging
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'checks/cutover'))
    from freeze_dfs_recovery import freeze
    run = tmp_path / 'input'
    run.mkdir()
    (run / 'config.json').write_bytes(b'{}')
    (run / 'grpo_22000.pt').write_bytes(b'checkpoint A')
    archive = tmp_path / 'archive'
    snapshot = ['snapshot', '--archive', str(archive), '--run', str(run)]
    main(snapshot)
    base = tmp_path / 'first'
    base.mkdir()
    (base / 'config.json').write_bytes(b'{}')
    receipt = merge_into_staging(archive, base)
    report = tmp_path / 'restore.json'
    report.write_text(json.dumps({'dfs_recovery': {'rl/run': receipt}}))

    (run / 'grpo_23000.pt').write_bytes(b'checkpoint B')
    main(snapshot)
    frozen = tmp_path / 'frozen'
    freeze(report, 'rl/run', archive, frozen)
    original = archive / 'artifacts/grpo_22000.pt/00000'
    original.write_bytes(b'damaged')
    another = tmp_path / 'second'
    another.mkdir()
    (another / 'config.json').write_bytes(b'{}')
    assert merge_into_staging(frozen, another) == receipt
    assert (another / 'grpo_22000.pt').read_bytes() == b'checkpoint A'
    assert not (another / 'grpo_23000.pt').exists()
    with pytest.raises(ValueError, match='invalid chunk'):
        freeze(report, 'rl/run', archive, tmp_path / 'bad')
    assert not (tmp_path / 'bad').exists()
