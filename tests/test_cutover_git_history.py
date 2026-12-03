import hashlib
import json
import os
import subprocess
import zipfile

import pytest

from cot_navigation.tools import restore_source as source


def test_archive_restores_named_refs_and_dirty_files_and_rejects_wrong_content(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path/'config-home'))
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', os.devnull)
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    old, archive = tmp_path/'old', tmp_path/'archive'
    old.mkdir()
    archive.mkdir()
    def git(*args):
        return subprocess.check_output(['git', '-C', str(old), *args])
    git('init', '--quiet')
    git('symbolic-ref', 'HEAD', 'refs/heads/main')
    tracked = old/'tracked.txt'
    tracked.write_bytes(b'committed\n')
    git('add', 'tracked.txt')
    git('-c', 'user.name=fixture', '-c', 'user.email=fixture@localhost',
        'commit', '--quiet', '-m', 'base')
    commit = git('rev-parse', 'HEAD').decode().strip()
    git('branch', 'experiment')
    git('update-ref', 'refs/remotes/origin/main', commit)
    tracked.write_bytes(b'uncommitted edit\n')
    diff = git('diff', '--binary', '--full-index')
    extra = b'untracked script\n'
    meta = archive/'metadata'
    meta.mkdir()
    with zipfile.ZipFile(meta/'rl.zip', 'w') as z:
        z.writestr('files/tracked.txt', tracked.read_bytes())
        original = git('rev-parse', 'HEAD:tracked.txt').decode().strip()
        z.writestr('restore.json', json.dumps({
            'files': {'tracked.txt': [hashlib.sha256(tracked.read_bytes()).hexdigest(), 0o644, None],
                      'study.py': [hashlib.sha256(extra).hexdigest(), 0o644, original]},
            'text': {'study.py': [['committed', 'untracked script']]}}))
    archive_remote = tmp_path/'remote.git'
    subprocess.run(['git', 'clone', '--bare', str(old), str(archive_remote)], check=True)
    subprocess.run(['git', '--git-dir', str(archive_remote), 'branch', 'archive-rl', commit], check=True)
    monkeypatch.setattr(source, 'UPSTREAM', archive_remote.as_uri())
    record = dict(commit=commit, head_ref='refs/heads/main',
                  refs={ref:commit for ref in ('refs/heads/main','refs/heads/experiment','refs/remotes/origin/main')},
                  branch_config={'branch.main.remote':'origin', 'branch.main.merge':'refs/heads/main'},
                  tracked_diff_sha256=hashlib.sha256(diff).hexdigest(),
                  archive_commit=commit, archive_ref='refs/heads/archive-rl',
                  extras={'study.py':[hashlib.sha256(extra).hexdigest(), 0o644]},
                  overlay_sha256=source.sha_file(meta/'rl.zip'))
    (archive/'sources.json').write_text(json.dumps({'rl':record}))
    monkeypatch.setattr(source, 'ARCHIVE', archive)
    restored = tmp_path/'restored'
    source.main(['rl', '--metadata-dir', str(meta), '--out', str(restored)])
    assert source.git(restored, 'symbolic-ref', 'HEAD').strip() == b'refs/heads/main'
    assert source.git(restored, 'rev-parse', '--abbrev-ref', '@{upstream}').strip() == b'origin/main'
    assert (restored/'tracked.txt').read_bytes() == tracked.read_bytes()
    assert (restored/'study.py').read_bytes() == extra

    stage = tmp_path/'staged'
    stage.mkdir()
    (stage/'tracked.txt').write_bytes(b'different snapshot\n')
    with pytest.raises(ValueError, match='tracked working files differ'):
        source.attach_history('rl', stage)
    assert (stage/'tracked.txt').read_bytes() == b'different snapshot\n'

    # Private Git recovery keeps old HEAD locations, the original index and local refs.
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'checks/cutover'))
    from capture_git_admin import capture
    private = tmp_path / 'private'
    private.mkdir()
    archive_file = private / 'rl.tar.gz'
    receipt = capture(old, archive_file, tmp_path / 'capture-verification')
    assert json.loads((private / 'rl.json').read_bytes()) == receipt
    complete = tmp_path / 'complete'
    complete.mkdir()
    (complete / 'tracked.txt').write_bytes(tracked.read_bytes())
    (complete / 'study.py').write_bytes(extra)
    (complete / 'study.py').chmod(0o644)
    proof = source.attach_history('rl', complete, private)
    assert proof['administration']['reflogs']['entries'] > 0
    assert (complete / '.git/logs/HEAD').read_bytes() == (old / '.git/logs/HEAD').read_bytes()
    assert (complete / '.git/index').read_bytes() == (old / '.git/index').read_bytes()
    with archive_file.open('ab') as stream:
        stream.write(b'damage')
    other = tmp_path / 'damaged'
    other.mkdir()
    with pytest.raises(ValueError, match='Git administration archive mismatch'):
        source.attach_history('rl', other, private)
    assert not (other / '.git').exists()
