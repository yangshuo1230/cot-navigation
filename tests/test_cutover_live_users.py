import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='requires Linux /proc')
def test_live_scan_finds_option_and_environment_through_an_alias(tmp_path):
    helper = Path(__file__).resolve().parents[1] / 'checks/cutover/live_users.py'
    legacy = tmp_path / 'cot-navigation-unified'
    legacy.mkdir()
    alias = tmp_path / 'short-path'
    alias.symlink_to(legacy)
    env = dict(os.environ, HOME=str(tmp_path), COT_ARTIFACT_ROOT=str(alias))
    child = subprocess.Popen([sys.executable, '-c', 'import sys; print("ready", flush=True); sys.stdin.read()',
                              '--checkpoint=' + str(alias / 'future.pt')],
                             cwd=tmp_path, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        assert child.stdout.readline().strip() == b'ready'
        result = subprocess.check_output([sys.executable, str(helper)], cwd=tmp_path, env=env)
        row = next(p for p in json.loads(result)['processes'] if p['pid'] == child.pid)
        assert str(legacy / 'future.pt') in row['paths']['argv']
        assert row['paths']['env.COT_ARTIFACT_ROOT'] == [str(legacy)]
    finally:
        child.communicate(timeout=10)
