import errno
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'studies/unified_training'))
import recovery


def test_user_pause_prevents_launch(tmp_path,monkeypatch):
    import dfs_400k as queue
    (tmp_path/'PAUSED_BY_USER.json').write_text('{}')
    monkeypatch.setattr(queue,'OUT',tmp_path)
    monkeypatch.setattr(queue,'ROOT',tmp_path)
    def must_not_run(*args):raise AssertionError('Paused queue attempted work')
    monkeypatch.setattr(queue,'check_storage',must_not_run)
    monkeypatch.setattr(queue,'launch_once',must_not_run)
    queue.launch(0)
    assert not (tmp_path/'outputs').exists()


def test_heartbeat_survives_full_primary(tmp_path,monkeypatch):
    original=recovery.atomic_json
    target=tmp_path/'primary/status.json';mirror=tmp_path/'mirror'
    def full(path,value):
        if Path(path)==target:raise OSError(errno.ENOSPC,'full')
        original(path,value)
    monkeypatch.setattr(recovery,'atomic_json',full)
    assert recovery.status_json(target,{'phase':'training'},mirror)
    assert json.loads((mirror/'status.json').read_text())['phase']=='training'


def test_heartbeat_survives_both_full(tmp_path,monkeypatch):
    def full(*args):raise OSError(errno.ENOSPC,'full')
    monkeypatch.setattr(recovery,'atomic_json',full)
    assert recovery.status_json(tmp_path/'status.json',{},tmp_path/'mirror') is False


def test_heartbeat_survives_full_error_log(tmp_path,monkeypatch):
    class FullStream:
        def write(self,*args):raise OSError(errno.ENOSPC,'log full')
        def flush(self):pass
    original=recovery.atomic_json;target=tmp_path/'primary/status.json'
    def full_primary(path,value):
        if Path(path)==target:raise OSError(errno.ENOSPC,'status full')
        original(path,value)
    monkeypatch.setattr(recovery,'atomic_json',full_primary)
    monkeypatch.setattr(recovery.sys,'stderr',FullStream())
    assert recovery.status_json(target,{},tmp_path/'mirror')


def test_archive_preserves_failed_output_and_resumable_run(tmp_path):
    a=tmp_path/'a';b=tmp_path/'b'
    a.mkdir();(a/'metrics.jsonl').write_text('partial')
    (b/'checkpoints').mkdir(parents=True);(b/'checkpoints/latest.pt').write_text('checkpoint')
    jobs={'jobs':[dict(name='a',output=str(a)),dict(name='b',output=str(b))]}
    moved=recovery.archive_uncheckpointed(jobs,tmp_path,1)
    assert len(moved)==1 and not a.exists()
    assert (Path(moved[0]['archive'])/'metrics.jsonl').read_text()=='partial'
    assert (b/'checkpoints/latest.pt').read_text()=='checkpoint'


def test_storage_probe_cleans_up(tmp_path):
    recovery.check_storage(tmp_path,min_bytes=0,min_inodes=0)
    assert not list(tmp_path.iterdir())


def test_supervisor_retries_once_without_changing_manifest(tmp_path,monkeypatch):
    import dfs_400k as queue
    out=tmp_path/'out';out.mkdir();(out/'manifest.json').write_text('{"jobs": []}')
    monkeypatch.setattr(queue,'ROOT',tmp_path);monkeypatch.setattr(queue,'OUT',out)
    monkeypatch.setattr(queue,'check_storage',lambda path:None)
    monkeypatch.setattr(queue,'assert_no_orphan_workers',lambda manifest:None)
    monkeypatch.setattr(queue.time,'sleep',lambda seconds:None)
    monkeypatch.setattr(queue,'write',lambda *args:None)
    calls=[]
    def attempt(pid):
        calls.append(pid)
        if len(calls)==1:raise OSError(errno.ENOSPC,'simulated full filesystem')
    monkeypatch.setattr(queue,'launch_once',attempt)
    queue.launch(0)
    assert calls==[0,0]
