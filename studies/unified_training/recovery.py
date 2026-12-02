"""Small recovery helpers; training and GPU scheduling stay in the shared framework."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time


def safe_log(*parts):
    message=' '.join(map(str,parts))
    try:print(message,file=sys.stderr,flush=True)
    except OSError:
        try:
            fallback=Path('/tmp/dfs400k_queue_status/events.log')
            fallback.parent.mkdir(exist_ok=True)
            with fallback.open('a') as f:f.write(f'{time.time()} {message}\n')
        except OSError:pass


def atomic_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w') as handle:
        json.dump(value,handle,indent=2);handle.flush();os.fsync(handle.fileno())
    temporary.replace(path)


def status_json(path,value,mirror_root=None):
    """A failed heartbeat must never terminate healthy workers or the waiting queue."""
    value={**value,'supervisor_pid':os.getpid(),'updated':time.time()}
    mirror=Path(mirror_root or '/tmp/dfs400k_queue_status')/Path(path).name
    written=False
    for destination in (Path(path),mirror):
        try:atomic_json(destination,value);written=True
        except OSError as exc:
            safe_log(f'STATUS_WRITE_FAILED {destination}: {exc}')
    return written


def check_storage(path,min_bytes=20*1024**3,min_inodes=10000):
    """Check filesystem headroom plus actual write+fsync; not a quota guarantee."""
    path=Path(path);v=os.statvfs(path)
    if v.f_bavail*v.f_frsize<min_bytes or v.f_favail<min_inodes:
        raise OSError(28,f'Insufficient storage headroom at {path}')
    filename=None
    try:
        fd,filename=tempfile.mkstemp(prefix='.queue_probe_',dir=path)
        with os.fdopen(fd,'wb') as f:
            f.write(os.urandom(1024*1024));f.flush();os.fsync(f.fileno())
    finally:
        if filename:Path(filename).unlink(missing_ok=True)


def archive_uncheckpointed(manifest,output,attempt):
    """Preserve partial first segments before deterministic restart from initialization."""
    moved=[]
    for job in manifest['jobs']:
        path=Path(job['output'])
        if not path.exists() or not any(path.iterdir()) or (path/'checkpoints/latest.pt').exists():continue
        target=Path(output)/'recovery_attempts'/f'{time.time_ns()}_{attempt}'/job['name']
        target.parent.mkdir(parents=True,exist_ok=True)
        path.rename(target);moved.append(dict(job=job['name'],archive=str(target)))
    return moved


def assert_no_orphan_workers(manifest):
    configs={j['config'] for j in manifest['jobs']}
    for proc in Path('/proc').glob('[0-9]*'):
        try:args=(proc/'cmdline').read_bytes().decode(errors='replace').split('\0')
        except (FileNotFoundError,PermissionError,ProcessLookupError):continue
        if configs.intersection(args) and 'cot_navigation.cli' in args and 'train' in args:
            raise RuntimeError(f'Existing worker PID {proc.name}; refusing duplicate training')
