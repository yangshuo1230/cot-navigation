"""Bundle changed compiler-cache files locally and publish each verified batch atomically."""
import argparse
import fcntl
import hashlib
import json
import os
import select
import shutil
import stat
import tempfile
import time
import zipfile
from pathlib import Path

HOUR = 3600
MANIFEST = '_batch.json'
OUT = Path(__file__).resolve().parents[2] / 'outputs/dfs_n64_extend_20261124'


def cache_dir(host):
    return Path('/dev/shm') / f'cot-n64-extend-{os.getuid()}-h{host}'


def transient(name):
    return name in ('locks', '__pycache__', '.archive.log') or name.startswith(('tmp.', 'tmp_','tmp-')) or name.endswith(('.tmp', '.lock'))


def signature(s):
    return [s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def archive(source, dest, known, final=False):
    changed = {}
    cutoff = time.time_ns() - 60 * 10**9
    with tempfile.TemporaryDirectory(dir=source.parent, prefix='.n64-archive-') as tmp:
        local = Path(tmp) / 'batch.zip'
        with zipfile.ZipFile(local, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for folder, dirs, names in os.walk(source):
                dirs[:] = sorted(d for d in dirs if not transient(d))
                for name in sorted(names):
                    if transient(name):
                        continue
                    path = Path(folder) / name
                    key = path.relative_to(source).as_posix()
                    try:
                        s = path.lstat()
                        sig = signature(s)
                        if not stat.S_ISREG(s.st_mode) or sig == known.get(key) or (not final and s.st_mtime_ns > cutoff):
                            continue
                        with path.open('rb') as r:
                            data = r.read()
                            if signature(os.fstat(r.fileno())) != sig or len(data) != s.st_size:
                                continue
                    except FileNotFoundError:
                        continue
                    z.writestr(key, data)
                    changed[key] = sig
            if not changed:
                return
            z.writestr(MANIFEST, json.dumps(changed, separators=(',', ':')))
        digest = sha(local)
        stage = dest / '.uploading'
        with local.open('rb') as r, stage.open('wb') as w:
            shutil.copyfileobj(r, w, 1024 * 1024)
            w.flush()
            os.fsync(w.fileno())
        if sha(stage) != digest:
            raise OSError('archive checksum mismatch')
        target = dest / f'{time.time_ns()}-{digest[:12]}.zip'
        stage.replace(target)
        known.update(changed)
        print('Published', target.name, len(changed), 'files', local.stat().st_size, 'bytes', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', type=int, choices=[0,1], required=True)
    parser.add_argument('--pid', type=int, required=True)
    args = parser.parse_args()
    source = cache_dir(args.host)
    dest = OUT / 'compiler_cache_archives' / f'host{args.host}'
    dest.mkdir(parents=True, exist_ok=True)
    with (source / '.archive.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        known = {}
        for path in sorted(dest.glob('*.zip')):
            with zipfile.ZipFile(path) as z:
                known.update(json.loads(z.read(MANIFEST)))
        try:
            pidfd = os.pidfd_open(args.pid)
        except ProcessLookupError:
            pidfd = None
        while True:
            final = pidfd is None or bool(select.select([pidfd], [], [], 0)[0])
            try:
                archive(source, dest, known, final)
            except OSError as exc:
                print('Retry after 5 minutes:', exc, flush=True)
                time.sleep(300)
                continue
            if final:
                break
            select.select([pidfd], [], [], HOUR)


if __name__ == '__main__':
    main()
