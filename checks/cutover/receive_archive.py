"""Receive a verified inventory and ZIP packs over SSH into a resumable local archive."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
import zipfile


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b''):
        h.update(block)
    return h.hexdigest()


def file_hash(path):
    with path.open('rb') as f:
        return digest(f)


@contextmanager
def locked(path):
    with path.open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            if not path.stat().st_size:
                handle.write(b'0')
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def transfer(args, action, stage, names, index=None):
    command = ['nice', '-n', '15', 'ionice', '-c', '3', args.python, '-B', args.exporter,
               args.archive, action, '--scratch', args.scratch]
    if index is not None:
        command += ['--index', str(index)]
    ssh = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20',
           '-o', 'ServerAliveInterval=20', '-o', 'ServerAliveCountMax=3',
           '-p', str(args.port), args.host, shlex.join(command)]
    with subprocess.Popen(ssh, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL) as proc:
        try:
            seen = set()
            with tarfile.open(fileobj=proc.stdout, mode='r|*', bufsize=1 << 20) as archive:
                for member in archive:
                    if member.name not in names or member.name in seen or not member.isfile():
                        raise ValueError(f'unexpected archive member: {member.name}')
                    seen.add(member.name)
                    with archive.extractfile(member) as source, (stage/member.name).open('xb') as dest:
                        shutil.copyfileobj(source, dest, 1 << 20)
                        dest.flush()
                        os.fsync(dest.fileno())
            while proc.stdout.read(65536):
                pass
            if proc.wait() or seen != set(names):
                raise IOError(f'incomplete {action} transfer')
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def verify(folder, bounds):
    record = json.loads((folder/'receipt.json').read_bytes())
    if any(record[k] != bounds[k] for k in ('first', 'last', 'count', 'input_bytes')):
        raise ValueError(f'invalid range in {folder}')
    if file_hash(folder/'files.zip') != record['sha256']:
        raise ValueError(f'invalid ZIP hash in {folder}')
    expected = json.loads((folder/'files.json').read_bytes())
    with zipfile.ZipFile(folder/'files.zip') as archive:
        if len(expected) != bounds['count'] or sorted(expected) != sorted(archive.namelist()):
            raise ValueError(f'invalid member list in {folder}')
        for name in expected:
            with archive.open(name) as data:
                if digest(data) != expected[name]:
                    raise ValueError(f'invalid member hash: {name}')
    return record


def receive(args):
    out = args.out
    parts = out/'packs'
    parts.mkdir(parents=True, exist_ok=True)
    with locked(out/'.writer.lock'):
        if not (out/'plan.json').exists():
            with tempfile.TemporaryDirectory(dir=out) as temp:
                stage = Path(temp)
                transfer(args, 'metadata', stage, ['plan.json','inventory.sqlite','catalog.json'])
                plan = json.loads((stage/'plan.json').read_bytes())
                if file_hash(stage/'inventory.sqlite') != plan['catalog_sha256'] or json.loads(
                        (stage/'catalog.json').read_bytes())['sha256'] != plan['catalog_sha256']:
                    raise ValueError('catalog transfer digest mismatch')
                for name in ('inventory.sqlite', 'catalog.json', 'plan.json'):
                    (stage/name).replace(out/name)
        plan = json.loads((out/'plan.json').read_bytes())
        if file_hash(out/'inventory.sqlite') != plan['catalog_sha256']:
            raise ValueError('stored inventory digest mismatch')
        records = {}
        order = [*range(args.start, len(plan['packs'])), *range(min(args.start,len(plan['packs'])))]
        for index in order:
            name = f'{index:06d}'
            bounds = plan['packs'][index]
            folder = parts/name
            if folder.is_dir():
                record = verify(folder, bounds)
            else:
                if shutil.disk_usage(out).free < bounds['input_bytes'] + 64*1024**3:
                    raise OSError('local archive headroom below 64 GiB')
                for attempt in range(3):
                    try:
                        with tempfile.TemporaryDirectory(dir=parts) as tmp:
                            stage=Path(tmp)
                            transfer(args, 'pack', stage, ['receipt.json','files.json','files.zip'], index)
                            record = verify(stage, bounds)
                            stage.rename(folder)
                        break
                    except (OSError, EOFError, tarfile.ReadError) as exc:
                        if attempt == 2:
                            raise
                        print(f'Retrying pack {name}: {exc}',flush=True)
                        time.sleep(5)
            records[index] = dict(pack=name, **record)
            print(f'Verified {name}, {len(records)}/{len(order)}, {record["input_bytes"]} bytes',flush=True)
        manifest = dict(catalog_sha256=plan['catalog_sha256'], packs=[records[i] for i in sorted(records)])
        tmp = out/'manifest.writing'
        with tmp.open('w') as f:
            json.dump(manifest, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(out/'manifest.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('host', 'python', 'exporter', 'archive', 'scratch'):
        parser.add_argument('--'+key,required=True)
    parser.add_argument('--port',type=int,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--start',type=int,default=0)
    args = parser.parse_args()
    if args.start < 0:
        parser.error('--start must be nonnegative')
    receive(args)
