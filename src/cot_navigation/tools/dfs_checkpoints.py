"""Preserve DFS GRPO run files in the chunk format used by the production recovery."""
import argparse
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import select
import tempfile
import time

from cot_navigation.tools.artifacts import sha_file

CHUNK = 768 * 1024
RUN_FILE = re.compile(r'config\.json|grpo_\d{5}\.pt|(?:val|test)_\d{5}\.json')


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_artifact(folder, writer=None):
    manifest = json.loads((folder / 'manifest.json').read_bytes())
    full = hashlib.sha256()
    total = 0
    for i, expected in enumerate(manifest['chunks']):
        data = (folder / f'{i:05d}').read_bytes()
        if len(data) > CHUNK or hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f'invalid chunk {i} in {folder}')
        if writer is not None:
            writer.write(data)
        full.update(data)
        total += len(data)
    if (full.hexdigest(), total) != (manifest['sha256'], manifest['bytes']):
        raise ValueError(f'invalid artifact: {folder}')
    return manifest


def synced_write(path, data):
    with path.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def publish(path, artifacts, name=None):
    name = path.name if name is None else name
    target = artifacts / name
    if target.exists():
        manifest = read_artifact(target)
        if manifest['name'] != name or manifest['sha256'] != sha_file(path):
            raise ValueError(f'published file differs from local file: {path}')
        return
    with tempfile.TemporaryDirectory(dir=artifacts, prefix='.staging-') as tmp:
        stage = Path(tmp)
        chunks = []
        full = hashlib.sha256()
        size = 0
        with path.open('rb') as f:
            for data in iter(lambda:f.read(CHUNK), b''):
                synced_write(stage / f'{len(chunks):05d}', data)
                chunks.append(hashlib.sha256(data).hexdigest())
                full.update(data)
                size += len(data)
        manifest = dict(name=name, sha256=full.hexdigest(), bytes=size, chunks=chunks)
        synced_write(stage/'manifest.json', json.dumps(manifest,indent=2).encode())
        read_artifact(stage)
        if sha_file(path) != manifest['sha256']:
            raise ValueError(f'local file changed during publication: {path}')
        sync_dir(stage)
        stage.rename(target)
        sync_dir(artifacts)


def snapshot(run, artifacts, seen):
    for p in sorted(run.iterdir()):
        if not RUN_FILE.fullmatch(p.name):
            continue
        info=p.stat()
        identity=(info.st_dev,info.st_ino,info.st_mtime_ns,info.st_size)
        if seen.get(p.name) != identity:
            publish(p,artifacts)
            seen[p.name]=identity


def merge_into_staging(archive, run):
    """Merge a published DFS recovery snapshot into a private, restored run directory."""
    artifacts = archive / 'artifacts'
    # The production supervisor publishes train.log only after the worker exits.
    folders = sorted(path for path in artifacts.iterdir()
                     if RUN_FILE.fullmatch(path.name) or path.name == 'train.log')
    names = {p.name for p in folders}
    checkpoints = sorted(name for name in names if name.startswith('grpo_'))
    if 'config.json' not in names or not checkpoints:
        raise ValueError(f'missing DFS recovery configuration or checkpoint in {archive}')
    base_config = run / 'config.json'
    if not base_config.is_file() or base_config.is_symlink():
        raise ValueError(f'missing base run configuration: {run}')
    # Both writers save arbitrary binary model and optimizer state. A matching
    # checkpoint binds this branch to its history even if two configs are equal.
    base_checkpoints = {p.name for p in run.glob('grpo_?????.pt')}
    if base_checkpoints and base_checkpoints.isdisjoint(checkpoints):
        raise ValueError(f'no common checkpoint between restored run and recovery archive: {run}')

    added, matched = {}, {}
    for folder in folders:
        dest = run / folder.name
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError(f'invalid published artifact: {folder}')
        if os.path.lexists(dest):
            if dest.is_symlink() or not dest.is_file():
                raise ValueError(f'invalid base run artifact: {dest}')
            manifest = read_artifact(folder)
            if sha_file(dest) != manifest['sha256']:
                raise ValueError(f'DFS recovery conflicts with existing file: {dest}')
            matched[folder.name] = manifest['sha256']
        else:
            with dest.open('xb') as writer:
                manifest = read_artifact(folder, writer)
                writer.flush()
                os.fsync(writer.fileno())
            if sha_file(dest) != manifest['sha256']:
                raise ValueError(f'DFS recovery write verification failed: {dest}')
            added[folder.name] = manifest['sha256']
        if manifest['name'] != folder.name:
            raise ValueError(f'DFS recovery artifact name mismatch: {folder}')
    sync_dir(run)
    return dict(added=added, matched=matched, latest_checkpoint=checkpoints[-1])


def restore(artifacts, out, step):
    if os.path.lexists(out):
        raise FileExistsError(out)
    available = sorted(p.name for p in artifacts.glob('grpo_*.pt') if RUN_FILE.fullmatch(p.name) and (p/'manifest.json').is_file())
    if not available:
        raise FileNotFoundError(f'no published DFS checkpoint in {artifacts}')
    checkpoint = available[-1] if step is None else f'grpo_{step:05d}.pt'
    if checkpoint not in available:
        raise FileNotFoundError(artifacts/checkpoint)
    val = 'val_'+checkpoint[5:-3]+'.json'
    names=['config.json',checkpoint]
    if (artifacts/val/'manifest.json').is_file():
        names.append(val)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix='.restore-') as tmp:
        stage=Path(tmp)
        for name in names:
            with (stage/name).open('xb') as f:
                manifest=read_artifact(artifacts/name,f)
                f.flush();os.fsync(f.fileno())
            if manifest['name']!=name or sha_file(stage/name)!=manifest['sha256']:
                raise ValueError(f'restore checksum or filename mismatch: {name}')
        sync_dir(stage)
        stage.rename(out)
        sync_dir(out.parent)
    return checkpoint


def main(argv):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='action',required=True)
    for name in ('snapshot','follow','restore'):
        cmd=commands.add_parser(name)
        cmd.add_argument('--archive',type=Path,required=True)
        if name=='restore':
            cmd.add_argument('--out',type=Path,required=True)
            cmd.add_argument('--step',type=int)
        else:
            cmd.add_argument('--run',type=Path,required=True)
            cmd.add_argument('--train-log', type=Path,
                             help='Archive this log as train.log. With follow, wait for the worker to exit.')
        if name=='follow':
            cmd.add_argument('--pid',type=int,required=True)
    args=parser.parse_args(argv)
    artifacts=args.archive/'artifacts'
    if args.action=='restore':
        print(restore(artifacts,args.out,args.step))
        return 0
    seen={}
    if not (args.run/'config.json').is_file():
        parser.error('the initialized run directory must contain config.json')
    args.archive.mkdir(parents=True,exist_ok=True)
    with (args.archive/'.archive.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        artifacts.mkdir(exist_ok=True)
        if args.action=='snapshot':
            snapshot(args.run,artifacts,seen)
            if args.train_log is not None:
                publish(args.train_log, artifacts, 'train.log')
            return 0
        fd=os.pidfd_open(args.pid)
        try:
            poll=select.poll()
            poll.register(fd,select.POLLIN)
            while True:
                finished=bool(poll.poll(0))
                try:
                    snapshot(args.run,artifacts,seen)
                    if finished:
                        log = args.train_log if args.train_log is not None else args.run / 'train.log'
                        if args.train_log is not None or log.exists():
                            publish(log, artifacts, 'train.log')
                except OSError as error:
                    if error.errno not in (errno.ENOSPC,errno.EDQUOT,errno.EIO):
                        raise
                    print(f'archive retry: {error}',flush=True)
                    time.sleep(30)
                    continue
                if finished:
                    return 0
                poll.poll(10000)
        finally:
            os.close(fd)
