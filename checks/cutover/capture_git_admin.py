"""Capture and verify the private Git directories for this project handoff."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from cot_navigation.tools.artifacts import sha_file
from cot_navigation.tools.git_admin import archive_members, state
from cot_navigation.tools.restore_source import git


def compare(archive, worktree, expected):
    dot = worktree / '.git'
    current = {Path('.git')} | {p.relative_to(worktree) for p in dot.rglob('*')}
    if expected != current:
        raise ValueError(f'Git paths differ at {worktree}: {len(expected ^ current)}')
    subprocess.run(['tar','--compare','--gzip','--file',str(archive),'--directory',str(worktree)], check=True)


def sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def capture(repo, archive, test):
    receipt = archive.with_name(archive.name.removesuffix('.tar.gz') + '.json')
    if receipt.exists() or test.exists():
        raise FileExistsError('capture receipt and verification paths must be new')
    dot = repo / '.git'
    if not dot.is_dir() or dot.is_symlink():
        raise ValueError(f'expected an independent repository: {repo}')
    if any(dot.rglob('*.lock')) or (dot/'objects/info/alternates').exists():
        raise ValueError(f'active Git transaction or external object database: {repo}')
    with tempfile.NamedTemporaryFile(dir=archive.parent, prefix=".git-admin-", suffix=".tar.gz") as temp:
        pending = Path(temp.name)
        subprocess.run(['tar','--create','--sort=name','--format=posix','--pax-option=delete=atime,delete=ctime',
                        '--use-compress-program=gzip -1','--file',str(pending),'--directory',str(repo),'.git'],check=True)
        sync(pending)
        paths = archive_members(pending)
        compare(pending,repo,paths)
        test.mkdir(mode=0o700)
        subprocess.run(['tar','--extract','--gzip','--same-permissions','--file',str(pending),'--directory',str(test)],check=True)
        compare(pending,test,paths)
        expected = state(repo)
        if state(test) != expected:
            raise ValueError(f'Git-level round trip differs for {repo}')
        git(test, 'fsck', '--full')
        result = dict(archive=archive.name,sha256=sha_file(pending),bytes=pending.stat().st_size,paths=len(paths),git=expected)
        if archive.exists():
            # An interrupted publication may have installed the data before its receipt.
            if sha_file(archive) != result['sha256']:
                raise ValueError(f'existing archive differs from the current capture: {archive}')
        else:
            os.link(pending, archive)
        with tempfile.NamedTemporaryFile(mode='w', dir=archive.parent) as metadata:
            json.dump(result, metadata, indent=2)
            metadata.write('\n')
            metadata.flush()
            os.fsync(metadata.fileno())
            os.link(metadata.name, receipt)
        sync(archive.parent)
        return result


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ['repo','archive','test']:
        ap.add_argument(name,type=Path)
    args=ap.parse_args()
    print(json.dumps(capture(args.repo,args.archive,args.test),indent=2))
