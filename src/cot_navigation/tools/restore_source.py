"""Restore a versioned historical source checkout and its recorded working files."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

from cot_navigation.tools.artifacts import sha_file

PROJECT = Path(__file__).resolve().parents[3]
ARCHIVE = PROJECT / 'resources' / 'legacy'
UPSTREAM = 'https://github.com/yangshuo1230/cot-navigation.git'
REPOSITORIES = ('unified', 'rl', 'origin')


def public_upstream():
    return os.environ.get('COT_LEGACY_GIT_URL', UPSTREAM)


def git(checkout, *args, input=None):
    # The checkout and index must belong to the private restore even when invoked inside a Git hook.
    env = {k:v for k,v in os.environ.items() if not k.startswith('GIT_')}
    # Git 2.25 reads HOME even when GIT_CONFIG_GLOBAL is set. Use a private location.
    env.update(HOME=str(checkout/'.git'), XDG_CONFIG_HOME=str(checkout/'.git/config-home'),
               GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM='1', GIT_ATTR_NOSYSTEM='1',
               GIT_TERMINAL_PROMPT='0')
    return subprocess.check_output(['git', '--no-optional-locks', '-c', 'core.autocrlf=false',
                                    '-c', f'core.hooksPath={os.devnull}', '-C', str(checkout), *args], env=env, input=input)


def source_record(repo):
    return json.loads((ARCHIVE/'sources.json').read_bytes())[repo]


def initialize_history(checkout, repo, record):
    """Populate only .git, leaving worktree contents untouched."""
    git(checkout, 'init', '--quiet')
    upstream = public_upstream()
    git(checkout, 'config', 'remote.origin.url', upstream)
    git(checkout, 'config', 'remote.origin.fetch', '+refs/heads/*:refs/remotes/origin/*')
    records = json.loads((ARCHIVE/'sources.json').read_bytes())
    archive_refs = dict.fromkeys([record['archive_ref'], *(r['archive_ref'] for r in records.values())])
    git(checkout, 'fetch', '--quiet', '--no-tags', upstream, *archive_refs)
    if git(checkout, 'rev-parse', 'FETCH_HEAD').decode().strip() != record['archive_commit']:
        raise ValueError(f'GitHub archive commit differs: {repo}')
    for ref, sha in record['refs'].items():
        kind = git(checkout, 'cat-file', '--batch-check=%(objecttype)', input=(sha + '\n').encode())
        if kind.strip() != b'commit':
            raise ValueError(f'historical commit missing from GitHub archives: {sha}')
        git(checkout, 'update-ref', ref, sha)
    refs = dict(line.split(' ', 1) for line in git(checkout, 'for-each-ref',
                '--format=%(refname) %(objectname)').decode().splitlines())
    if refs != record['refs'] or refs.get(record['head_ref']) != record['commit']:
        raise ValueError(f'historical git refs differ: {repo}')
    git(checkout, 'symbolic-ref', 'HEAD', record['head_ref'])
    git(checkout, 'read-tree', record['commit'])
    for key, value in record['branch_config'].items():
        git(checkout, 'config', '--local', key, value)


def verify_changes(checkout, record):
    diff = git(checkout, 'diff', '--no-ext-diff', '--no-textconv', '--no-renames', '--binary',
               '--full-index', '--src-prefix=a/', '--dst-prefix=b/', 'HEAD', '--')
    if hashlib.sha256(diff).hexdigest() != record['tracked_diff_sha256']:
        raise ValueError(f'tracked working files differ from the captured checkout: {checkout}')


def extra_path(checkout, name):
    path = checkout / name
    if Path(name).is_absolute() or '.git' in Path(name).parts or not path.resolve().is_relative_to(checkout):
        raise ValueError(f'unsafe archived path: {name}')
    return path


def attach_history(repo, checkout, git_admin=None):
    """Attach history inside an unpublished asset restore and verify the complete source tree."""
    if os.path.lexists(checkout/'.git'):
        raise FileExistsError(checkout/'.git')
    record = source_record(repo)
    administration = {}
    if git_admin is None:
        initialize_history(checkout, repo, record)
    else:
        from cot_navigation.tools.git_admin import restore
        administration['administration'] = restore(repo, checkout, git_admin)
        refs = dict(line.split(' ', 1) for line in git(checkout, 'for-each-ref',
                    '--format=%(refname) %(objectname)').decode().splitlines())
        if refs != record['refs'] or git(checkout, 'symbolic-ref', 'HEAD').decode().strip() != record['head_ref']:
            raise ValueError(f'Git administration archive belongs to another source record: {repo}')
    verify_changes(checkout, record)
    for name, (sha, mode) in record['extras'].items():
        path = extra_path(checkout, name)
        if path.is_symlink() or sha_file(path) != sha or (path.stat().st_mode & 0o777) != mode:
            raise ValueError(f'historical working file differs: {repo}/{name}')
    return dict(commit=record['commit'], head=record['head_ref'], refs=len(record['refs']),
                tracked_diff_sha256=record['tracked_diff_sha256'], extras=len(record['extras']), **administration)


def apply_private_text(payload, parts, name):
    for marker, original in parts:
        if payload.count(marker.encode()) != 1:
            raise ValueError(f'private metadata does not match: {name}')
        payload = payload.replace(marker.encode(), original.encode(), 1)
    return payload


def restore_files(checkout, record, overlay, scratch):
    if sha_file(overlay) != record['overlay_sha256']:
        raise ValueError(f'private metadata checksum mismatch: {overlay}')
    with zipfile.ZipFile(overlay) as archive:
        plan = json.loads(archive.read('restore.json'))
        files = plan['files']
        hashes = sorted({blob for _, _, blob in files.values() if blob})
        request = ''.join(sha + chr(10) for sha in hashes).encode()
        result = io.BytesIO(git(checkout, 'cat-file', '--batch', input=request))
        blobs = {}
        for sha in hashes:
            oid, kind, size = result.readline().split()
            if oid.decode() != sha or kind != b'blob':
                raise ValueError(f'missing GitHub source blob: {sha}')
            blobs[sha] = result.read(int(size))
            if result.read(1) != b'\n':
                raise ValueError(f'incomplete GitHub source blob: {sha}')
        evidence = None
        for name, (sha, mode, blob) in files.items():
            path = extra_path(checkout, name)
            if path.is_symlink():
                raise ValueError(f'unexpected symlink: {path}')
            if name in plan.get('evidence', {}):
                if evidence is None:
                    from cot_navigation.tools.historical_evidence import Evidence
                    evidence = Evidence(scratch, overlay.parent/'forensics')
                payload = evidence.source(sha)
            else:
                payload = blobs[blob] if blob else archive.read('files/' + name)
                payload = apply_private_text(payload, plan['text'].get(name, []), name)
            if hashlib.sha256(payload).hexdigest() != sha:
                raise ValueError(f'working file checksum mismatch: {name}')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            path.chmod(mode)


def restore_checkout(repo, target, metadata_dir=None):
    target = Path(target).absolute()
    if os.path.lexists(target):
        raise FileExistsError(target)
    record = source_record(repo)
    workspace = Path(os.environ.get('COT_ARTIFACT_ROOT', PROJECT/'.cot-workspace'))
    overlay = (metadata_dir or workspace/'historical-metadata') / record.get('overlay_file', repo + '.zip')
    if not overlay.is_file():
        raise FileNotFoundError(f'missing private metadata: {overlay}. Supply --metadata-dir.')
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        checkout = Path(tmp)
        initialize_history(checkout, repo, record)
        git(checkout, 'checkout-index', '--all')
        with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
            restore_files(checkout, record, overlay, scratch)
        verify_changes(checkout, record)
        checkout.rename(target)
    return dict(checkout=str(target), commit=record['commit'], head=record['head_ref'],
                refs=len(record['refs']), extras=len(record['extras']))


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repository', choices=REPOSITORIES)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--metadata-dir', type=Path,
                        help='historical-metadata directory from the server data workspace')
    args = parser.parse_args(argv)
    print(json.dumps(restore_checkout(args.repository, args.out, args.metadata_dir)))
    return 0
