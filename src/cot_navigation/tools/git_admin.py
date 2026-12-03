"""Read a private archive of an original repository's complete .git directory."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import zipfile
import zlib

from cot_navigation.tools.artifacts import sha_file
from cot_navigation.tools.restore_source import git


def restore_objects(repo, checkout, backup, receipt):
    from cot_navigation.tools.historical_evidence import Evidence
    from cot_navigation.tools.restore_source import apply_private_text, public_upstream, source_record

    names = backup/(repo+'-objects.json')
    data = backup/'private-objects.zip'
    original_files = backup/(repo+'-original-files.json')
    if (sha_file(names) != receipt['objects_sha256'] or sha_file(data) != receipt['private_objects_sha256']
            or sha_file(original_files) != receipt['original_files_sha256']):
        raise ValueError('Git object inventory checksum mismatch')
    with tempfile.TemporaryDirectory(dir=checkout.parent) as directory, zipfile.ZipFile(data) as archive:
        scratch = Path(directory)
        evidence = Evidence(scratch)
        git(evidence.checkout, 'fetch', '--quiet', '--no-tags', public_upstream(), '+refs/heads/*:refs/remotes/archive/*')
        for oid, (location, kind, digest, *ref) in json.loads(names.read_bytes()).items():
            if location == 'github':
                body = git(evidence.checkout, 'cat-file', kind, oid)
            elif location == 'evidence':
                body = evidence.source(digest)
            elif location == 'archive':
                body = evidence.archive(digest)
            elif location == 'checkout':
                namespace, name = ref
                if namespace not in ('origin', 'unified', 'rl'):
                    raise ValueError('invalid historical repository')
                record = source_record(namespace)
                overlay = evidence.directory.parent/record.get('overlay_file', namespace+'.zip')
                if sha_file(overlay) != record['overlay_sha256']:
                    raise ValueError(f'historical metadata checksum mismatch: {namespace}')
                with zipfile.ZipFile(overlay) as metadata:
                    plan = json.loads(metadata.read('restore.json'))
                    if name not in plan['files']:
                        body = git(evidence.checkout, 'show', record['commit'] + ':' + name)
                    elif name in plan.get('evidence', {}):
                        body = evidence.source(digest)
                    else:
                        blob = plan['files'][name][2]
                        body = git(evidence.checkout, 'cat-file', 'blob', blob) if blob else metadata.read('files/'+name)
                        body = apply_private_text(body, plan['text'].get(name, []), name)
            elif location == 'private':
                body = archive.read(oid)
            else:
                raise ValueError(f'unknown Git object storage: {location}')
            raw = kind.encode() + b' ' + str(len(body)).encode() + b'\0' + body
            if hashlib.sha256(body).hexdigest() != digest or hashlib.sha1(raw).hexdigest() != oid:
                raise ValueError(f'Git object mismatch: {oid}')
            obj = checkout/'.git'/'objects'/oid[:2]/oid[2:]
            obj.parent.mkdir(exist_ok=True)
            with obj.open('xb') as out:
                out.write(zlib.compress(raw))


def state(checkout):
    queries = {
        'refs': ('show-ref', '--head'),
        'reflogs': ('reflog', 'show', '--all', '--format=%gD %H %gs'),
        'objects': ('cat-file', '--batch-all-objects', '--batch-check=%(objectname) %(objecttype) %(objectsize)'),
        'index': ('ls-files', '--stage', '-z'),
    }
    result = {}
    for key, args in queries.items():
        data = git(checkout, *args)
        if key == 'objects':
            data = b'\n'.join(sorted(data.splitlines())) + b'\n'
        count = data.count(b'\0') if key == 'index' else len(data.splitlines())
        result[key] = dict(sha256=hashlib.sha256(data).hexdigest(), entries=count)
    return result


def archive_members(archive):
    names = set()
    with tarfile.open(archive, 'r:gz') as src:
        for entry in src:
            path = Path(entry.name)
            if path.parts[:1] != ('.git',) or '..' in path.parts or path in names:
                raise ValueError(f'unsafe Git archive path: {entry.name}')
            if entry.islnk():
                if Path(entry.linkname) not in names:
                    raise ValueError(f'unsafe Git archive hard link: {entry.linkname}')
            elif not (entry.isdir() or entry.isfile()):
                raise ValueError(f'unsupported Git archive member: {entry.name}')
            names.add(path)
    return names


def restore(repo, checkout, backup):
    if os.path.lexists(checkout / '.git'):
        raise FileExistsError(checkout / '.git')
    receipt = json.loads((backup / (repo + '.json')).read_bytes())
    archive = backup / (repo + '.tar.gz')
    if receipt['archive'] != archive.name or sha_file(archive) != receipt['sha256']:
        raise ValueError(f'Git administration archive mismatch: {repo}')
    names = archive_members(archive)
    if len(names) != receipt['paths'] or Path('.git/HEAD') not in names:
        raise ValueError(f'incomplete Git administration archive: {repo}')
    with tempfile.TemporaryDirectory(dir=checkout.parent) as directory:
        stage = Path(directory)
        for operation in ('--extract', '--compare'):
            subprocess.run(['tar', operation, '--gzip', '--no-same-owner', '--same-permissions',
                            '--file', str(archive), '--directory', str(stage)], check=True)
        if receipt.get('format') == 2:
            restore_objects(repo, stage, backup, receipt)
        actual = state(stage)
        if actual != receipt['git']:
            raise ValueError(f'restored Git state differs: {repo}')
        (stage/'.git').rename(checkout/'.git')
    return dict(archive_sha256=receipt['sha256'], paths=len(names), **actual)
