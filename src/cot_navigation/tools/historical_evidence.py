"""Recover historical evidence using public source and private experiment metadata."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile
import zlib

from cot_navigation.tools.artifacts import sha_file
from cot_navigation.tools.restore_source import ARCHIVE, PROJECT, git, public_upstream


def private_directory():
    workspace = Path(os.environ.get('COT_ARTIFACT_ROOT', PROJECT/'.cot-workspace'))
    return workspace/'historical-metadata'/'forensics'


def deflate(data, level):
    compressor = zlib.compressobj(level, zlib.DEFLATED, -15)
    return compressor.compress(data) + compressor.flush()


class Evidence:
    def __init__(self, scratch, directory=None):
        self.directory = directory or private_directory()
        self.checkout = Path(scratch)/'public-evidence'
        self.pin = json.loads((ARCHIVE/'evidence.json').read_bytes())
        sources_file = self.pin.get('sources_file', 'source-manifest.json')
        recipes_file = self.pin.get('recipes_file', 'recipes.json')
        for name, key in [(sources_file, 'sources_sha256'), (recipes_file, 'recipes_sha256')]:
            if sha_file(self.directory/name) != self.pin[key]:
                raise ValueError(f'evidence inventory checksum mismatch: {name}')
        self.sources = json.loads((self.directory/sources_file).read_bytes())['sources']
        self.recipes = json.loads((self.directory/recipes_file).read_bytes())
        self.checkout.mkdir()
        git(self.checkout, 'init', '--quiet')
        git(self.checkout, 'fetch', '--quiet', '--no-tags', public_upstream(), self.pin['ref'])
        if git(self.checkout, 'rev-parse', 'FETCH_HEAD').decode().strip() != self.pin['commit']:
            raise ValueError('unexpected evidence archive revision')
        self.cache = {}

    def source(self, digest):
        if digest not in self.cache:
            record = self.sources[digest]
            data = git(self.checkout, 'cat-file', 'blob', record['blob'])
            for marker, value in record['parts']:
                if data.count(marker.encode()) != 1:
                    raise ValueError(f'private source fragment mismatch: {digest}')
                data = data.replace(marker.encode(), value.encode(), 1)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f'recovered source checksum mismatch: {digest}')
            self.cache[digest] = data
        return self.cache[digest]

    def archive(self, digest):
        receipt = self.recipes[digest]
        path = self.directory/'recipes'/(digest + '.zip')
        if sha_file(path) != receipt['recipe']:
            raise ValueError(f'evidence recipe checksum mismatch: {digest}')
        with zipfile.ZipFile(path) as archive:
            recipe = json.loads(archive.read('recipe.json'))
            parts = []
            for i, (source, level) in enumerate(recipe['steps']):
                parts.append(archive.read(str(i)))
                raw = self.source(source)
                parts.append(raw if level is None else deflate(raw, level))
            parts.append(archive.read(str(len(recipe['steps']))))
            data = b''.join(parts)
        if recipe['gzip']:
            header, trailer, (method, level) = recipe['gzip']
            if method == 'gzip':
                body = subprocess.check_output(['gzip', '-n', '-c', '-'+str(level)], input=data)[10:-8]
            elif method == 'zlib':
                body = deflate(data, level)
            else:
                raise ValueError(f'unsupported gzip implementation: {method}')
            data = bytes.fromhex(header) + body + bytes.fromhex(trailer)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'recovered evidence archive checksum mismatch: {digest}')
        return data

    def payload(self, digest):
        return self.source(digest) if digest in self.sources else self.archive(digest)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sha256')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--metadata-dir', type=Path, help='private forensics directory')
    args = parser.parse_args(argv)
    if not re.fullmatch('[a-f0-9]{64}', args.sha256):
        parser.error('expected a SHA-256 fingerprint')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as scratch:
        data = Evidence(scratch, args.metadata_dir).payload(args.sha256)
        tmp = Path(scratch)/'archive'
        with tmp.open('xb') as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.link(tmp, args.out)
    print(json.dumps(dict(path=str(args.out), sha256=args.sha256)))
    return 0
