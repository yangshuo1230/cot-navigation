"""Export one archive pack or its frozen catalog for a remote receiver, over standard output."""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tarfile
import tempfile

from pack_assets import BLOCK, file_hash, groups, pack


def emit(base, files, compress=False):
    with tarfile.open(fileobj=sys.stdout.buffer, mode='w|gz' if compress else 'w|') as out:
        for name in files:
            out.add(base / name, arcname=name, recursive=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('archive', type=Path)
    ap.add_argument('action', choices=('metadata', 'pack'))
    ap.add_argument('--index', type=int)
    ap.add_argument('--scratch', type=Path, required=True)
    args = ap.parse_args()
    archive = args.archive.resolve()
    inventory = archive / 'inventory.sqlite'
    cache = args.scratch / (archive.name + '-export-plan.json')
    if not cache.exists():
        with sqlite3.connect(inventory.as_uri() + '?mode=ro&immutable=1', uri=True) as db:
            bounds = [dict(first=list(rows[0][:2]), last=list(rows[-1][:2]), count=len(rows),
                           input_bytes=sum(row[2] for row in rows)) for rows in groups(db)]
        plan = dict(catalog_sha256=file_hash(inventory), packs=bounds)
        if plan['catalog_sha256'] != json.loads((archive/'catalog.json').read_bytes())['sha256']:
            raise ValueError('catalog mismatch')
        with tempfile.NamedTemporaryFile(dir=args.scratch, mode='w', delete=False) as f:
            json.dump(plan, f)
        Path(f.name).replace(cache)
    if args.action == 'metadata':
        with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
            root=Path(tmp)
            for name, src in [('catalog.json', archive/'catalog.json'), ('inventory.sqlite', inventory),
                              ('plan.json', cache)]:
                (root/name).symlink_to(src)
            with gzip.GzipFile(fileobj=sys.stdout.buffer, mode='wb', compresslevel=1) as stream:
                with tarfile.open(fileobj=stream, mode='w|', dereference=True) as out:
                    for name in ('catalog.json','inventory.sqlite','plan.json'):
                        out.add(root/name, arcname=name, recursive=False)
        return
    plan = json.loads(cache.read_bytes())
    if args.index is None or not 0 <= args.index < len(plan['packs']):
        ap.error('invalid pack index')
    name = f'{args.index:06d}'
    shared = archive / 'packs' / name
    files = ('receipt.json', 'files.json', 'files.zip')
    if (shared/'receipt.json').is_file():
        emit(shared, files)
        return
    row = plan['packs'][args.index]
    if shutil.disk_usage(args.scratch).free < row['input_bytes'] + 3 * 1024**3:
        raise OSError('local staging headroom below 3 GiB')
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        with sqlite3.connect(inventory.as_uri() + '?mode=ro&immutable=1', uri=True) as db:
            rows = list(db.execute("""select repo,path,bytes,dev,ino,mtime from entries where kind='f'
                                     and (repo,path)>=(?,?) and (repo,path)<=(?,?) order by repo,path""",
                                   [*row['first'], *row['last']]))
        if len(rows) != row['count'] or sum(r[2] for r in rows) != row['input_bytes']:
            raise ValueError('pack boundaries differ from frozen catalog')
        target = Path(tmp)/name
        pack(rows, target, 40 * BLOCK)
        emit(target, files)


if __name__ == '__main__':
    main()
