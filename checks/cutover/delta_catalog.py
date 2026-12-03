"""Capture added, changed and deleted entries between two completed inventory scans."""
import argparse
import json
from pathlib import Path
import sqlite3
import tempfile

from pack_assets import file_hash, sync_dir


def build(before, after, destination):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)
        with sqlite3.connect(stage / 'assets.sqlite', uri=True) as db:
            for name, path in (('old', before), ('new', after)):
                db.execute(f'attach database ? as {name}', (path.resolve().as_uri() + '?mode=ro&immutable=1',))
            schema, = db.execute("select sql from new.sqlite_master where name='entries'").fetchone()
            db.execute(schema)
            db.execute('create table removed(repo text, path text, primary key(repo,path)) without rowid')
            db.execute("""insert into removed select o.repo, o.path from old.entries o
                          left join new.entries n using(repo,path) where n.path is null""")
            # Changes of inode identity matter for preserving hard links.
            db.execute("""insert into main.entries
                          select n.* from new.entries n left join old.entries o using(repo,path)
                          where o.path is null or
                            (n.kind,n.bytes,n.dev,n.ino,n.nlink,n.mtime,n.mode,n.target)
                            is not (o.kind,o.bytes,o.dev,o.ino,o.nlink,o.mtime,o.mode,o.target)""")
            counts = dict(db.execute('select kind,count(*) from main.entries group by kind'))
            removed, = db.execute('select count(*) from removed').fetchone()
        result = dict(before_sha256=file_hash(before), after_sha256=file_hash(after),
                      delta_sha256=file_hash(stage / 'assets.sqlite'), added_or_modified=counts, removed=removed)
        (stage / 'delta.json').write_text(json.dumps(result, indent=2) + '\n')
        stage.rename(destination)
        sync_dir(destination.parent)
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('before', 'after', 'destination'):
        ap.add_argument(key, type=Path)
    args = ap.parse_args()
    print(json.dumps(build(args.before, args.after, args.destination), indent=2))
