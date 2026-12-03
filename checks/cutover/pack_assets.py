"""Pack the two inventories without following symlinks. Commit each verified pack independently."""
import argparse
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import sys
import tempfile
import time
import zipfile

# The exporter can also run from a recovered checkout before it is installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from cot_navigation.tools.artifacts import sha_file as file_hash
from cot_navigation.tools.asset_archive import groups, sync_dir

BLOCK = 1 << 20
ROOTS = {'unified': Path.home()/'cot-navigation-unified',
         'rl': Path.home()/'cot-n16-rloo-pilot-20261125',
         'origin': Path.home()/'cot-navigation', 'wandb_logs': Path.home()/'.cache/wandb/logs'}


def check_file(fd, row):
    s = os.fstat(fd)
    matching_object = stat.S_ISREG(s.st_mode) and (s.st_dev,s.st_ino)==row[3:5]
    if matching_object and (s.st_size,s.st_mtime_ns)==(row[2],row[5]):
        return False
    if matching_object and row[1].endswith(('.log','.jsonl')) and s.st_size>row[2]:
        return True
    else:
        raise RuntimeError(f'file changed since inventory: {row[0]}/{row[1]}')


def pack(rows, target, rate):
    if target.exists():
        record = json.loads((target/'receipt.json').read_text())
        if record['count'] != len(rows) or record['first'] != list(rows[0][:2]) or record['last'] != list(rows[-1][:2]) or file_hash(target/'files.zip') != record['sha256']:
            raise ValueError(f'inconsistent published pack: {target}')
        return record
    start = time.monotonic()
    byte_count = 0
    with tempfile.TemporaryDirectory(dir=target.parent,prefix='.packing-') as tmp:
        stage = Path(tmp)
        bundle = stage/'files.zip'
        expected = {}
        growing_logs = []
        with zipfile.ZipFile(bundle,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
            for row in rows:
                repo, name = row[:2]
                path = ROOTS[repo]/name
                key = repo+'/'+name
                value = hashlib.sha256()
                with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW),'rb') as reader:
                    growing = check_file(reader.fileno(),row)
                    remaining = row[2]
                    with archive.open(key,'w',force_zip64=True) as writer:
                        while remaining:
                            chunk=reader.read(min(remaining,BLOCK))
                            if not chunk:raise ValueError(f'file truncated: {key}')
                            remaining-=len(chunk)
                            writer.write(chunk)
                            value.update(chunk)
                            byte_count += len(chunk)
                            delay = byte_count/rate-(time.monotonic()-start)
                            if delay > .01:
                                time.sleep(delay)
                    if check_file(reader.fileno(),row) or growing:
                        reader.seek(0)
                        prefix=hashlib.sha256()
                        remaining=row[2]
                        while remaining:
                            chunk=reader.read(min(remaining,BLOCK))
                            if not chunk:raise ValueError(f'log truncated: {key}')
                            prefix.update(chunk);remaining-=len(chunk)
                        if prefix.digest()!=value.digest():raise ValueError(f'log prefix changed: {key}')
                        growing_logs.append(key)
                expected[key] = value.hexdigest()
        with bundle.open('rb') as f:
            os.fsync(f.fileno())
        with zipfile.ZipFile(bundle) as archive:
            if archive.namelist() != list(expected):
                raise ValueError(f'archive member list mismatch: {target}')
            for key, sha in expected.items():
                with archive.open(key) as f:
                    if hashlib.file_digest(f,'sha256').hexdigest() != sha:
                        raise ValueError(f'archive SHA-256 mismatch: {key}')
        record = dict(first=list(rows[0][:2]), last=list(rows[-1][:2]), count=len(rows),
                      input_bytes=byte_count, archive_bytes=bundle.stat().st_size, sha256=file_hash(bundle), growing_log_prefixes=growing_logs)
        for name, data in [('receipt.json',record),('files.json',expected)]:
            with (stage/name).open('x') as writer:
                json.dump(data,writer,sort_keys=True)
                writer.flush()
                os.fsync(writer.fileno())
        sync_dir(stage)
        stage.rename(target)
        sync_dir(target.parent)
        return record


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('catalog',type=Path)
    ap.add_argument('destination',type=Path)
    ap.add_argument('--mib-per-second',type=int,default=64)
    args=ap.parse_args()
    if args.mib_per_second<=0:ap.error('rate must be positive')
    dest=args.destination.resolve()
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    with (dest/'.writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        catalog=dest/'inventory.sqlite'
        if not catalog.exists():
            with tempfile.NamedTemporaryFile(dir=dest,delete=False) as f:
                part=Path(f.name)
            try:
                shutil.copyfile(args.catalog,part)
                with part.open('rb') as f:os.fsync(f.fileno())
                if file_hash(args.catalog)!=file_hash(part):raise ValueError('catalog copy failed')
                part.rename(catalog);sync_dir(dest)
            finally:part.unlink(missing_ok=True)
        elif file_hash(catalog)!=file_hash(args.catalog):raise ValueError('catalog identity changed')
        catalog_info = dict(sha256=file_hash(catalog), original_roots={k:str(v) for k,v in ROOTS.items()})
        info = dest/'catalog.json'
        if info.exists():
            previous = json.loads(info.read_text())
            if previous['sha256']!=catalog_info['sha256'] or any(catalog_info['original_roots'].get(k)!=v for k,v in previous['original_roots'].items()):
                raise ValueError('catalog metadata mismatch')
        else:
            with (dest/'catalog.writing').open('w') as writer:
                json.dump(catalog_info,writer);writer.flush();os.fsync(writer.fileno())
            (dest/'catalog.writing').replace(info);sync_dir(dest)
        db=sqlite3.connect(f'{catalog.as_uri()}?mode=ro&immutable=1',uri=True)
        parts=dest/'packs';parts.mkdir(exist_ok=True)
        receipts=[]
        for index, rows in enumerate(groups(db)):
            target=parts/f'{index:06d}'
            while True:
                try:
                    if shutil.disk_usage(dest).free < 512*1024**3:raise OSError(errno.ENOSPC,'low shared disk headroom')
                    record=pack(rows,target,args.mib_per_second*BLOCK)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.ENOSPC,errno.EDQUOT):raise
                    print('storage wait',index,str(exc),flush=True);time.sleep(60)
            receipts.append(dict(pack=target.name,**record))
            print(json.dumps(receipts[-1]),flush=True)
        manifest=dict(catalog_sha256=file_hash(catalog),packs=receipts)
        tmp=dest/'manifest.writing'
        with tmp.open('w') as f:
            json.dump(manifest,f,indent=2);f.flush();os.fsync(f.fileno())
        tmp.replace(dest/'manifest.json');sync_dir(dest)


if __name__=='__main__':main()
