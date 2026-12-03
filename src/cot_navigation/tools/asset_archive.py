"""Shared layout and filesystem operations for historical asset archives."""
import os


def groups(database):
    batch, size = [], 0
    sql = "select repo,path,bytes,dev,ino,mtime from entries where kind='f' order by repo,path"
    for row in database.execute(sql):
        if batch and (size + row[2] > 512 * 1024**2 or len(batch) >= 2048):
            yield batch
            batch, size = [], 0
        batch.append(row)
        size += row[2]
    if batch:
        yield batch


def sync_dir(path):
    fd = os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
