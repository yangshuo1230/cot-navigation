"""Catalog files referenced outside the project trees and audit dangling symlinks."""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import sqlite3
import stat
from pack_assets import ROOTS

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('primary',type=Path)
    ap.add_argument('origin',type=Path)
    ap.add_argument('report',type=Path)
    args=ap.parse_args()
    companion=sqlite3.connect(args.origin)
    links=[]
    for catalog in (args.primary,args.origin):
        with sqlite3.connect(catalog) as db:
            links.extend(db.execute("select repo,path,target from entries where kind='l'"))
    counts=Counter()
    with gzip.open(args.report,'wt') as writer:
        for repo,name,value in links:
            target=Path(os.path.normpath(ROOTS[repo]/Path(name).parent/value))
            owner=next((k for k,v in ROOTS.items() if target.is_relative_to(v)),None)
            if owner is None:
                raise ValueError(f'unmapped external dependency: {repo}/{name} -> {target}')
            try:
                s=target.stat()
                exists=True
            except (FileNotFoundError,NotADirectoryError):
                exists=False
            counts[repo,owner,exists]+=1
            if owner=='wandb_logs' and exists:
                if not stat.S_ISREG(s.st_mode) or target.is_symlink():
                    raise ValueError(f'unexpected diagnostic link target: {target}')
                companion.execute('insert or ignore into entries values(?,?,?,?,?,?,?,?,?,?)',
                                  (owner,str(target.relative_to(ROOTS[owner])),'f',s.st_size,s.st_dev,s.st_ino,s.st_nlink,s.st_mtime_ns,s.st_mode,None))
            writer.write(json.dumps(dict(repo=repo,path=name,target_repo=owner,target_path=str(target.relative_to(ROOTS[owner])),existed=exists))+'\n')
    companion.commit();companion.close()
    print(json.dumps([dict(repo=r,points_to=k,existed=ex,count=n) for (r,k,ex),n in counts.items()],indent=2))

if __name__=='__main__':main()
