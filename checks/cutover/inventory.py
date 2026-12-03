import argparse,os,sqlite3,stat,time
from pathlib import Path
parser=argparse.ArgumentParser(description='Inventory without following links or loading project files.')
parser.add_argument('output',type=Path)
parser.add_argument('--origin',action='store_true',help='Scan the earlier project instead of the unified and RL workspaces')
args=parser.parse_args()
a=args.output
db=sqlite3.connect(a/'assets.sqlite')
db.execute('create table entries(repo text, path text, kind text, bytes integer, dev integer, ino integer, nlink integer, mtime integer, mode integer, target text, primary key(repo,path)) without rowid')
skip={'unified':{'.venv','.git','navigation_framework'},'rl':{'.git'},'origin':{'.git','.venv'}}
roots=[('origin','cot-navigation')] if args.origin else [('unified','cot-navigation-unified'),('rl','cot-n16-rloo-pilot-20261125')]
for repo,base in roots:
 root=Path.home()/base
 def scan(folder):
  with os.scandir(folder) as handle:
   for entry in handle:
    rel=Path(entry.path).relative_to(root).as_posix()
    if rel in skip[repo]:continue
    s=entry.stat(follow_symlinks=False)
    k='l' if entry.is_symlink() else 'd' if stat.S_ISDIR(s.st_mode) else 'f' if stat.S_ISREG(s.st_mode) else 'other'
    yield (repo,rel,k,s.st_size,s.st_dev,s.st_ino,s.st_nlink,s.st_mtime_ns,s.st_mode,os.readlink(entry.path) if k=='l' else None)
    if k=='d':yield from scan(entry.path)
 rows=[]
 for item in scan(root):
  rows.append(item)
  if len(rows)==4000:
   db.executemany('insert into entries values(?,?,?,?,?,?,?,?,?,?)',rows);db.commit();rows=[];time.sleep(.06)
 db.executemany('insert into entries values(?,?,?,?,?,?,?,?,?,?)',rows);db.commit()
 print(repo,db.execute('select count(*) from entries where repo=?',(repo,)).fetchone(),flush=True)
print('DONE',flush=True)
