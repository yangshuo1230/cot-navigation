"""Archive an inactive owned cache, verify every byte, then redirect its old path."""
import hashlib,json,os,shutil,tarfile,time
from pathlib import Path

source=Path('/tmp/torchinductor_yangshuo')
destination=Path('/mnt/ningxuefei/yangshuo/container_root_migration_20261122')
active=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified/outputs/performance/unified_20261122/inductor_train')
archive=destination/'torchinductor_yangshuo.tar.gz'
backup=Path('/tmp/torchinductor_yangshuo.migration_verified_20261122')
assert source.is_dir() and not source.is_symlink() and not backup.exists() and not archive.exists()
assert source.stat().st_uid==os.getuid() and active.is_dir()
destination.mkdir(parents=True,exist_ok=True)
assert os.statvfs(destination).f_bavail*os.statvfs(destination).f_frsize>30*1024**3

def assert_no_open_source():
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid!=os.getuid():continue
            for fd in (proc/'fd').iterdir():
                try:target=os.readlink(fd)
                except OSError:continue
                if target.startswith(str(source)+'/'):
                    raise RuntimeError(f'Cache still open by PID {proc.name}: {target}')
        except (FileNotFoundError,PermissionError,ProcessLookupError):continue

assert_no_open_source()
files={}
for base,dirs,names in os.walk(source):
    for name in dirs+names:
        path=Path(base)/name
        assert not path.is_symlink() and path.stat().st_uid==os.getuid()
    for name in names:
        path=Path(base)/name;s=path.stat();assert path.is_file()
        files[str(path.relative_to(source))]={'bytes':s.st_size,'mtime_ns':s.st_mtime_ns}
print('INVENTORY',len(files),sum(x['bytes'] for x in files.values()),flush=True)

partial=archive.with_suffix('.gz.partial')
with tarfile.open(partial,'w:gz',compresslevel=1) as tar:
    for i,(name,info) in enumerate(files.items(),1):
        path=source/name
        h=hashlib.sha256()
        with path.open('rb') as f:
            while chunk:=f.read(4*1024**2):h.update(chunk)
        info['sha256']=h.hexdigest()
        tar.add(path,arcname=name,recursive=False)
        if i%20000==0:print('ARCHIVED',i,flush=True)
partial.replace(archive)
with archive.open('rb') as f:os.fsync(f.fileno())
(destination/'file_manifest.json').write_text(json.dumps(files))
verified=set()
with tarfile.open(archive,'r|gz') as tar:
    for member in tar:
        assert member.isfile() and member.name in files
        h=hashlib.sha256()
        with tar.extractfile(member) as f:
            while chunk:=f.read(4*1024**2):h.update(chunk)
        assert h.hexdigest()==files[member.name]['sha256'],member.name
        verified.add(member.name)
assert verified==set(files)
current={str(p.relative_to(source)) for p in source.rglob('*') if p.is_file()}
assert current==set(files)
for name,info in files.items():
    s=(source/name).stat()
    assert (s.st_size,s.st_mtime_ns)==(info['bytes'],info['mtime_ns']),f'Cache changed: {name}'
assert_no_open_source()
source.rename(backup)
try:source.symlink_to(active,target_is_directory=True)
except BaseException:
    backup.rename(source);raise
assert source.resolve()==active.resolve() and backup.parent==Path('/tmp')
shutil.rmtree(backup)
receipt=dict(source=str(source),redirect=str(active),archive=str(archive),files=len(files),
    original_bytes=sum(x['bytes'] for x in files.values()),archive_bytes=archive.stat().st_size,
    all_files_sha256_verified=True,completed=time.time(),root_free_bytes=shutil.disk_usage('/').free)
(destination/'receipt.json').write_text(json.dumps(receipt,indent=2))
print('COMPLETE',json.dumps(receipt),flush=True)
