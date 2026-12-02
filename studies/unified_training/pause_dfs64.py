import hashlib,json,os,signal,time
from pathlib import Path
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
root=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified')
out=root/'outputs/dfs_clean_capacity400k_20261110'
manifest=json.loads((out/'manifest.json').read_text())
configs={j['config'] for j in manifest['jobs']}
at=lambda:datetime.now(timezone.utc).astimezone(ZoneInfo('Asia/Shanghai')).isoformat()
def write(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)
write(out/'PAUSED_BY_USER.json',dict(at=at(),reason='User requested pause pending curriculum/mixed/N100 design; preserve checkpoints; do not auto-resume.'))
before=json.loads((out/'status.json').read_text())
write(out/'status_before_pause_20261122.json',before)
pid=json.loads((out/'launcher.json').read_text())['pid']
if Path(f'/proc/{pid}/cmdline').exists():
    args=Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
    assert str(root/'studies/unified_training/dfs_400k.py') in args
    os.kill(pid,signal.SIGTERM)
    for _ in range(90):
        if not Path(f'/proc/{pid}').exists():break
        time.sleep(1)
    assert not Path(f'/proc/{pid}').exists(),'Supervisor has not exited'
remaining=[]
for p in Path('/proc').glob('[0-9]*'):
    try:args=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
    except (FileNotFoundError,PermissionError,ProcessLookupError):continue
    if 'cot_navigation.cli' in args and configs.intersection(args):remaining.append(p.name)
assert not remaining,remaining
import torch
records=[]
for job in manifest['jobs']:
    p=Path(job['output']);latest=p/'checkpoints/latest.pt'
    if not latest.exists():continue
    data=torch.load(latest,map_location='cpu',weights_only=False)
    record=dict(name=job['name'],resumable_step=data['step'],checkpoint=str(latest),
                checkpoint_files=sorted(x.name for x in latest.parent.glob('*.pt')))
    h=hashlib.sha256()
    with latest.open('rb') as f:
        while chunk:=f.read(1024*1024):h.update(chunk)
    record['sha256']=h.hexdigest();records.append(record);del data
result=dict(phase='paused_by_user',at=at(),supervisor_stopped=pid,active_workers=0,
            pending_count=len(before['pending']),preserved=records)
write(out/'pause_receipt_20261122.json',result)
write(out/'queue_status.json',dict(phase='paused_by_user',at=at(),running=0,pending=len(before['pending']),preserved_runs=len(records)))
write(out/'status.json',dict(completed=before['completed'],running={},pending=before['pending'],
                          paused=[r['name'] for r in records],phase='paused_by_user',at=at()))
print(json.dumps(result,indent=2),flush=True)
