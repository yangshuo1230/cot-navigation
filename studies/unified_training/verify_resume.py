import json,time,math
from pathlib import Path
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
root=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified')
out=root/'outputs/dfs_clean_capacity400k_20261110'
restart=json.loads((out/'restart_validation_20261122.json').read_text())
baseline={};deadline=time.monotonic()+600
while time.monotonic()<deadline:
    status=json.loads((out/'status.json').read_text());rows=[]
    for gpu,job in status['running'].items():
        path=out/job['job']/'metrics.jsonl';last={}
        with path.open('rb') as f:
            f.seek(max(0,path.stat().st_size-65536));lines=f.read().decode(errors='replace').splitlines()
        for line in reversed(lines):
            try:r=json.loads(line)
            except ValueError:continue
            if 'total_loss' in r:last=r;break
        old=restart['saved'][job['job']]
        args=Path(f"/proc/{job['pid']}/cmdline").read_bytes().decode().split('\0')
        assert '--resume' in args and old['checkpoint'] in args
        assert job['pid']!=old['old_worker_pid'] and math.isfinite(last['total_loss'])
        baseline.setdefault(job['job'],last['step'])
        rows.append(dict(gpu=gpu,**job,checkpoint_step=old['step'],observed_initial=baseline[job['job']],
                         step=last['step'],loss=last['total_loss'],metrics_mtime=path.stat().st_mtime))
    print('PROGRESS',[(r['job'],r['step']) for r in rows],flush=True)
    if len(rows)==8 and all(r['step']>r['observed_initial'] and r['step']>r['checkpoint_step']
                           and r['metrics_mtime']>restart['restart_time'] for r in rows):
        result=dict(at=datetime.now(timezone.utc).astimezone(ZoneInfo('Asia/Shanghai')).isoformat(),
                    supervisor=restart['new_supervisor'],running=rows,pending=len(status['pending']),
                    completed=len(status['completed']),all_resumed_and_progressing=True)
        (out/'resume_verified_20261122.json').write_text(json.dumps(result,indent=2))
        print('VERIFIED',flush=True);break
    time.sleep(20)
else:raise RuntimeError('Not all resumed workers progressed within ten minutes')
