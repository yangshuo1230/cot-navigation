import json,os,signal,subprocess,time
from pathlib import Path
import torch
root=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified')
out=root/'outputs/dfs_clean_capacity400k_20261110'
old=json.loads((out/'launcher.json').read_text())['pid']
args=Path(f'/proc/{old}/cmdline').read_bytes().decode().split('\0')
assert str(root/'studies/unified_training/dfs_400k.py') in args
status=json.loads((out/'status.json').read_text());saved={}
assert len(status['running'])==8
for item in status['running'].values():
    cp=out/item['job']/'checkpoints/latest.pt'
    assert cp.exists(),f'Wait for first checkpoint: {item["job"]}'
    data=torch.load(cp,map_location='cpu',weights_only=False)
    assert data['step']>=10000
    saved[item['job']]=dict(step=data['step'],checkpoint=str(cp),old_worker_pid=item['pid'])
    del data
record=dict(previous_supervisor=old,saved=saved,stop_time=time.time())
(out/'restart_validation_20261122.json').write_text(json.dumps(record,indent=2))
os.kill(old,signal.SIGTERM)
for _ in range(90):
    if not Path(f'/proc/{old}').exists():break
    time.sleep(1)
assert not Path(f'/proc/{old}').exists(),'Old supervisor did not stop'
assert all(not Path(f'/proc/{v["old_worker_pid"]}').exists() for v in saved.values())
subprocess.run([str(root/'.venv/bin/python'),str(root/'outputs/performance/unified_20261110/start_queue.py')],cwd=root,check=True)
record['new_supervisor']=json.loads((out/'launcher.json').read_text())['pid']
record['restart_time']=time.time()
(out/'restart_validation_20261122.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record),flush=True)
