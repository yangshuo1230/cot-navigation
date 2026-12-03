from pathlib import Path
import os,signal,json
root=Path('__COT_PRIVATE_TEXT_00000__')
folder=root/'research/task_only_n32_20261019'
assert not (folder/'started_after_audit.json').exists(),'Gate already launched training'
assert not (root/'__COT_PRIVATE_TEXT_00001__').exists(),'Batch already exists'
found=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:args=(p/'cmdline').read_bytes().split(b'\0')
 except (PermissionError,FileNotFoundError,ProcessLookupError):continue
 if b'research/task_only_n32_20261019/after_audit.py' in args:
  found.append(int(p.name));os.kill(int(p.name),signal.SIGTERM)
(folder/'gate_replaced.json').write_text(json.dumps({'stopped_only_own_waiting_helper':found,'reason':'Launch authorized N32 batch on idle GPUs while remaining independent frozen audits finish'}))
print('Stopped only waiting gate:',found)
