import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path('__COT_PRIVATE_TEXT_00000__')
out=ROOT/'outputs/dfs_clean_capacity400k_20261110'
receipt=out/'launcher.json'
if receipt.exists():
    pid=json.loads(receipt.read_text())['pid']
    assert not Path(f'/proc/{pid}').exists(),f'Queue already active: {pid}'
with (out/'queue.log').open('a') as log:
    proc=subprocess.Popen([str(ROOT/'.venv/bin/python'),str(ROOT/'studies/unified_training/dfs_400k.py'),'--launch'],
        cwd=ROOT,env={**os.environ,'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'},
        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
receipt.write_text(json.dumps(dict(pid=proc.pid,log=str(out/'queue.log'))))
print(receipt.read_text())
