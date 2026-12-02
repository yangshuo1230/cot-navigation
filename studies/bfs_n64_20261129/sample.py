"""Take a bounded wall-clock sample of the live training queue."""
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

root=Path.cwd()/'outputs/bfs_n64_20261129'
host,tag,duration=sys.argv[1:]
def sample():
    state=json.loads((root/f'formal_queue_host{host}/status.json').read_text())
    jobs={}
    for item in state['running'].values():
        f=root/item['job']/'metrics.jsonl'
        if not f.exists():continue
        with f.open('rb') as stream:
            stream.seek(max(0,f.stat().st_size-180000))
            lines=stream.read().splitlines()[1:]
        for line in reversed(lines):
            if b'"optimizer_step"' not in line:continue
            try:r=json.loads(line)
            except ValueError:continue
            if 'tokens_seen' not in r or 'total_loss' not in r:continue
            jobs[item['job']]=[item['gpu'],r['optimizer_step'],r['tokens_seen']]
            break
    output=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True)
    cards=[list(map(int,line.split(','))) for line in output.splitlines()]
    return dict(t=time.time(),jobs=jobs,cards=cards)

rows=[sample()]
while time.time()-rows[0]['t']<int(duration):
    time.sleep(3)
    rows.append(sample())
(root/f'{tag}_h{host}.json').write_text(json.dumps(rows))
