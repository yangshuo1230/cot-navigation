from pathlib import Path
import os,sys,json,subprocess,datetime,hashlib
ROOT=Path('__COT_PRIVATE_TEXT_00000__');HERE=ROOT/'research/node_family_recheck_20261028';OUT=ROOT/'outputs/node_family_recheck_20261028'
sys.path.insert(0,str(HERE/'src'))
import wandb
from cot_navigation.tracking.logger import _has_wandb_credentials
assert _has_wandb_credentials(wandb),'W&B online required'
for protocol in ('dfs_nodes','bfs_nodes'):
    assert json.loads((HERE/f'verification_{protocol}.json').read_text())['status']=='PASS'
assert len(json.loads((HERE/'manifest.json').read_text())['jobs'])==12
OUT.mkdir(parents=True,exist_ok=True);receipt=OUT/'launch_receipt.json'
if receipt.exists():raise RuntimeError('Launch receipt exists; do not launch twice')
(OUT/'source_hashes.json').write_text(json.dumps({str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.rglob('*.py')},indent=2))
with (OUT/'launcher.log').open('a') as f:
    proc=subprocess.Popen([sys.executable,str(HERE/'launch.py')],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
r=dict(pid=proc.pid,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),jobs=12,gpus=list(range(8)),output=str(OUT),group='node_family_recheck_20261028')
receipt.write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
