"""Compact read-only snapshot, including actual optimizer-update progress."""
import json,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from cot_navigation.runtime.launch import idle_gpus
OUT=ROOT/'outputs/dfs_n64_short300k_20261122'
result={'time':time.time(),'gpus':idle_gpus()}
for name in ('readiness','readiness_progress'):
 path=OUT/f'{name}.json'
 if path.exists():
  a=json.load(open(path));result[name]=dict(ready=a.get('ready_for_lr_selection'),passed=len(a['receipts']),failures=a['failures'])
for phase in ('calibration','formal'):
 for h in (0,1):
  path=OUT/f'{phase}_queue_host{h}/status.json'
  if not path.exists():continue
  q=json.load(open(path));q['n_pending']=len(q.pop('pending'));q['n_completed']=len(q.pop('completed'))
  for r in q['running'].values():
   import yaml
   out=Path(yaml.safe_load(Path(r['config']).read_text())['output_dir']);metrics=out/'metrics.jsonl'
   if metrics.exists():
    lines=metrics.read_text().splitlines()
    rows=[json.loads(x) for x in lines if x.strip()]
    r['last_step']=max((x.get('step',0) for x in rows),default=0)
    train=[x for x in rows if any('loss' in k for k in x)]
    if train:r['last_train']=train[-1]
   r.pop('config')
  result[f'{phase}_host{h}']=q
print(json.dumps(result,indent=2))
