"""Freeze the preregistered calibration choice, without consulting test data."""
import json,math,sys,time
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from cot_navigation.data.shards import atomic_json,file_sha256
from cot_navigation.data.provenance import digest
from cot_navigation.experiments.scheduler import file_lock
OUT=ROOT/'outputs/dfs_n64_short300k_20261122'

def main():
 with file_lock(OUT/'.lr_selection.lock',blocking=False):
  if (OUT/'lr_selection.json').exists():print('LR already frozen');return
  plan=json.load(open(OUT/'calibration_plan.json'));records=[]
  for h in range(2):
   status=json.load(open(OUT/f'calibration_queue_host{h}/status.json'))
   assert not status['running'] and not status['pending'] and not status['failed'],'calibration not finished successfully'
  for j in plan['jobs']:
   cfg=yaml.safe_load(Path(j['config']).read_text());out=Path(cfg['output_dir']);path=out/'eval/free_00060000.json';report=json.load(open(path))
   assert report['step']==60000 and report['overall']['n']==512
   score=report['semantic']['joint_rate'];assert math.isfinite(score) and 0<=score<=1
   metrics=[json.loads(line) for line in (out/'metrics.jsonl').read_text().splitlines()]
   for m in metrics:
    for k,v in m.items():
     if any(s in k for s in ('loss','grad_norm')) and isinstance(v,(int,float)):assert math.isfinite(v),f'nonfinite {j["name"]} {k}'
   records.append(dict(name=j['name'],lr=j['lr'],joint_rate=score,validation=str(path),sha256=file_sha256(path)))
  scores={str(lr):sum(r['joint_rate'] for r in records if r['lr']==lr)/4 for lr in (.0003,.001)}
  selected=max((.0003,.001),key=lambda lr:(scores[str(lr)],-lr))
  manifest=json.load(open(OUT/'manifest.json'))
  for j in manifest['jobs']:
   path=Path(j['config']);cfg=yaml.safe_load(path.read_text());cfg['train']['lr']=cfg['train']['min_lr']=selected
   cfg['tracking']['notes']='20k+20k+260k; context4096; prefix_only; common constant LR selected by preregistered 8-run ID calibration'
   if 'name' in j:cfg['tracking']['variant']=j['name'].replace('/','-')
   path.write_text(yaml.safe_dump(cfg,sort_keys=False));j['config_hash']=digest(cfg)
  manifest.update(status='lr_frozen_ready_for_training',lr_config_status='frozen',selected_lr=selected)
  atomic_json(OUT/'manifest.json',manifest)
  for h in (0,1):atomic_json(OUT/f'host{h}_jobs.json',dict(host=manifest['hosts'][h],jobs=[j for j in manifest['jobs'] if j['host']==h]))
  audit_path=OUT/'readiness.json'
  if audit_path.exists():
   audit=json.load(open(audit_path));audit.update(ready_for_training=True,lr_status='frozen',selected_lr=selected);atomic_json(audit_path,audit)
  atomic_json(OUT/'lr_selection.json',dict(selected_lr=selected,macro_scores=scores,records=records,rule=plan['selection'],tie_break=plan['tie_break'],timestamp=time.time()))
  print('FROZEN_LR',selected,scores,flush=True)
if __name__=='__main__':main()
