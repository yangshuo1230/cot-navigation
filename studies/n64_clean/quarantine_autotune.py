"""Quarantine stable malformed cache JSON only; leave live trainers untouched."""
import json,sys,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from cot_navigation.data.shards import atomic_json
OUT=ROOT/'outputs/dfs_n64_short300k_20261122'
def main():
 events=[];checked=0
 for host in (0,1):
  base=OUT/f'runtime_host{host}/inductor'
  for path in base.rglob('*.best_config'):
   if 'processes' in path.relative_to(base).parts:continue
   try:
    first=path.read_bytes();checked+=1
    try:json.loads(first);continue
    except json.JSONDecodeError:pass
    time.sleep(.2);second=path.read_bytes()
    if first!=second:continue
    try:json.loads(second);continue
    except json.JSONDecodeError as error:reason=str(error)
    target=path.with_name(path.name+'.invalid_'+str(time.time_ns()));path.rename(target)
    events.append(dict(original=str(path),archive=str(target),sha256=hashlib.sha256(second).hexdigest(),reason=reason))
   except FileNotFoundError:continue
 receipt=OUT/f'cache_quarantine_{time.time_ns()}.json';atomic_json(receipt,dict(checked=checked,quarantined=events))
 print(json.dumps(dict(checked=checked,quarantined=events,receipt=str(receipt))),flush=True)
if __name__=='__main__':main()
