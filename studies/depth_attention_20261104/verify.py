import json,gzip,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
plan=json.loads((R/'plan.json').read_text());models=json.loads((R/'models.json').read_text());spec={r['index']:r for r in plan['queries']};counts={}
assert len(spec)==36 and len(models)==8
assert all(sum(r['split']==s and r['label']==l for r in spec.values())==9 for s in ['val','test'] for l in [0,1])
for m in models:
 assert '/hard/dfs_state/' in m['checkpoint'] and m['step']==1000000
 assert hashlib.sha256(Path(m['checkpoint']).read_bytes()).hexdigest()==m['sha256']
 seen=set();n=0
 for line in gzip.open(R/(m['name']+'.events.jsonl.gz'),'rt'):
  r=json.loads(line);seen.add(r['index']);n+=1;assert r['sha256']==spec[r['index']]['sha256'];assert len(r['groups'])==m['depth'];assert all(abs(sum(g)-1)<1e-4 for g in r['groups']);assert all(len(v)==m['depth'] for v in r['routes'].values());assert all(k['position']<=r['q'] for top in r['top'] for k in top)
 assert seen==set(spec);counts[m['name']]=n
result=dict(passed=True,models=8,queries_per_model=36,split_class_counts='val:9+/9-; test:9+/9-',checkpoint_hashes_verified=True,identical_prefix_hashes=True,causal_key_positions=True,event_counts=counts)
(R/'validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
