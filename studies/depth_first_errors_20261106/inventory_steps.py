import json,hashlib
from pathlib import Path
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified')
R=ROOT/'studies/depth_first_errors_20261106'
bindings=json.loads((ROOT/'studies/depth_attention_20261104/models.json').read_text())
files=[]
for m in bindings:
 run=Path(m['checkpoint']).parents[1]
 for step in [200000,400000,1000000]:
  paths=[run/'eval'/f'predictions_val_{step:08d}.jsonl']+sorted((run/'eval').glob(f'predictions_retention_{step:08d}_level*.jsonl'))
  for path in paths:
   if not path.exists():continue
   rows=[json.loads(l) for l in path.read_text().splitlines() if l.strip()]
   sig=sorted((r['query_id'],r['label'],r['prompt_tokens']) for r in rows)
   lens=sorted({len(r['prompt_tokens']) for r in rows});assert len(lens)==1
   files.append(dict(model=m['name'],depth=m['depth'],seed=m['seed'],step=step,source=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),queries=len(rows),positive=sum(r['label']==1 for r in rows),negative=sum(r['label']==0 for r in rows),prompt_len=lens[0],edges=(lens[0]-4)//3,nodes=(lens[0]-4)//6,population_sha256=hashlib.sha256(json.dumps(sig).encode()).hexdigest(),kind='retention' if 'retention' in path.name else 'current'))
(R/'step_inventory.json').write_text(json.dumps(files,indent=2))
for m in bindings[:1]:
 for f in files:
  if f['model']==m['name']:print(json.dumps(f),flush=True)
