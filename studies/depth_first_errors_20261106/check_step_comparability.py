"""Inspect frozen evaluation populations, without model inference."""
import json,hashlib
from pathlib import Path
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified')
R=ROOT/'studies/depth_first_errors_20261106'
bindings=json.loads((ROOT/'studies/depth_attention_20261104/models.json').read_text())
out=[]
for m in bindings:
 run=Path(m['checkpoint']).parents[1]
 for step in [200000,400000,1000000]:
  path=run/'eval'/f'predictions_val_{step:08d}.jsonl'
  rows=[json.loads(l) for l in path.read_text().splitlines() if l.strip()]
  prompt_lens=sorted({len(r['prompt_tokens']) for r in rows})
  signatures=sorted((r['query_id'],r['label'],r['prompt_tokens']) for r in rows)
  out.append(dict(model=m['name'],step=step,split='val',queries=len(rows),positive=sum(r['label']==1 for r in rows),negative=sum(r['label']==0 for r in rows),prompt_lengths=prompt_lens,edge_counts=[(n-4)//3 for n in prompt_lens],population_sha256=hashlib.sha256(json.dumps(signatures).encode()).hexdigest(),source=str(path)))
result=dict(scope='Evaluation-population comparability only; no final-answer metrics or new inference',rows=out)
(R/'step_comparability.json').write_text(json.dumps(result,indent=2))
for r in out:print(json.dumps(r),flush=True)
