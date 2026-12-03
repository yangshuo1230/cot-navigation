from pathlib import Path
import json
root=Path('__COT_PRIVATE_TEXT_00000__')
folder=root/'__COT_PRIVATE_TEXT_00001__'
for p in folder.glob('task_only/*/metrics.jsonl'):
 rows=[json.loads(x) for x in p.read_text().splitlines() if x.strip()]
 train=[x for x in rows if 'answer_loss' in x]
 mode=[{k:v for k,v in r.items() if k in ['event','requested_mode','effective_mode','wandb_url','run_id']} for r in rows if any(k in r for k in ['effective_mode','requested_mode'])]
 print(p.parent.name,'last',train[-1] if train else 'initializing','tracking',mode)
print('status',json.loads((folder/'status.json').read_text()))
