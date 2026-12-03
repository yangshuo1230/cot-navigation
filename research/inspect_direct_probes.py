import json, torch
from pathlib import Path
w=json.loads(Path('__COT_PRIVATE_TEXT_00000__').read_text())
print('WORLD',[(k,len(v) if isinstance(v,(list,dict)) else v) for k,v in w.items()])
print('BASE',[(k,len(v)) for k,v in w['base'].items()])
print('TRAIN',w['base']['train'][:3]); print('VAL',w['core_monitor'][:3]);print('TEST',w['core_final'][:3])
p=torch.load('__COT_PRIVATE_TEXT_00001__',map_location='cpu',weights_only=False)
print('CHECKPOINT',p.keys(),p['step']);print('MODEL',list(p['model'])[:10])
for s in ('source','target'):
    i=0 if s=='source' else 1
    print(s,[(name,len(set(r[i] for r in rows))) for name,rows in [('train',w['base']['train']),('val',w['core_monitor']),('test',w['core_final'])]])
