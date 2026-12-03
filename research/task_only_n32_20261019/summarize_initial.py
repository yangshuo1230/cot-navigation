from pathlib import Path
import json
root=Path('__COT_PRIVATE_TEXT_00000__');run=root/'__COT_PRIVATE_TEXT_00001__';rows=[]
for p in sorted((run/'task_only').glob('*/eval/free_test_last.json')):
 r=json.loads(p.read_text());a=r['overall'];rows.append('__COT_PRIVATE_TEXT_00002__')
text='__COT_PRIVATE_TEXT_00003__'+ '\n'.join(rows)+'__COT_PRIVATE_TEXT_00004__'
(root/'__COT_PRIVATE_TEXT_00005__').write_text(text)
print(text)
