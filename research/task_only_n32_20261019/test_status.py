from pathlib import Path
import json
root=Path('__COT_PRIVATE_TEXT_00000__')
for p in root.rglob('free_test_last.json'):
 r=json.loads(p.read_text());print(p.parent.parent.relative_to(root),r['checkpoint_step'],r['overall'])
print('status',json.loads((root/'status.json').read_text()))
