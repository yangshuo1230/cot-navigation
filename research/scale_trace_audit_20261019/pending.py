from pathlib import Path
import json
R=Path('__COT_PRIVATE_TEXT_00000__')
J=json.loads((R/'plan.json').read_text())['jobs']
for w in range(7):
 print(w,[j['name'] for i,j in enumerate(J) if i%7==w and not(R/'results'/j['name']/'complete.json').exists()])
