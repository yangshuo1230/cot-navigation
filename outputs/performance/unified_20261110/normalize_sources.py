from pathlib import Path
import hashlib
import json
p=Path('__COT_PRIVATE_TEXT_00000__')
items=json.loads(p.read_text())
for r in items:
    source=Path(r['path'])
    source.write_bytes(source.read_bytes().replace(b'\r\n',b'\n'))
    r['sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
p.write_text(json.dumps(items,indent=2))
