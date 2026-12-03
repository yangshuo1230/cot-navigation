"""Guard deployment against concurrent edits; keep exact original snapshot."""
import hashlib
import json
from pathlib import Path
import tarfile

ROOT=Path('__COT_PRIVATE_TEXT_00000__')
STAGE=ROOT/'__COT_PRIVATE_TEXT_00001__'
FILES=['config.py','training/trainer.py','training/length_loss.py','data/flat_cache.py','experiments/scheduler.py']
with tarfile.open(ROOT.parent/'training_review_20261110.tar.gz') as old:
    for name in FILES:
        relative='src/cot_navigation/'+name
        target=ROOT/relative
        if target.exists():
            assert old.extractfile(relative).read()==target.read_bytes(),f'Concurrent edit: {relative}'
receipt=[]
for name in FILES:
    target=ROOT/'src/cot_navigation'/name
    data=(STAGE/name).read_bytes()
    tmp=target.with_suffix('.deploy_tmp');tmp.write_bytes(data);tmp.replace(target)
    receipt.append(dict(path=str(target),sha256=hashlib.sha256(data).hexdigest()))
(STAGE.parent/'deployment.json').write_text(json.dumps(receipt,indent=2))
print('Deployed',len(receipt),'files; originals retained in training_review_20261110.tar.gz')
