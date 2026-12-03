from pathlib import Path
import json
root=Path('__COT_PRIVATE_TEXT_00000__')
for folder in root.iterdir():
 files=sorted((folder/'eval').glob('free_0*.json'))
 if files:
  r=json.loads(files[-1].read_text());print(folder.name,r['step'],r['overall']['n'],r['overall']['answer_accuracy'],r['overall']['balanced_accuracy'])
