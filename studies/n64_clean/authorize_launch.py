"""Record the user's 2026-11-22 launch authorization for this new cohort only."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from cot_navigation.data.shards import atomic_json
OUT=ROOT/'outputs/dfs_n64_short300k_20261122'
def main():
 audit=json.load(open(OUT/'readiness.json'));assert audit['ready_for_lr_selection'] and not audit['failures']
 atomic_json(OUT/'authorization.json',dict(training_authorized=True,time=time.time(),user_instruction='按照之前的实验计划修复所有bug，把实验launch起来，空卡尽量都用上，有人在用的卡不要用',scope='8 LR calibrations followed by 96 planned new runs; old 64-run cohort stays paused'))
 pause=OUT/'PAUSED_BY_USER.json'
 if pause.exists():pause.replace(OUT/'preparation_pause_superseded.json')
 audit.update(training_authorized=True,lr_status='calibration_authorized',ready_for_training=False)
 atomic_json(OUT/'readiness.json',audit)
 print('AUTHORIZED new cohort only')
if __name__=='__main__':main()
