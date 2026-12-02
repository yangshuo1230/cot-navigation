"""Evaluate preserved milestones on frozen panels; never calls fit/optimizer.step."""
import argparse,json,sys,hashlib,time,os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE','0')
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from cot_navigation.config import load_config
from cot_navigation.training.trainer import Trainer
from cot_navigation.data.provenance import digest
from cot_navigation.data.shards import atomic_json,file_sha256
OUT=Path(os.environ.get('COT_N64_EVAL_OUTPUT',ROOT/'outputs/dfs_n64_short300k_20261122'))
def main():
 p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--step',type=int,required=True);p.add_argument('--gpu',type=int,default=0);p.add_argument('--panel');a=p.parse_args()
 manifest=json.load(open(OUT/'manifest.json'));plan=json.load(open(OUT/'evaluation_plan.json'));job=next(j for j in manifest['jobs'] if j['name']==a.job)
 assert a.step in plan['base_global_steps'],'checkpoint outside frozen schedule'
 checkpoint=Path(job['output'])/'checkpoints'/f'milestone_{a.step:08d}.pt'
 if not checkpoint.exists():raise SystemExit('Checkpoint does not exist; no training is started by evaluation.')
 cfg=load_config([job['config']]);cfg.output_dir=str(OUT/'evaluations'/job['name']/f'step_{a.step:08d}');cfg.tracking.mode='disabled';cfg.model.compile=False;cfg.train.compile_loss=False;cfg.train.compile_model_loss=False;cfg.runtime.cuda_device=a.gpu
 assert cfg.model.max_seq_len==4096 and cfg.evaluation.test_samples==1024
 assert cfg.evaluation.save_trace_tokens and cfg.train.semantic_evaluation
 folder=Path(os.environ.get('COT_PANEL_DEST',cfg.output_dir))
 worker=os.environ.get('COT_PANEL_WORKER')
 cfg.output_dir=str(folder/f".worker{worker}" if worker in ("1","2","3") else folder)
 print('START',a.job,a.step,'GPU',a.gpu,flush=True)
 t=Trainer(cfg,evaluation_checkpoint=str(checkpoint));t.raw.eval()
 def forbid(*a,**k):raise RuntimeError('optimizer update forbidden in evaluation')
 t.opt.step=forbid
 if worker is not None:
  from parallel_panels import share_log
  folder.mkdir(parents=True,exist_ok=True)
  share_log(t,folder)
  t.out=folder
 cfg.output_dir=str(folder)
 source_sha={str(p.relative_to(ROOT)):file_sha256(p) for p in [ROOT/'src/cot_navigation/protocols/clean_audit.py',ROOT/'src/cot_navigation/evaluation/metrics.py',ROOT/'src/cot_navigation/evaluation/rollout.py',ROOT/'src/cot_navigation/training/trainer.py']}
 own=job['name'].split('/')[0]
 panels=sorted(plan['panels'],key=lambda x: (0 if x['name']==own+'_n64' else 1 if x['name']==own+'_n100' else 2 if x['kind']=='basic' else 3, x['family'],x['n']))
 checkpoint_sha=file_sha256(checkpoint)
 for panel in panels:
  if 'COT_PANEL_NAMES' in os.environ and panel['name'] not in os.environ['COT_PANEL_NAMES'].split(','):continue
  if a.panel and panel['name']!=a.panel:continue
  if panel['kind']=='structure' and a.step not in plan['structure_global_steps']:continue
  source=json.load(open(Path(panel['root'])/'manifest.json'));assert source['splits']['test']['count']==1024
  key={'checkpoint':checkpoint_sha,'dataset_manifest':digest(source),'evaluator':source_sha,'context':4096,'max_new_tokens':cfg.evaluation.max_new_tokens,'sample_count':1024,'seed':cfg.evaluation.seed,'protocol':cfg.protocol.name}
  receipt=Path(cfg.output_dir)/f"receipt_{panel['name']}.json"
  if receipt.exists():
   old=json.load(open(receipt));rp=Path(old['report'])
   if old['identity']==key and rp.exists() and file_sha256(rp)==old.get('report_sha256'):
    predictions=rp.parent/f"predictions_test_milestone-{panel['name']}.jsonl"
    if predictions.exists() and file_sha256(predictions)==old.get('predictions_sha256'):
     print('REUSE',panel['name'],flush=True);continue
  print('PANEL_START',panel['name'],flush=True)
  start=time.monotonic();t._evaluate_extra('milestone',a.step,panel['name']+'='+panel['root'])
  reportpath=Path(cfg.output_dir)/'eval'/f"free_test_milestone-{panel['name']}.json";report=json.load(open(reportpath));c=report['overall']
  assert c['n']==1024 and c['positive_support']==c['negative_support']==512
  assert c['tp']+c['fn']+c['invalid_positive']==512 and c['tn']+c['fp']+c['invalid_negative']==512
  predictions=reportpath.parent/f"predictions_test_milestone-{panel['name']}.jsonl"
  atomic_json(receipt,{'identity':key,'seconds':time.monotonic()-start,'report':str(reportpath),'report_sha256':file_sha256(reportpath),'predictions_sha256':file_sha256(predictions),'budget_limited':True});print('EVALUATED',panel['name'],time.monotonic()-start,flush=True)
 t.tracker.finish()
if __name__=='__main__':
 from parallel_panels import dispatch
 dispatch(main)
