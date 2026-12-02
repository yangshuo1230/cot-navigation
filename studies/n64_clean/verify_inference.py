"""Read-only GPU integration check with existing weights; no optimizer updates."""
import argparse,json,sys,hashlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from cot_navigation.config import load_config,ShapeSpec
from cot_navigation.training.trainer import Trainer
from cot_navigation.data.shards import atomic_json
def main():
 p=argparse.ArgumentParser();p.add_argument('--protocol',choices=['dfs_state','dfs_nodes'],required=True);a=p.parse_args()
 cfg=load_config([ROOT/f'configs/generated/dfs_clean_capacity400k_20261110/hard__{a.protocol}__L6__s0.yaml'])
 cfg.data.root=str(ROOT/'data/n64_short_v1/smoke_n16_large');cfg.data.n_nodes=16;cfg.data.n_edges=24;cfg.data.graph_family='layered';cfg.data.shapes={'main':ShapeSpec(4,4)}
 cfg.train.scale_roots=();cfg.train.scale_stage_ends=();cfg.train.scale_stage_weights=();cfg.train.prepared_cache_root='';cfg.train.persist_outputs=False;cfg.train.compile_loss=False;cfg.train.compile_model_loss=False
 cfg.protocol.truncation_policy='prefix_only';cfg.model.compile=False;cfg.evaluation.compile_generation=False;cfg.evaluation.max_new_tokens=128;cfg.evaluation.free_batch_size=16
 cfg.runtime.cuda_device=0;cfg.runtime.device='cuda';cfg.tracking.mode='disabled'
 checkpoint=ROOT/f'outputs/dfs_clean_capacity400k_20261110/hard/{a.protocol}/L6/s0/checkpoints/latest.pt'
 before=hashlib.sha256(checkpoint.read_bytes()).hexdigest();t=Trainer(cfg,evaluation_checkpoint=str(checkpoint));t.raw.eval()
 def forbid(*a,**k):raise AssertionError('optimizer update forbidden in integration check')
 t.opt.step=forbid
 rows=[t._render_task(int(i)) for i in t._selected_ids('val',16)]
 start=time.monotonic();report=t._free(rows);teacher=t._teacher_forced(rows)
 c=report['overall'];assert c['n']==16 and c['positive_support']==c['negative_support']==8
 assert sum(c[k] for k in ['tp','tn','fp','fn','invalid_positive','invalid_negative'])==16
 assert report['semantic']['n_negative']==8 and teacher['token_nll']['trace']['tokens']>0
 assert before==hashlib.sha256(checkpoint.read_bytes()).hexdigest();assert not t.opt.state
 out=dict(protocol=a.protocol,seconds=time.monotonic()-start,checkpoint_sha256=before,optimizer_updates=0,report=report,teacher=teacher)
 path=ROOT/'outputs/n64_short_preparation_20261122'/f'gpu_readonly_{a.protocol}.json';atomic_json(path,out);print('PASS',a.protocol,out['seconds'])
 t.tracker.finish()
if __name__=='__main__':main()
