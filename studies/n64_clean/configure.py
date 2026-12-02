"""Create paused 96-run configs and evaluation/host manifests. Does not train."""
import copy,json,sys
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from cot_navigation.config import load_config
from cot_navigation.data.shards import atomic_json
from cot_navigation.data.provenance import digest
NAME='dfs_n64_short300k_20261122';OUT=ROOT/'outputs'/NAME;GEN=ROOT/'configs/generated'/NAME
BASE=ROOT/'data/n64_short_v1';STEPS=[20000,40000,50000,60000,80000,120000,160000,220000,300000]
HOSTS=[{'port':42306,'hostname':'is-dakbkyr2dhkpwibc-devmachine-0'}, {'port':42000,'hostname':'is-dakblw4hcd4yzr7g-devmachine-0'}]
def main():
 OUT.mkdir(exist_ok=True);GEN.mkdir(parents=True,exist_ok=True)
 if (OUT/'authorization.json').exists():raise RuntimeError('Cohort already authorized; refuse regenerating live configs or restoring the preparation pause')
 if (OUT/'manifest.json').exists() and (OUT/'lr_selection.json').exists():raise RuntimeError('LR already frozen; refuse regenerating configs')
 jobs=[]
 settings=[(f,p,d,s,'large') for s in range(4) for d in (3,6,9,12) for f in ('simple','hard') for p in ('dfs_state','dfs_nodes')]
 settings += [('hard',p,d,s,pool) for s in range(4) for pool in ('small','medium') for d in (6,9) for p in ('dfs_state','dfs_nodes')]
 for f,p,d,s,pool in settings:
  c=yaml.safe_load((ROOT/f'configs/generated/dfs_clean_capacity400k_20261110/{f}__{p}__L6__s0.yaml').read_text())
  name=f'{f}/{p}/L{d}/s{s}/{pool}';c['output_dir']=str(OUT/name)
  c['data'].update(n_nodes=64,n_edges=128 if f=='hard' else 96,root=str(BASE/f'{f}_n64_{pool}'),shapes={'main':{'layers':8,'width':8}},splits={'train':{'small':16384,'medium':65536,'large':262144}[pool],'val':512,'test':1024})
  c['model'].update(layers=d,max_seq_len=4096)
  c['data']['include_one_hop_queries']=True
  c['protocol'].update(truncation_policy='prefix_only',trajectory_variants=4,cot_margin=8)
  c['train'].update(max_steps=300000,lr=.0003,min_lr=.0003,warmup_steps=100,model_seed=s,exposure_seed=0,scale_roots=[str(BASE/f'{f}_n{n}_{pool}') for n in (16,36,64)],scale_stage_ends=[20000,40000,300000],scale_stage_weights=[1,0,0,.3,.7,0,.15,.15,.7],save_steps=STEPS,save_interval=10000,keep_last=1,eval_interval=10000,free_eval_interval=10000,eval_samples=512,free_gen_samples=512,prepared_cache_root='',flat_prepared_cache=True,semantic_evaluation=True,evaluate_previous_stage=True,compile_model_loss=False,trace_weight_policy='fixed',render_cache_limit=2048)
  c['evaluation'].update(test_samples=1024,selection_min_step=300001,final_checkpoints=[],extra_sets=[],save_trace_tokens=True,trace_diagnostics=False)
  c['tracking'].update(group=NAME,name=NAME+'/'+name,variant=f'L{d}-{f}-{p}-{pool}',tags=['n64_short','prefix_only',pool,f,p],notes='20k+20k+260k; context4096; prefix-only budget censoring; LR provisional pending shared calibration/decision')
  file=GEN/(name.replace('/','__')+'.yaml');file.write_text(yaml.safe_dump(c,sort_keys=False));load_config([file])
  host=(s+d//3+int(p=='dfs_nodes')+int(f=='hard')+{'large':0,'small':1,'medium':2}[pool])%2
  jobs.append(dict(name=name,config=str(file),config_hash=digest(c),output=c['output_dir'],steps=300000,host=host))
 panels=[{'name':f'{f}_n{n}','root':str(BASE/f'{f}_n{n}_large'),'kind':'basic','n':n,'family':f} for f in ('simple','hard') for n in (16,24,36,48,64,80,100)]
 panels += [{'name':f'{f}_n{n}','root':str(BASE/f'{f}_n{n}_large'),'kind':'structure','n':n,'family':f} for f in ('layered','layered_dense','random','random_dense') for n in (64,100)]
 atomic_json(OUT/'manifest.json',dict(version=1,name=NAME,status='prepared_pending_data_audit_and_lr_selection',jobs=jobs,hosts=HOSTS,checkpoint_steps=STEPS,training_nodes=[16,36,64],context=4096,budget_policy='prefix_only',lr_candidates=[.0003,.001],lr_config_status='provisional_0.0003_do_not_launch'))
 atomic_json(OUT/'evaluation_plan.json',dict(base_global_steps=STEPS[1:],structure_global_steps=[40000,120000,300000],panels=panels,test_samples=1024,positive=512,negative=512,context=4096,metrics_version='conventional_plus_full_support_v1',budget_label='4096_budget_limited_do_not_compare_to_unlimited',primary_id='own_family_n64',primary_ood='own_family_n100'))
 atomic_json(OUT/'PAUSED_BY_USER.json',dict(reason='Preparation only; user has not authorized new training. Do not remove automatically.'))
 for host in range(2):atomic_json(OUT/f'host{host}_jobs.json',{'host':HOSTS[host],'jobs':[x for x in jobs if x['host']==host]})
 calibration=[];(GEN/'calibration').mkdir(exist_ok=True)
 for protocol in ('dfs_state','dfs_nodes'):
  for depth in (3,12):
   source=next(j for j in jobs if j['name']==f'hard/{protocol}/L{depth}/s0/large')
   for lr in (.0003,.001):
    c=yaml.safe_load(Path(source['config']).read_text());name=f'{protocol}_L{depth}_lr{lr}'
    c['output_dir']=str(OUT/'calibration'/name);c['train'].update(max_steps=60000,lr=lr,min_lr=lr,model_seed=999,scale_stage_ends=[20000,40000,60000],save_steps=[20000,40000,60000]);c['tracking'].update(group=NAME+'_calibration',name=name,variant=name)
    file=GEN/'calibration'/f'{name}.yaml';file.write_text(yaml.safe_dump(c,sort_keys=False));load_config([file]);calibration.append(dict(name=name,config=str(file),lr=lr,steps=60000))
 atomic_json(OUT/'calibration_plan.json',dict(status='not_started',jobs=calibration,selection='stable_candidates_then_macro_mean_ID_joint_rate_at_60000_across_protocol_depth',tie_break='smaller_lr',formal_training_from_scratch=True))
 print('CONFIGURED',len(jobs),'PAUSED',flush=True)
if __name__=='__main__':main()
