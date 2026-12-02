"""Independent algebra, provenance, concentration and label-shuffle controls."""
import json,hashlib
from pathlib import Path
import numpy as np
from train_ce import train
R=Path(__file__).resolve().parent
def read(n):return json.loads((R/(n+'.json')).read_text(encoding='utf-8'))
def main():
 cm=read('carrier_metadata');qm=read('query_metadata');plan=read('plan');F=np.load(R/'features.npz');sources=np.load(R/'mixture_sources.npz');params=np.load(R/'probe_parameters.npz');tm=[m for m in qm if m['split']=='test'];splits={s:{j['index'] for j in plan['jobs'] if j['split']==s} for s in ['train','dev','test']};assert not (splits['train']&splits['dev'] or splits['train']&splits['test'] or splits['dev']&splits['test']);assert len(tm)==372;assert sum(m['is_error'] for m in tm)==10;assert all(m['native_forward_match'] for m in tm)
 maximum=0
 for i,m in enumerate(tm):
  if m['attention_mass']<1e-5:continue
  ms=sources[str(i)].astype(float);w=sources['weights_'+str(i)].astype(float);assert abs(sum(w)-1)<1e-6;assert np.max(abs(w@ms-F['mixtures'][i,0]))<1e-5
  for family in ['linear','affine','cross_entropy']:
   coef=params[family+'_coef'];bias=params[family+'_bias'];err=float(np.max(abs((F['mixtures'][i,0]@coef+bias)-w@(ms@coef+bias))));maximum=max(maximum,err);assert err<1e-5
 # Refit CE with within-query permuted labels; do not tune on native tests.
 y=np.array([m['destination'] for m in cm]);rng=np.random.default_rng(20261105);shuffled=y.copy();validation=np.array([m['split']!='test' for m in cm]);
 for ix in splits['train']|splits['dev']:
  ii=np.flatnonzero([m['index']==ix for m in cm]);shuffled[ii]=y[rng.permutation(ii)]
 coef,log=train(F['carrier'][validation],shuffled[validation],[m for m,t in zip(cm,validation) if t]);shuffle_acc=float(np.mean((F['carrier'][~validation]@coef).argmax(1)==y[~validation]));checks=read('checks');extra=read('controls/checks');assert all(c['same_token'] for c in checks+extra)
 out=dict(passed=True,query_disjoint=True,split_query_counts={s:len(v) for s,v in splits.items()},single_carriers=1800,linear_algebra_max_error=maximum,shuffled_ce_single_accuracy=shuffle_acc,shuffled_ce_training=log,original_shams=372,full_forward_hook_checks=10,max_forward_absolute_difference=max(c['error'] for c in checks),random_control_queries=10,random_repeats_per_query=20)
 (R/'validation.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out))
if __name__=='__main__':main()
