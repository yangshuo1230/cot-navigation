import json,gzip
from pathlib import Path
from collections import defaultdict
import numpy as np
R=Path(__file__).resolve().parent;P=R.parent/'depth_attention_20261104'
def main():
 models=json.loads((R/'models.json').read_text());summary={};validation={};case_ids={json.loads((P/'explorer'/('L3_s0_'+c+'.json')).read_text())['summary']['index'] for c in ['yes','no']}
 for model in models:
  name=model['name'];groups=defaultdict(list);cases=[];n=0;ixs=set();base={}
  unique={}
  for prefix in ['', 'fresh.']:
   for line in gzip.open(R/(prefix+name+'.results.jsonl.gz'),'rt'):
    r=json.loads(line);unique[r['index'],r['q'],r['layer'],r['component'],r['route'],r['condition']]=r
  for r in unique.values():
   r['norm_match']=True
   if r['condition']=='route_norm_wrong_keys':
    source=unique.get((r['index'],r['q'],r['layer'],r['component'],r['route'],'zero_route'))
    if source:r['norm_match']=abs(r['delta_norm']-source['delta_norm'])<=max(2e-6,.02*source['delta_norm'])
   r['token_type']='action' if r['phase'].startswith('action') and r['prediction'] in ['<PUSH>','<POP>','<FOUND>','<EXHAUST>'] else 'stop' if r['stop'] else 'node' if r['node'] else 'invalid'
   n+=1;ixs.add(r['index']);base[r['index'],r['q']]=r
   if r['index'] in case_ids:cases.append(r)
   if r['condition']=='route_norm_wrong_keys' and not r['norm_match']:continue
   behavior=r['phase']+(':'+r['sub'] if r['phase']=='stack_continue' else '')
   for subset in ['all','baseline_legal','donor_correct']:
    if subset!='all' and not r['baseline_legal']:continue
    if subset=='donor_correct' and ('donor_baseline' not in r or r['donor_baseline']!=r['donor_target']):continue
    for label in ['all',str(r['label'])]:groups[behavior,r['layer'],r['component'],r['route'],r['condition'],subset,label,r['index']].append(r)
  aggregate=defaultdict(list)
  for key,rows in groups.items():
   values=[]
   for r in rows:
    donorflip=float((r['stop'] if r.get('donor_target')=='|' else r['node'])) if 'donor_target' in r else 0.
    values.append([not r['legal'],r['changed'],r['stop'],r['node'],r['token_type']=='invalid',donorflip,r['stop_margin_change'],r['target_logp_change'],r['delta_norm']])
   aggregate[key[:-1]].append((len(rows),np.mean(values,axis=0)))
  results=[]
  for k,entries in aggregate.items():
   b,l,comp,route,cond,subset,label=k;means=np.mean([v for n,v in entries],axis=0);results.append(dict(behavior=b,layer=l,component=comp,route=route,condition=cond,subset=subset,label=label,queries=len(entries),events=sum(n for n,v in entries),failure=float(means[0]),changed=float(means[1]),stop=float(means[2]),node=float(means[3]),invalid=float(means[4]),donor_flip=float(means[5]),margin_change=float(means[6]),target_logp_change=float(means[7]),delta_norm=float(means[8])))
  summary[name]=results
  # Display aliases match the old token explorer; original vocabulary names stay in raw files.
  for case in ['yes','no']:
   d=json.loads((P/'explorer'/(name+'_'+case+'.json')).read_text());ids=d['raw_ids'];labels=d['labels'];mapping={}
   # Determine the node vocabulary offset from the protocol tokenizer, not a guessed constant.
   import sys
   sys.path.insert(0,str(R.parent/'dfs_attention_lifecycle_20261030'));import analyze as a
   cfg=a.load_config([Path(model['checkpoint']).parent.parent/'resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg)
   mapping={tok.name(t):v for t,v in zip(ids,labels)}
   for r in cases:
    if r['index']!=d['summary']['index']:continue
    r['display']={key:mapping.get(r.get(key),r.get(key)) for key in ['prediction','baseline','target','input','donor_target','donor_baseline']}
  (R/('cases_'+name+'.json')).write_text(json.dumps(dict(model=model,rows=cases,aggregate=results,semantic=[r for r in (json.loads((R/'semantic_results.json').read_text())+[x for x in json.loads((R/'controls.semantic_results.json').read_text()) if x['condition']!='baseline']) if r['model']==name],goal=[r for r in json.loads((R/'goal_results.json').read_text()) if r['model']==name],goal_patch=[r for r in json.loads((R/'goal_patch.json').read_text()) if r['model']==name] if (R/'GOAL_PATCH_COMPLETE.json').exists() else []),ensure_ascii=False))
  validation[name]=dict(conditions=n,queries=len(ixs),baseline_receivers=len(base),baseline_legal=sum(r['baseline_legal'] for r in base.values()),case_receivers=len({(r['index'],r['q']) for r in cases}))
  print(name,n,len(ixs),flush=True)
 (R/'summary.json').write_text(json.dumps(summary,ensure_ascii=False));(R/'summary_validation.json').write_text(json.dumps(validation,indent=2))
if __name__=='__main__':main()
