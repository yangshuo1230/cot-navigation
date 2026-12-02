import json, statistics as st
from pathlib import Path
from collections import defaultdict
R=Path(__file__).resolve().parent
def save(n,x):(R/(n+'.json')).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
rows=json.loads((R/'results.json').read_text());base=[r for r in rows if r['condition']=='baseline'];conditions=list(dict.fromkeys(r['condition'] for r in rows))
aggregates=[]
for subset in ['all','pattern','donor_correct','same_target_donor_correct']:
 for label in ['all',0,1]:
  for c in conditions:
   t=[r for r in rows if r['condition']==c and r['baseline_correct'] and (subset!='pattern' or r['pattern_supported']) and (subset!='donor_correct' or r['donor_baseline_correct']) and (subset!='same_target_donor_correct' or r['same_target_donor_baseline_correct']) and (label=='all' or r['label']==label)]
   if not t:continue
   qs=defaultdict(list)
   for r in t:qs[r['index']].append(r)
   metrics={k:st.mean(st.mean(float(r[k]) for r in rr) for rr in qs.values()) for k in ['correct_output','wrong_output','stop','L12_v_mass','prob_v']}
   wm=[st.mean(r['L12_w_mass'] for r in rr if r['L12_w_mass'] is not None) for rr in qs.values() if any(r['L12_w_mass'] is not None for r in rr)]
   aggregates.append(dict(subset=subset,label=label,condition=c,positions=len(t),queries=len(qs),correct=sum(r['correct_output'] for r in t),wrong=sum(r['wrong_output'] for r in t),query_mean=metrics,query_mean_wrong_mass=st.mean(wm) if wm else None))
group=defaultdict(dict)
for r in rows:group[r['index'],r['q']][r['condition']]=r
double_only=[dict(index=k[0],q=k[1],pattern=v['baseline']['pattern_supported']) for k,v in group.items() if v['zero_L10_all_roots']['correct_output'] and v['zero_L12_correct_argument']['correct_output'] and not v['zero_both_roots_and_argument']['correct_output']]
summary=dict(model='L12_s1',queries_planned=18,labels_planned={'positive':9,'negative':9},positions=len(base),eligible_queries=len({r['index'] for r in base}),baseline_correct=sum(r['correct_output'] for r in base),pattern_positions=sum(r['pattern_supported'] for r in base),pattern_queries=len({r['index'] for r in base if r['pattern_supported']}),wrong_donor_positions=sum(r['wrong'] is not None for r in base),wrong_donor_correct=sum(r['donor_baseline_correct'] for r in base),future_wrong_donors=sum(r['donor_future'] for r in base),double_only=double_only,aggregates=aggregates,validation=json.loads((R/'COMPLETE.json').read_text()))
save('summary',summary)
for case in ['yes','no']:
 d=json.loads((R.parent/'depth_attention_20261104'/'explorer'/('L12_s1_'+case+'.json')).read_text(encoding='utf8'));rr=[r.copy() for r in rows if r['index']==d['summary']['index']];offset=d['raw_ids'][rr[0]['correct_argument']]-int(rr[0]['correct'][2:-1]);names={f'<V{v-offset}>':n for v,n in zip(d['raw_ids'],d['labels']) if n.startswith('N')}
 for r in rr:
  r['display']={k:names.get(r[k],r[k]) for k in ['input','correct','wrong','prediction']}
  r['display']['top']=[dict(**x,display=names.get(x['token'],x['token'])) for x in r['top_L12']]
 save('case_'+case,dict(summary=summary,rows=rr))
print(json.dumps({k:v for k,v in summary.items() if k not in ['aggregates','double_only']},indent=2));print('double-only',double_only)
for r in aggregates:
 if r['subset']=='all' and r['label']=='all':print(r['condition'],r['correct'],r['positions'],'wrong',r['wrong'],'querymean',round(r['query_mean']['correct_output'],3))
