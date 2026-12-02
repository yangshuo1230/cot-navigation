import json, gzip, statistics as st
from pathlib import Path
from collections import defaultdict, Counter
R=Path(__file__).resolve().parent
def save(n,x):(R/(n+'.json')).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
rows=json.loads((R/'results.json').read_text(encoding='utf8'))
groups=defaultdict(list)
for r in rows:
 for subset in ['all','pattern']:
  if subset=='pattern' and not r['pattern_supported']:continue
  for label in ['all',r['label']]:groups[subset,label,r['regime'],r['condition']].append(r)
aggregates=[]
for (subset,label,regime,condition),rr in groups.items():
 bypos=defaultdict(list)
 for r in rr:bypos[r['index'],r['q']].append(r)
 byquery=defaultdict(list)
 metrics=['correct_output','target_output','stop','prediction_in_graph','prediction_has_PUSH','prob_correct','L12_correct_mass','L12_PUSH_mass','L12_entropy','L12_max_mass','pre_L12_lens_target']
 if rr[0]['prob_target'] is not None:metrics.append('prob_target')
 for (ix,q),pp in bypos.items():byquery[ix].append({k:st.mean(float(r[k]) for r in pp) for k in metrics})
 qm={k:st.mean(st.mean(p[k] for p in pp) for pp in byquery.values()) for k in metrics}
 aggregates.append(dict(subset=subset,label=label,regime=regime,condition=condition,positions=len(bypos),queries=len(byquery),interventions=len(rr),correct=sum(r['correct_output'] for r in rr),target=sum(r['target_output'] for r in rr),stop=sum(r['stop'] for r in rr),out_of_graph=sum(not r['prediction_in_graph'] and r['prediction'].startswith('<V') for r in rr),query_mean=qm,top_role_counts=dict(Counter(r['top_L12'][0]['role'] for r in rr))))
paired=defaultdict(dict)
for r in rows:
 if r['regime']=='outside_graph':paired[r['index'],r['q'],r['rank']][r['condition']]=r
comparisons=[]
for subset in ['all','pattern']:
 for condition in ['replace_zero_L12_attention','replace_zero_L12_ffn','replace_skip_L12']:
  pp=[v for v in paired.values() if subset=='all' or v['replace_1.0']['pattern_supported']]
  comparisons.append(dict(subset=subset,removed=condition,interventions=len(pp),restoring_L12_component_recovers_correct=sum(not v[condition]['correct_output'] and v['replace_1.0']['correct_output'] for v in pp),restoring_L12_component_loses_correct=sum(v[condition]['correct_output'] and not v['replace_1.0']['correct_output'] for v in pp)))
summary=dict(model='L12_s1',scope='local next-token reference-prefix interventions; not final-answer evaluation',aggregation='average donors within receiver position, positions within query, then queries; raw counts not independent',validation=json.loads((R/'COMPLETE.json').read_text()),aggregates=aggregates,paired= comparisons)
save('summary',summary)
for case in ['yes','no']:
 d=json.loads((R.parent/'depth_attention_20261104'/'explorer'/('L12_s1_'+case+'.json')).read_text(encoding='utf8'));rr=[r.copy() for r in rows if r['index']==d['summary']['index']]
 # Infer vocabulary offset from an original receiver's correct PUSH argument.
 orig=json.loads((R.parent/'visited_l10_l12_20261105'/('case_'+case+'.json')).read_text(encoding='utf8'))['rows'][0];offset=d['raw_ids'][orig['correct_argument']]-int(orig['correct'][2:-1]);names={f'<V{v-offset}>':n for v,n in zip(d['raw_ids'],d['labels']) if n.startswith('N')}
 for r in rr:
  r['display']={k:names.get(r[k],r[k]) for k in ['correct','target','prediction']}
  r['display']['top']=[dict(**x,display=names.get(x['token'],x['token'])) for x in r['top_L12']]
 save('case_'+case,dict(summary=summary,rows=rr))
with gzip.open(R/'results.json.gz','wt',encoding='utf8') as f:json.dump(rows,f,ensure_ascii=False)
for r in aggregates:
 if r['subset']=='all' and r['label']=='all':
  print(r['regime'],r['condition'],r['interventions'],'correct',r['correct'],'target',r['target'],'stop',r['stop'],'Qmean', {k:round(v,3) for k,v in r['query_mean'].items() if k in ['correct_output','target_output','stop','L12_correct_mass','L12_PUSH_mass','L12_entropy','L12_max_mass']},'top',r['top_role_counts'])

