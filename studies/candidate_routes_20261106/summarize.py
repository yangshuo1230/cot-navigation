import json,statistics as st,gzip
from pathlib import Path
from collections import defaultdict
R=Path(__file__).resolve().parent
def save(n,x):(R/(n+'.json')).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
rows=json.loads((R/'results.json').read_text(encoding='utf8'));groups=defaultdict(list)
for r in rows:
 for subset in ['all','baseline_legal']:
  if subset=='baseline_legal' and not r['baseline_legal']:continue
  for root in ['all','source' if r['is_source_node'] else 'non_source']:
   for kind in ['all',r['kind']]:
    for label in ['all',r['label']]:groups[subset,root,r['stage'],kind,label,r['condition']].append(r)
aggregates=[]
for (subset,root,stage,kind,label,condition),rr in groups.items():
 byquery=defaultdict(list)
 for r in rr:byquery[r['index']].append(r)
 def avg(f):return st.mean(st.mean(f(r) for r in qq) for qq in byquery.values())
 qm={k:avg(lambda r:float(r[k])) for k in ['legal','reference_exact','stop','predicts_visited','repeats_current_candidate','prob_allowed','L11_attention_TV']}
 qm['L11_graph_mass']=avg(lambda r:r['L11_mass']['graph']);qm['L12_history_mass']=avg(lambda r:r['L12_mass']['history_candidates'])
 aggregates.append(dict(subset=subset,root=root,stage=stage,kind=kind,label=label,condition=condition,positions=len(rr),queries=len(byquery),legal=sum(r['legal'] for r in rr),stop=sum(r['stop'] for r in rr),visited=sum(r['predicts_visited'] for r in rr),repeats=sum(r['repeats_current_candidate'] for r in rr),query_mean=qm))
paired=defaultdict(dict)
for r in rows:
 if r['baseline_legal'] and not r['is_source_node'] and r['stage']=='revisit':paired[r['index'],r['q']][r['condition']]=r
pairs=[]
for c1,c2,joint in [('delete_L10_PUSH','delete_L11_graph','delete_L10_PUSH_and_L11_graph'),('delete_L10_PUSH','delete_L12_history_candidates','delete_L10_PUSH_and_L12_history'),('delete_L11_graph','delete_L12_history_candidates','delete_L11_graph_and_L12_history')]:
 pairs.append(dict(first=c1,second=c2,joint=joint,positions=len(paired),both_single_legal_joint_illegal=sum(v[c1]['legal'] and v[c2]['legal'] and not v[joint]['legal'] for v in paired.values())))
summary=dict(model='L12_s1',validation=json.loads((R/'COMPLETE.json').read_text()),baseline_invalid=[{k:r[k] for k in ['index','q','stage','kind','prediction','allowed']} for r in rows if r['condition']=='baseline' and not r['baseline_legal']],aggregation='positions within query, then equal query average; init/continue and source/non-source retained; counts not independent',aggregates=aggregates,pairs=pairs)
save('summary',summary)
for case in ['yes','no']:
 d=json.loads((R.parent/'depth_attention_20261104'/'explorer'/('L12_s1_'+case+'.json')).read_text(encoding='utf8'));rr=[r.copy() for r in rows if r['index']==d['summary']['index']];orig=json.loads((R.parent/'visited_l10_l12_20261105'/('case_'+case+'.json')).read_text(encoding='utf8'))['rows'][0];offset=d['raw_ids'][orig['correct_argument']]-int(orig['correct'][2:-1]);names={f'<V{v-offset}>':n for v,n in zip(d['raw_ids'],d['labels']) if n.startswith('N')}
 for r in rr:
  r['display']={k:names.get(r[k],r[k]) for k in ['node','input','target','prediction','previous_PUSH_argument']}
  for k in ['candidates','allowed','cross_branch_removed']:r['display'][k]=[names.get(v,v) for v in r[k]]
  r['display']['top']={k:[dict(**x,display=names.get(x['token'],x['token'])) for x in t] for k,t in dict(L10=r['top_L10'],**r['top']).items()}
  r['display']['edges']=[dict(**edge,display=names.get(edge['destination'],edge['destination'])) for edge in r['L11_edge_weights']]
 save('case_'+case,dict(summary=summary,rows=rr))
with gzip.open(R/'results.json.gz','wt',encoding='utf8') as f:json.dump(rows,f,ensure_ascii=False)
print('validation',summary['validation'],'baseline_invalid',summary['baseline_invalid'],'paired',pairs)
for r in aggregates:
 if r['subset']=='baseline_legal' and r['root']=='non_source' and r['kind']=='all' and r['label']=='all':print(r['stage'],r['condition'],r['legal'],r['positions'],r['stop'],'TV',round(r['query_mean']['L11_attention_TV'],3),'L12history',round(r['query_mean']['L12_history_mass'],3))
