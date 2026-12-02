"""Match by known behavior/state before inspecting attention; query bootstrap."""
import json,gzip
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
def primary(e):
 p=e['phase'];sub=e['sub']
 if p.startswith('stack_init'):return 'prompt_bar',4
 if p=='stack_continue':return ('parent_first_visited',4) if sub=='POP' else ('previous_PUSH_argument',0)
 if p=='stack_end':return 'current_stack',5
 if p=='visited_init':return 'prompt_bar',4
 if p=='visited_continue':return 'successor_roots',4
 if p=='visited_end':return 'all_bars',4
 if p.startswith('candidate_init') or p=='candidate_continue':return ('old_PUSH_pair',4) if sub=='revisit' or p=='candidate_init_revisit' else ('graph_outgoing_shift3',4)
 if p in ['candidate_end','candidate_empty']:return 'visited_end_bar',2
 if p.startswith('action'):return 'current_stack',3
 if p=='push_argument':return 'chosen_candidate',0
 return None
def score(x,y):return abs(x.get('outgoing_edges',0)-y.get('outgoing_edges',0))*2+abs(x['depth']-y['depth'])+abs(x['remaining']-y['remaining'])+abs(x['field_progress']-y['field_progress'])/3+abs(x['visited_size']-y['visited_size'])/8+abs(x['q']-y['q'])/500
def match(e,pool,healthy=False,strict=False):
 zz=[x for x in pool if x['phase']==e['phase'] and x['sub']==e['sub'] and x['input_role']==e['input_role'] and x['label']==e['label'] and (not healthy or x['full_healthy'])]
 if strict:zz=[x for x in zz if x['remaining']==e['remaining'] and x['outgoing_edges']==e['outgoing_edges'] and abs(x['depth']-e['depth'])<=1 and abs(x['field_progress']-e['field_progress'])<=1]
 tiers=[('same_query_same_token_remaining',[x for x in zz if x['index']==e['index'] and x['input']==e['input'] and x['remaining']==e['remaining'] and x['outgoing_edges']==e['outgoing_edges']]),('same_query_remaining',[x for x in zz if x['index']==e['index'] and x['remaining']==e['remaining'] and x['outgoing_edges']==e['outgoing_edges']]),('cross_query_remaining',[x for x in zz if x['remaining']==e['remaining'] and x['outgoing_edges']==e['outgoing_edges']]),('state_nearest',[x for x in zz if abs(x['remaining']-e['remaining'])<=1 and abs(x['depth']-e['depth'])<=1])]
 for level,values in tiers:
  if values:return sorted(values,key=lambda x:(score(e,x),x['index'],x['q']))[:3],level
 return [],'unavailable'
def main():
 rows=json.loads(gzip.open(R/'events.json.gz','rt').read());lookup={(e['index'],e['q']):e for e in rows};errors=[e for e in rows if not e['legal']];pool=[e for e in rows if e['legal'] and e['forward_matches_native'] and (e['error_q'] is None or e['q']<e['error_q']-16)];pairs=[]
 for error in errors:
  for lag in [0,1,2,4,8,16]:
   e=lookup.get((error['index'],error['q']-lag))
   if not e:continue
   for kind in ['early_correct_pool','fully_legal_traces','early_correct_pool_strict','fully_legal_traces_strict']:
    controls,level=match(e,pool,kind.startswith('fully_legal_traces'),kind.endswith('_strict'));pr=primary(e);row=dict(index=e['index'],label=e['label'],error_q=error['q'],q=e['q'],lag=lag,phase=e['phase'],sub=e['sub'],input=e['input_label'],actual=e['actual_label'],expected=e['expected_labels'],kind=kind,matching=level,control_count=len(controls),control_ids=[dict(index=x['index'],q=x['q'],depth=x['depth'],remaining=x['remaining'],outgoing_edges=x['outgoing_edges'],visited_size=x['visited_size'],full_healthy=x['full_healthy'],input=x['input_label']) for x in controls],depth=e['depth'],remaining=e['remaining'],outgoing_edges=e['outgoing_edges'],visited_size=e['visited_size'],top=e['top'])
    if controls:
     row['edge_peak_share']=e['edge_peak_share'];row['control_edge_peak_share']=np.mean([c['edge_peak_share'] for c in controls],axis=0).tolist();row['edge_entropy']=e['edge_entropy'];row['control_edge_entropy']=np.mean([c['edge_entropy'] for c in controls],axis=0).tolist();row['last_readout']=e['last_readout'];row['entropy']=e['entropy'];row['control_entropy']=np.mean([c['entropy'] for c in controls],axis=0).tolist();row['routes']=e['routes'];keys=e['routes'].keys();row['control_routes']={k:np.mean([c['routes'].get(k,[0]*6) for c in controls],axis=0).tolist() for k in keys};row['legal_probability']=e['legal_probability'];row['control_legal_probability']=float(np.mean([c['legal_probability'] for c in controls]));row['legal_margin']=e['legal_margin'];row['control_legal_margin']=float(np.mean([c['legal_margin'] for c in controls]));row['top1_mass']=e['top1_mass'];row['control_top1_mass']=np.mean([c['top1_mass'] for c in controls],axis=0).tolist()
     if pr:k,l=pr;row['primary']=dict(route=k,layer=l+1,value=e['routes'].get(k,[0]*6)[l],control=float(np.mean([c['routes'].get(k,[0]*6)[l] for c in controls])))
    pairs.append(row)
 summary=[];rng=np.random.default_rng(20261105)
 for kind in ['early_correct_pool','fully_legal_traces','early_correct_pool_strict','fully_legal_traces_strict']:
  for lag in [0,1,2,4,8,16]:
   pp=[p for p in pairs if p['kind']==kind and p['lag']==lag and p['control_count']];item=dict(kind=kind,lag=lag,queries=len(pp),within_query=sum(all(c['index']==p['index'] for c in p['control_ids']) for p in pp),same_remaining=sum(all(c['remaining']==p['remaining'] for c in p['control_ids']) for p in pp))
   def summarize(values):
    if not values:return None
    v=np.array(values);samples=rng.choice(len(v),(4000,len(v)),replace=True);means=v[samples].mean(1);return dict(mean=float(v.mean()),ci95=np.quantile(means,[.025,.975]).tolist() if len(v)>=3 else None,n=len(v))
   item['primary_route_delta']=summarize([p['primary']['value']-p['primary']['control'] for p in pp if 'primary' in p]);item['edge_peak_share_delta']=[summarize([p['edge_peak_share'][l]-p['control_edge_peak_share'][l] for p in pp if p['phase'].startswith('candidate') and p['remaining']>0 and p['routes'].get('graph_outgoing_shift3',[0]*6)[l]>=.1 and p['control_routes'].get('graph_outgoing_shift3',[0]*6)[l]>=.1]) for l in range(6)];item['edge_entropy_delta']=[summarize([p['edge_entropy'][l]-p['control_edge_entropy'][l] for p in pp if p['phase'].startswith('candidate') and p['remaining']>0 and p['routes'].get('graph_outgoing_shift3',[0]*6)[l]>=.1 and p['control_routes'].get('graph_outgoing_shift3',[0]*6)[l]>=.1]) for l in range(6)];item['entropy_delta']=[summarize([p['entropy'][l]-p['control_entropy'][l] for p in pp]) for l in range(6)];item['legal_probability_delta']=summarize([p['legal_probability']-p['control_legal_probability'] for p in pp]);summary.append(item)
 (R/'pairs.json').write_text(json.dumps(pairs,ensure_ascii=False));(R/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
