"""Add measured probe data to the established original-base token explorer."""
import json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent;ROOT=R.parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
 result=read(R/'results.json');rows=read(R/'mixture_predictions.json');qm=read(R/'query_metadata.json');interventions=read(R/'interventions.json');sources=np.load(R/'mixture_sources.npz');params=np.load(R/'probe_parameters.npz');cards=[];lo=result['plan']['node_lo'];predby={(r['probe'],r['test_row']):r for r in rows}
 for m in qm:
  if not m['is_error']:continue
  ix=m['index'];d=read(ROOT/f'base6_natural_errors_20261105/explorer/{ix}.json');names={int(raw)-lo:label for raw,label in zip(d['raw_ids'],d['labels']) if lo<=raw<lo+256};names={str(i):names.get(i,f'<V{i:03d}>') for i in range(256)};i=m['test_row'];edge=np.array(d['raw_ids'][:450]).reshape(-1,3);source=np.flatnonzero(edge[:,1]==m['cur']+lo);carrier=(source*3+5).tolist();probes={}
  for family in ['cross_entropy','linear','affine']:
   probes[family]=dict(**predby[family,i],scores=(sources[str(i)]@params[family+'_coef']+params[family+'_bias']).tolist())
  cards.append(dict(index=ix,q=m['q'],names=names,remaining=m['remaining'],actual=m['native_actual'],current=m['cur'],nodes=m['contributing_nodes'],weights=sources['weights_'+str(i)].tolist(),mass=m['attention_mass'],carriers=carrier,carrier_labels=[d['labels'][k] for k in carrier],probes=probes,interventions=[r for r in interventions if r['index']==ix and r['q']==m['q']],url=f'/base6_natural_errors_20261105/explorer/{ix}.html#p={m["q"]}&l=5'))
 controls=read(R/'controls/interventions.json');control_summary=[]
 for prefix in ['random_hard_norm_','random_power8_','permutation_']:
  rr=[r for r in controls if r['condition'].startswith(prefix)];control_summary.append(dict(condition=prefix,n=len(rr),repairs=sum(r['legal'] for r in rr),per_case=[dict(index=c['index'],repairs=sum(r['legal'] for r in rr if r['index']==c['index']),n=sum(r['index']==c['index'] for r in rr)) for c in cards]))
 out=dict(carrier_probes=result['carrier_probes'],mixture_summary=result['mixture_summary'],causal=result['causal'],tests=result['tests'],validation=read(R/'validation.json'),cards=cards,random_controls=control_summary,stages=result['stage_results'],protocol=dict(train_queries=96,dev_queries=32,test_queries=12,classes=256,checkpoint_sha256=result['plan']['sha256'],probe_features='L5 attention projected value, destination+3 carrier',weights='native L5 weights normalized within the complete current-outgoing group; visited/emitted destinations are NOT oracle-filtered',scope='local next-token legality, not complete rollout success',selection='carrier CE fixed L2=1e-4, zero bias; ridge alpha selected on dev; all refit on 128 validation queries; native test never used for tuning'))
 (R/'explorer_data.json').write_text(json.dumps(out,ensure_ascii=False),encoding='utf-8')
 # Surgical, idempotent addition to the twelve existing original-base pages.
 pages=[ROOT/'attention_long_20261031/token_explorer.html',ROOT/'attention_long_20261031/token_explorer_no.html']+list((ROOT/'base6_natural_errors_20261105/explorer').glob('*.html'))
 tag='<script src="/base6_mixture_probe_20261105/probe.js?v=20261105"></script>'
 for p in pages:
  text=p.read_text(encoding='utf-8')
  if '/base6_mixture_probe_20261105/probe.js' not in text:text=text.replace('</html>',tag+'</html>')
  if (R/'causal_view.js').exists() and '/base6_mixture_probe_20261105/causal_view.js' not in text:text=text.replace('</html>','<script src="/base6_mixture_probe_20261105/causal_view.js?v=20261105"></script></html>')
  if (R/'exposure_view.js').exists() and '/base6_mixture_probe_20261105/exposure_view.js' not in text:text=text.replace('</html>','<script src="/base6_mixture_probe_20261105/exposure_view.js?v=20261105"></script></html>')
  p.write_text(text,encoding='utf-8')
 print(dict(cards=len(cards),pages=len(pages),data_bytes=(R/'explorer_data.json').stat().st_size,random_controls=control_summary))
if __name__=='__main__':main()
