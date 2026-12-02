import json,gzip
from pathlib import Path
from collections import defaultdict
import numpy as np
R=Path(__file__).resolve().parent
def main():
 models=json.loads((R/'models.json').read_text());groups=json.loads((R/'COMPLETE.json').read_text())['groups'];out={};examples={};features=[('初始化读起点','stack_init_ROOT','query_source'),('初始化回读prompt','stack_init_PUSH','prompt_bar'),('root读取新PUSH','root_write_after_PUSH','previous_push_argument'),('visited后继检索','visited_continue','successor_roots'),('回访读旧参数','candidate_init_revisit','old_argument'),('候选末尾接口','candidate_end','current_visited_bar'),('stack结束读当前栈','stack_end','current_stack'),('FOUND读当前栈','action_FOUND','current_stack'),('POP读当前栈','action_POP','current_stack'),('PUSH参数读候选','push_argument','current_candidates')];selected={};phases=set();allroutes=set()
 for m in models:
  name=m['name'];rows=[json.loads(s) for s in gzip.open(R/(name+'.events.jsonl.gz'),'rt')];phases.update(r['phase'] for r in rows)
  cells=defaultdict(list)
  for r in rows:
   for key,z in list(r['routes'].items())+[('group:'+g,[v[j] for v in r['groups']]) for j,g in enumerate(groups)]:
    allroutes.add(key)
    for label in [str(r['label']),'all']:cells[r['split'],label,r['phase'],key,r['index']].append(z)
  per=defaultdict(list)
  for (sp,lab,p,k,ix),v in cells.items():per[sp,lab,p,k].append(np.mean(v,axis=0))
  agg={'/'.join(k):dict(mean=np.mean(v,axis=0).tolist(),queries=len(v)) for k,v in per.items()};out[name]=agg;selected[name]={}
  for title,p,key in features:
   val=agg.get('val/all/'+p+'/'+key);test=agg.get('test/all/'+p+'/'+key)
   if val and test:
    l=int(np.argmax(val['mean']));selected[name][title]=dict(layer=l+1,route=key,phase=p,test_mass=test['mean'][l],queries=test['queries'])
  candidates=[]
  for off in range(-3,4):
   k='edge_offset_'+str(off);v=agg.get('val/all/candidate_init_fresh/'+k)
   if v:
    l=int(np.argmax(v['mean']));candidates.append((v['mean'][l],off,l))
  if candidates:
   _,off,l=max(candidates);test=agg['test/all/candidate_init_fresh/edge_offset_'+str(off)];selected[name]['首次候选读边']=dict(layer=l+1,offset=off,route='edge_offset_'+str(off),test_mass=test['mean'][l],queries=test['queries'])
  last={}
  for p in sorted({r['phase'] for r in rows}):
   for label in ['all','0','1']:
    zz=[r for r in rows if r['split']=='test' and r['phase']==p and (label=='all' or str(r['label'])==label)];by=defaultdict(list)
    for r in zz:by[r['index']].append([r['last']['no_attention_agrees'],r['last']['no_ffn_agrees']])
    if by:last[p+'/'+label]=dict(mean=np.mean([np.mean(v,axis=0) for v in by.values()],axis=0).tolist(),queries=len(by))
  out[name]['last_block']=last
  examples[name]=[]
  for phase in sorted({r['phase'] for r in rows}):
   for label in [0,1]:
    zz=[r for r in rows if r['split']=='test' and r['phase']==phase and r['label']==label]
    if zz:examples[name].append(zz[len(zz)//2])
 payload=dict(models=models,statistics=out,selected=selected,phases=sorted(phases),routes=sorted(allroutes),groups=groups,examples=examples,plan=json.loads((R/'plan.json').read_text()))
 (R/'summary.json').write_text(json.dumps(payload,ensure_ascii=False));print(json.dumps(selected,ensure_ascii=False,indent=2))
if __name__=='__main__':main()

