"""Query-disjoint ridge probes; all selection uses independent validation queries."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import json
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parent
def read(n):return json.loads((R/(n+'.json')).read_text(encoding='utf-8'))
def save(n,x):(R/(n+'.json')).write_text(json.dumps(x,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def avg(x):return float(np.mean(x)) if len(x) else None
def rate(v,mask):return dict(n=int(mask.sum()),rate=avg(np.asarray(v)[mask]))
def weights(meta):
 c=Counter(m['index'] for m in meta);w=np.array([1/c[m['index']] for m in meta]);return w/w.sum()
def ridge(x,y,w,alpha,affine):
 mean=w@x if affine else np.zeros(x.shape[1]);scale=float(np.sqrt(np.sum(w[:,None]*(x-mean)**2)/x.shape[1]));z=(x-mean)/scale
 ym=w@y if affine else np.zeros(y.shape[1]);coef=np.linalg.solve(z.T@(w[:,None]*z)+alpha*np.eye(z.shape[1]),z.T@(w[:,None]*(y-ym)))/scale
 return coef,ym-mean@coef
def predict(x,p):return x@p[0]+p[1]
def select(x,y,meta,score,affine):
 tr=np.array([m['split']=='train' for m in meta]);dv=np.array([m['split']=='dev' for m in meta]);va=tr|dv;curve=[]
 for alpha in read('plan')['alphas']:
  p=ridge(x[tr],y[tr],weights([m for m,t in zip(meta,tr) if t]),alpha,affine);curve.append(dict(alpha=alpha,score=float(score(predict(x[dv],p),[m for m,t in zip(meta,dv) if t]))))
 best=max(curve,key=lambda c:c['score']);p=ridge(x[va],y[va],weights([m for m,t in zip(meta,va) if t]),best['alpha'],affine)
 return p,dict(alpha=best['alpha'],dev=best['score'],curve=curve)
def valid_next(pred,m):return pred in m['remaining'] if m['remaining'] else pred==256
def nextscore(s,meta):
 pred=s.argmax(1);ok=[valid_next(int(p),m) for p,m in zip(pred,meta)];node=np.array([bool(m['remaining']) for m in meta]);return np.mean([np.mean(np.array(ok)[node]),np.mean(np.array(ok)[~node])])
def member_auc(s,meta):
 out=[]
 for ss,m in zip(s,meta):
  g=m['graph'];y=[v in m['remaining'] for v in g]
  if 0<sum(y)<len(y):out.append(roc_auc_score(y,ss[g]))
 return avg(out)
def main():
 F=np.load(R/'features.npz');S=np.load(R/'mixture_sources.npz');cm=read('carrier_metadata');qm=read('query_metadata');C=F['carrier'].astype(float);Q=F['query'].astype(float);mix=F['mixtures'].astype(float);y=np.eye(256)[[m['destination'] for m in cm]]
 test=np.array([m['split']=='test' for m in cm]);qt=np.array([m['split']=='test' for m in qm]);tm=[m for m in qm if m['split']=='test'];assert len(tm)==len(mix);assert all(m['test_row']==i for i,m in enumerate(tm));assert all(m['native_forward_match'] for m in tm)
 errors=np.array([m['is_error'] for m in tm]);degree=np.array([len(m['contributing_nodes']) for m in tm]);node=np.array([bool(m['remaining']) for m in tm]);app=np.array([m['applicable'] for m in tm]);probes={};models={};rows=[]
 families=[('linear',False),('affine',True)]+([('cross_entropy',False)] if (R/'ce_coef.npy').exists() else [])
 for name,affine in families:
  if name=='cross_entropy':p=(np.load(R/'ce_coef.npy').astype(float),np.zeros(256));info=read('ce_training')
  else:p,info=select(C,y,cm,lambda s,mm:np.mean(s.argmax(1)==[m['destination'] for m in mm]),affine)
  models[name]=p
  pred=predict(C[test],p).argmax(1);target=np.array([m['destination'] for m,t in zip(cm,test) if t]);boundary=np.array([m['boundary'] for m,t in zip(cm,test) if t]);info.update(test_single=rate(pred==target,np.ones(len(pred),bool)),test_graph_only=rate(pred==target,~boundary),boundary=rate(pred==target,boundary),all_classes_in_val=len(set(m['destination'] for m in cm if m['split']!='test')));probes[name]=info
  for i,m in enumerate(tm):
   source=S[str(i)].astype(float);ss=predict(source,p);single=ss.argmax(1);nodes=m['contributing_nodes'];ms=predict(mix[i],p);pred=ms.argmax(1);allcorrect=bool(nodes) and bool(np.all(single==nodes));ghost=bool(nodes) and int(pred[0]) not in nodes;actual=m['native_actual'];identity_error=float(np.max(np.abs(predict(mix[i,0],p)-S['weights_'+str(i)]@ss))) if nodes and m['attention_mass']>1e-5 else 0
   r=dict(index=m['index'],q=m['q'],test_row=i,is_error=m['is_error'],degree=len(nodes),remaining=m['remaining'],native_actual=actual,graph=m['graph'],attention_mass=m['attention_mass'],all_single_correct=allcorrect,single_correct=int(sum(single==nodes)),nodes=nodes,weights=S['weights_'+str(i)].tolist(),single_predictions=single.tolist(),predictions=pred.tolist(),ghost=ghost,outside_graph=int(pred[0]) not in m['graph'],matches_native_wrong=bool(m['is_error'] and pred[0]==actual),linear_identity_error=identity_error,probe=name)
   if m['is_error']:
    r['single_wrong_token_scores']=ss[:,actual].tolist();r['single_true_scores']=[float(ss[j,v]) for j,v in enumerate(nodes)];r['single_top3']=[np.argsort(z)[-3:][::-1].tolist() for z in ss];r['mixture_top5']=[dict(node=int(k),score=float(ms[0,k])) for k in np.argsort(ms[0])[-5:][::-1]]
   rows.append(r)
 # Label shuffle preserves each query's destination multiset.
 rng=np.random.default_rng(20261105);ys=y.copy()
 for ix in set(m['index'] for m in cm):
  ii=np.array([i for i,m in enumerate(cm) if m['index']==ix]);ys[ii]=ys[rng.permutation(ii)]
 p,inf=select(C,ys,cm,lambda s,mm:np.mean(s.argmax(1)==[m['destination'] for m in mm]),False);inf['test_single_accuracy_against_true']=float(np.mean(predict(C[test],p).argmax(1)==[m['destination'] for m,t in zip(cm,test) if t]));probes['shuffled']=inf
 summaries={}
 for name,_ in families:
  rr=[r for r in rows if r['probe']==name];allc=np.array([r['all_single_correct'] for r in rr]);ghost=np.array([r['ghost'] for r in rr]);match=np.array([r['matches_native_wrong'] for r in rr]);summaries[name]={}
  for label,mask in [('errors',errors),('normal_nodes',~errors&node),('normal_multiedge_nodes',~errors&node&app),('errors_all_singles_correct',errors&allc),('normal_multiedge_all_singles_correct',~errors&node&app&allc)]:
   summaries[name][label]=dict(n=int(mask.sum()),ghost_count=int(sum(ghost&mask)),ghost_rate=avg(ghost[mask]),same_wrong_token_count=int(sum(match&mask)),all_singles_correct_count=int(sum(allc&mask)),outside_graph_count=sum(bool(r['outside_graph']) for r,t in zip(rr,mask) if t))
  summaries[name]['strata']=[dict(remaining=k,errors=rate(ghost,errors&np.array([len(m['remaining'])==k for m in tm])),normal=rate(ghost,~errors&node&np.array([len(m['remaining'])==k for m in tm]))) for k in [1,2,3,4]]
 # Probe remaining-set membership and next token independently at each stage.
 yn=np.eye(257)[[m['next'] for m in qm]];ym=np.zeros((len(qm),256))
 for j,m in enumerate(qm):ym[j,m['remaining']]=1
 stage_results=[];stage_predictions={};parameters={}
 for si,stage in enumerate(read('plan')['stages']):
  for task,target,scorer in [('next',yn,nextscore),('membership',ym,member_auc)]:
   p,inf=select(Q[:,si],target,qm,scorer,True);ss=predict(Q[qt,si],p);pred=ss.argmax(1);ok=np.array([valid_next(int(v),m) for v,m in zip(pred,tm)]);inf.update(stage=stage,task=task,error_valid=rate(ok,errors),normal_node_valid=rate(ok,~errors&node),stop_valid=rate(ok,~node),error_membership_auc=member_auc(ss,[m for m in tm]) if False else member_auc(ss[errors],[m for m in tm if m['is_error']]) if task=='membership' else None);stage_results.append(inf);stage_predictions[stage+'_'+task]=pred.tolist();parameters[stage+'_'+task+'_coef']=p[0];parameters[stage+'_'+task+'_bias']=p[1]
  print(stage,stage_results[-2]['error_valid'],stage_results[-1]['error_valid'],flush=True)
 # Exhaustive pairs at first errors, no pair chosen by desired outcome.
 pairs=[]
 for family in ['linear','cross_entropy']:
  for i,m in enumerate(tm):
   if not m['is_error']:continue
   ss=predict(S[str(i)],models[family]);nodes=m['contributing_nodes'];single=ss.argmax(1)
   for j in range(len(nodes)):
    for k in range(j+1,len(nodes)):
     t=np.linspace(0,1,101);scores=t[:,None]*ss[j]+(1-t[:,None])*ss[k];p=scores.argmax(1);ghost=(p!=nodes[j])&(p!=nodes[k]);pairs.append(dict(probe=family,index=m['index'],q=m['q'],a=nodes[j],b=nodes[k],both_single_correct=bool(single[j]==nodes[j] and single[k]==nodes[k]),ghost_points=int(sum(ghost)),native_wrong_points=int(sum(p==m['native_actual'])),predictions=p.tolist(),t=t.tolist()))
 # Causal outcomes include all native predictions, not only first errors.
 interventions=read('interventions');causal=[]
 for condition in dict.fromkeys(r['condition'] for r in interventions):
  rr=[r for r in interventions if r['condition']==condition];assert len(rr)==len(tm)
  for name,mask in [('errors',errors),('normal_nodes',~errors&node),('normal_multiedge_nodes',~errors&node&app),('normal_stops',~node)]:
   ok=np.array([r['legal'] for r in rr]);causal.append(dict(condition=condition,subset=name,n=int(sum(mask)),legal=int(sum(ok&mask)),rate=avg(ok[mask])))
 np.savez_compressed(R/'probe_parameters.npz',**parameters,**{k+'_coef':v[0] for k,v in models.items()},**{k+'_bias':v[1] for k,v in models.items()})
 checks=read('checks');result=dict(plan=read('plan'),complete=read('COMPLETE'),carrier_probes=probes,mixture_summary=summaries,stage_results=stage_results,stage_predictions=stage_predictions,causal=causal,pair_summary=dict(pairs=len(pairs),correct_pairs=sum(p['both_single_correct'] for p in pairs),correct_pairs_with_ghost=sum(p['both_single_correct'] and p['ghost_points']>0 for p in pairs),correct_pairs_matching_native_wrong=sum(p['both_single_correct'] and p['native_wrong_points']>0 for p in pairs)),tests=dict(normal_nodes=int(sum(~errors&node)),errors=int(sum(errors)),normal_stops=int(sum(~node)),linear_mixture_identity_max_error=max(r['linear_identity_error'] for r in rows),all_shams_match=all(c['same_token'] for c in checks),full_hook_checks=sum(c['kind']=='full_hook' for c in checks)))
 save('results',result);save('mixture_predictions',rows);save('pair_sweeps',pairs)
 print(json.dumps({k:result[k] for k in ['carrier_probes','mixture_summary','causal','pair_summary','tests']},indent=2))
if __name__=='__main__':main()
