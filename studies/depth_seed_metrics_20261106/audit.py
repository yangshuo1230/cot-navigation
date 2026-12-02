"""Recount frozen final-checkpoint test predictions; no new generation."""
import sys,json,hashlib,gzip
from pathlib import Path
from collections import Counter
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified');sys.path.insert(0,str(ROOT/'src'))
from cot_navigation.config import load_config
from cot_navigation.data.dataset import ContextStore
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.protocols.trace_audit import validate_trace
from cot_navigation.protocols.render import context_prompt
R=ROOT/'studies/depth_seed_metrics_20261106';SOURCE=ROOT/'outputs/depth_sweep_4096_20261101/hard'
def save(n,x):(R/(n+'.json')).write_text(json.dumps(x,ensure_ascii=False,indent=2))
def ratio(n,d):return n/d if d else None
def reachable(adj,s,t):
 seen={s};queue=[s]
 for u in queue:
  if u==t:return True
  for v in adj[u]:
   if v not in seen:seen.add(v);queue.append(v)
 return False
def metrics(rows):
 good=[r for r in rows if r['valid_binary']];p=sum(r['label']==1 for r in rows);n=len(rows)-p
 tp=sum(r['label']==1 and r['prediction']==1 for r in good);tn=sum(r['label']==0 and r['prediction']==0 for r in good);fp=sum(r['label']==0 and r['prediction']==1 for r in good);fn=sum(r['label']==1 and r['prediction']==0 for r in good)
 ip=sum(r['label']==1 and not r['valid_binary'] for r in rows);ineg=sum(r['label']==0 and not r['valid_binary'] for r in rows)
 recall=ratio(tp,tp+fn);specificity=ratio(tn,tn+fp)
 return dict(n=len(rows),positive_support=p,negative_support=n,TP=tp,TN=tn,FP=fp,FN=fn,invalid_positive=ip,invalid_negative=ineg,coverage=ratio(len(good),len(rows)),accuracy=ratio(tp+tn,len(rows)),precision=ratio(tp,tp+fp),recall=recall,F1=ratio(2*tp,2*tp+fp+fn),specificity=specificity,balanced_accuracy=(recall+specificity)/2 if recall is not None and specificity is not None else None,all_positive_support_recall=ratio(tp,p),positive_accuracy=ratio(tp,p),negative_accuracy=ratio(tn,n),cot_legal=sum(r['cot_legal'] for r in rows),cot_legality=ratio(sum(r['cot_legal'] for r in rows),len(rows)),positive_cot_legal=sum(r['cot_legal'] and r['label']==1 for r in rows),positive_cot_legality=ratio(sum(r['cot_legal'] and r['label']==1 for r in rows),p),negative_cot_legal=sum(r['cot_legal'] and r['label']==0 for r in rows),negative_cot_legality=ratio(sum(r['cot_legal'] and r['label']==0 for r in rows),n),joint=sum(r['correct'] and r['cot_legal'] for r in rows),forced_stop=sum(r['forced_stop'] for r in rows),generation_limit_reached=sum(r['generation_limit_reached'] for r in rows),interrupted=sum(r['interrupted'] for r in rows),error_counts=dict(Counter(r['cot_error'] for r in rows if not r['cot_legal'])))
def main():
 cfg0=load_config([SOURCE/'dfs_state/L3/s0/resolved_config.yaml']);tok0=Tokenizer.from_config(cfg0);store=ContextStore(ROOT/cfg0.data.root);binding={x['name']:x for x in json.loads((ROOT/'studies/depth_attention_20261104/models.json').read_text())};out=[];detail=[];reference=None;graphs={}
 for protocol in ['dfs_state','dfs_nodes']:
  for depth in [3,6,9,12]:
   for seed in [0,1]:
    run=SOURCE/protocol/f'L{depth}/s{seed}';cfg=load_config([run/'resolved_config.yaml']);tok=Tokenizer.from_config(cfg);assert str(cfg.data.root)==str(cfg0.data.root) and len(tok)==len(tok0)
    cp=run/'checkpoints/step_01000000.pt';cp_hash=hashlib.sha256(cp.read_bytes()).hexdigest()
    if protocol=='dfs_state':assert cp_hash==binding[f'L{depth}_s{seed}']['sha256']
    complete=json.loads((run/'COMPLETE.json').read_text());assert complete['step']==1000000
    pp=run/'eval/predictions_test_last.jsonl';cached=json.loads((run/'eval/free_test_last.json').read_text());raw=[json.loads(line) for line in pp.read_text().splitlines() if line.strip()];assert len(raw)==512 and len({x['query_id'] for x in raw})==512
    signature=sorted((r['query_id'],r['label'],hashlib.sha256(json.dumps(r['prompt_tokens']).encode()).hexdigest()) for r in raw)
    if reference is None:reference=signature
    else:assert signature==reference,'Different evaluation population'
    rr=[]
    for r in raw:
     ix=r['query_id'];label=int(r['label']);prompt=r['prompt_tokens']
     if ix not in graphs:
      nn=store.node_vocab_ids(ix,tok);adj0=store.adj(ix);adj={nn[u]:[nn[v] for v in vs] for u,vs in enumerate(adj0)};s=int(store.arrays['s_topo'][ix]);t=int(store.arrays['t_topo'][ix]);edges=list(zip(store.arrays['edge_src'][ix].astype(int).tolist(),store.arrays['edge_dst'][ix].astype(int).tolist()));expected=context_prompt(tok,nn,edges,s,t);assert prompt==expected and int(reachable(adj,nn[s],nn[t]))==label;graphs[ix]=(adj,nn[s],nn[t])
     adj,s,t=graphs[ix];check=validate_trace(r['trace_tokens'],label,protocol,adj,s,t,tok);valid=r.get('pred') in [0,1] and not r.get('format_fail',False);correct=valid and r['pred']==label;assert correct==bool(r['correct'])
     rr.append(dict(query_id=ix,label=label,prediction=r.get('pred'),valid_binary=valid,correct=correct,cot_legal=bool(check['valid']),cot_error=check.get('error'),forced_stop=bool(r.get('forced_stop',False)),generation_limit_reached=bool(r.get('generation_limit_reached',False)),interrupted=bool(r.get('cot_interrupted',False)),trace_sha256=hashlib.sha256(json.dumps(r['trace_tokens']).encode()).hexdigest()))
    m=metrics(rr);assert m['positive_support']==m['negative_support']==256;assert abs(m['accuracy']-cached['overall']['answer_accuracy'])<1e-10
    semantic=cached.get('semantic',{})
    if 'valid_rate' in semantic:assert abs(m['cot_legality']-semantic['valid_rate'])<1e-10
    if 'positive_valid_rate' in semantic:assert abs(m['positive_cot_legality']-semantic['positive_valid_rate'])<1e-10
    name=f'{protocol}/L{depth}/s{seed}';record=dict(name=name,protocol=protocol,depth=depth,seed=seed,checkpoint=str(cp),checkpoint_sha256=cp_hash,predictions=str(pp),predictions_sha256=hashlib.sha256(pp.read_bytes()).hexdigest(),metrics=m)
    out.append(record);detail.append(dict(name=name,rows=rr));print(name,m['accuracy'],m['cot_legality'],m['positive_cot_legality'],m['negative_cot_legality'],m['TP'],m['TN'],m['FP'],m['FN'],m['invalid_positive'],m['invalid_negative'],flush=True)
 save('summary',dict(scope='hard N100/M200, original native test512, greedy free generation, 4096 context, scheduled final1M checkpoint; not reference-prefix attention subset or separate generalization test',dataset=str(store.root),fingerprint=store.fingerprint,models=out,queries=[dict(index=i,label=y,prompt_sha256=h) for i,y,h in reference]))
 with gzip.open(R/'per_query.json.gz','wt') as f:json.dump(detail,f)
 save('validation',dict(models=len(out),queries_per_model=512,positive=256,negative=256,same_query_ids_and_prompts=True,all_labels_BFS_verified=True,all_checkpoint_steps=1000000,all_answers_recounted=True,all_traces_semantically_revalidated=True,metrics_match_native_cached=True,no_new_inference=True))
if __name__=='__main__':main()
