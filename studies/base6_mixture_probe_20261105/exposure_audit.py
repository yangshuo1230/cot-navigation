"""Census of the exact four-variant DFS caches used by original base6 training."""
import os,sys,json,hashlib,time
from pathlib import Path
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified');sys.path.insert(0,str(ROOT/'studies/dfs_attention_lifecycle_20261030'))
import analyze as a
import numpy as np,torch
from cot_navigation.data.scale_prepared import identity,cache_path
BASE=ROOT/'studies/base6_mixture_probe_20261105';R=BASE/'exposure_audit'
def save(n,x):(R/(n+'.json')).write_text(json.dumps(x,ensure_ascii=False,allow_nan=False))
def main():
 R.mkdir(exist_ok=True);torch.set_num_threads(2);cfg=a.load_config([a.RUN/'resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg);cp=a.RUN/'checkpoints/best.pt';sha=hashlib.sha256(cp.read_bytes()).hexdigest();assert sha==json.loads((BASE/'plan.json').read_text())['sha256'];blob=torch.load(cp,map_location='cpu',weights_only=False);print('CHECKPOINT_KEYS',list(blob),flush=True)
 for k,v in blob.items():
  if isinstance(v,dict) and k not in ['model','optimizer','opt']:print('CHECKPOINT_DICT',k,list(v)[:30],flush=True)
 step=int(blob['step']);B=cfg.train.effective_query_batch_size;weights=np.array(cfg.train.scale_stage_weights).reshape(-1,6);ends=[0]+list(cfg.train.scale_stage_ends);draws=np.zeros(6)
 for stage,w in enumerate(weights):draws+=max(0,min(step,ends[stage+1])-ends[stage])*B*w/w.sum()
 save('plan',dict(sha256=sha,step=step,scope='all train graph nodes; all four cached train trajectories, after actual truncation; no model training',scale_roots=cfg.train.scale_roots,stage_ends=cfg.train.scale_stage_ends,stage_weights=weights.tolist(),expected_or_quota_scale_draws=draws.tolist(),sampling='full training cache census; each query and its four variants sampled uniformly by trainer; counts are cache frequencies, exposure estimates are not exact replay',trace_loss='per-query mean over trace tokens; candidate supervision weight uses reciprocal trace length including EOS',validations='verify cache identity, grammar, successor membership, visited filter and one independently rendered sampled variant per scale'))
 allstats=[]
 for si,root in enumerate(cfg.train.scale_roots):
  t0=time.time();store=a.ContextStore(ROOT/root);spec=identity(store,cfg,tok);path=cache_path(store,spec);assert json.loads(path.with_suffix('.json').read_text())==spec;Z=np.load(path);tokens=Z['tokens'];offsets=Z['offsets'];fields=Z['fields'];qoff=Z['query_offsets'];train=store.indices('train');assert np.array_equal(train,np.arange(50000));assert np.all(np.diff(qoff[:50001])==4);last=int(qoff[50000]);node_raw=store.arrays['node_token'][:50000];edges=store.arrays['edge_src'][:50000];N=node_raw.shape[1];D=int(edges.max())+1;deg=np.zeros((50000,N),dtype=np.int16)
  for j in range(edges.shape[1]):np.add.at(deg,(np.arange(50000),edges[:,j]),1)
  maxd=int(deg.max());K=maxd+1;H=np.zeros((2,3,K,K),dtype=np.int64);HW=np.zeros_like(H,dtype=float);tokenH=np.zeros((2,3,K,K),dtype=np.int64);tokenHW=np.zeros_like(tokenH,dtype=float);qHas=np.zeros((2,5),dtype=np.int64);traces=np.zeros(2,dtype=np.int64);queries=np.bincount(store.arrays['label'][:50000].astype(int),minlength=2);variant_label=np.zeros(2,dtype=np.int64);truncated=0;traceweight=np.zeros(2);allcandidateweight=np.zeros(2);parsechecks=0;statepos=np.zeros((2,3,6,K),dtype=np.int64)
  for ix in train:
   ix=int(ix);mapping=np.full(256,-1,dtype=np.int16);mapping[node_raw[ix]]=np.arange(N);degree_map=np.zeros(256,dtype=np.int16);degree_map[node_raw[ix]]=deg[ix]
   for vi in range(int(qoff[ix]),int(qoff[ix+1])):
    start,end=map(int,offsets[vi:vi+2]);P,ans,label,_=map(int,fields[vi]);body=tokens[start+P:start+ans];semi=np.flatnonzero(body==tok.id(';'));bars=np.flatnonzero(body==tok.id('|'));assert len(bars)==3*len(semi);bars=bars.reshape(-1,3);first=bars[:,0];second=bars[:,1];third=bars[:,2];starts=np.r_[0,semi[:-1]+1];valid=first>starts;cur=np.where(valid,body[np.maximum(first-1,0)]-tok.node_lo,0);dd=np.where(valid,degree_map[cur],0);count=third-second-1;action=body[third+1];terminal=(~valid)|(action==tok.id('<FOUND>'))|(action==tok.id('<EXHAUST>'));fresh=np.zeros(len(semi),bool)
    if valid.any():_,ui=np.unique(cur[valid],return_index=True);fresh[np.flatnonzero(valid)[ui]]=True
    cat=np.where(terminal,2,np.where(fresh,0,1));assert np.all(count<=dd);assert np.all(count>=0);key=np.ravel_multi_index((np.full(len(semi),label),cat,dd,count),H.shape);H+=np.bincount(key,minlength=H.size).reshape(H.shape);denom=ans-P+1;HW+=np.bincount(key,weights=np.full(len(semi),1/denom),minlength=H.size).reshape(H.shape)
    # Each field with k nodes contributes one supervised node step for each remaining r=k..1.
    for remaining in range(1,K):
     mask=count>=remaining
     if not mask.any():continue
     kk=np.ravel_multi_index((np.full(int(mask.sum()),label),cat[mask],dd[mask],np.full(int(mask.sum()),remaining)),tokenH.shape);bc=np.bincount(kk,minlength=tokenH.size).reshape(tokenH.shape);tokenH+=bc;tokenHW+=bc/denom
    # Include fresh field-start query positions, by context position and original outdegree.
    bins=np.minimum(np.searchsorted([512,1024,1536,2048,3072],P+second,side='left'),5);kk=np.ravel_multi_index((np.full(len(semi),label),cat,bins,dd),statepos.shape);statepos+=np.bincount(kk,minlength=statepos.size).reshape(statepos.shape)
    variant_label[label]+=1;traces[label]+=denom;traceweight[label]+=1;allcandidateweight[label]+=int(count.sum())/denom;truncated+=int(len(body)>0 and body[-1]==tok.id('<STOP>'))
    for threshold in range(1,6):qHas[label,threshold-1]+=int(np.any((cat==0)&(count>=threshold)))
    if ix%10000==0 and vi==qoff[ix]:
     # Direct semantic check of every completed record in fixed audit rows.
     raw=tokens[start:end].tolist();recs=a.parse(raw,P,tok);adj=store.adj(ix);rawnodes=store.node_vocab_ids(ix,tok)
     for rr in recs:
      if not rr['stack'] or rr['action'] in ['FOUND','EXHAUST']:continue
      cc=rr['stack'][-1];nbr={rawnodes[v] for v in adj[mapping[cc-tok.node_lo]]};assert set(rr['candidates'])<=nbr;assert not(set(rr['candidates'])&set(rr['visited']));parsechecks+=1
   if ix and ix%10000==0:print(json.dumps(dict(scale=N,query=ix,seconds=time.time()-t0)),flush=True)
  graphhist=[np.bincount(deg[store.arrays['label'][:50000]==lab].ravel(),minlength=K).tolist() for lab in [0,1]]
  stats=dict(scale=N,root=root,cache=str(path),cache_spec=spec,train_queries=50000,variants=int(last),label_queries=queries.tolist(),label_variants=variant_label.tolist(),graph_degree_hist_by_label=graphhist,field_counts=H.tolist(),field_trace_loss_weight=HW.tolist(),candidate_node_steps=tokenH.tolist(),candidate_node_trace_loss_weight=tokenHW.tolist(),fresh_init_position_degree=statepos.tolist(),variant_any_fresh_at_least_k=qHas.tolist(),trace_tokens_by_label=traces.tolist(),total_trace_weight_by_label=traceweight.tolist(),candidate_node_trace_weight_by_label=allcandidateweight.tolist(),truncated_variants=int(truncated),semantic_audit_records=parsechecks,max_degree=maxd,elapsed=time.time()-t0,expected_query_draws_to_checkpoint=float(draws[si]),expected_draws_per_train_query=float(draws[si]/50000),expected_draws_per_variant=float(draws[si]/last))
  save('n'+str(N),stats);allstats.append(stats);print('COMPLETE_SCALE',N,stats['elapsed'],flush=True);del Z,tokens,store
 save('COMPLETE',dict(scales=len(allstats),train_queries=sum(s['train_queries'] for s in allstats),variants=sum(s['variants'] for s in allstats),step=step,sha256=sha,scope='training distribution only, no final answer classification'))
if __name__=='__main__':main()
