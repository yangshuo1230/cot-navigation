"""Independent input arms and legal goal counterfactuals; no activation edits."""
from run import *
CONTROL_ONLY="--controls-only" in sys.argv
_save=save
def save(n,v):_save(("controls." if CONTROL_ONLY else "")+n,v)
def generate(model,tok,prefix):
 cache=model.new_cache(1,'cuda',torch.float32);cache.valid_length=len(prefix);out=[]
 with torch.inference_mode():
  log=model(torch.tensor(prefix,device='cuda')[None],cache=cache,cache_mode='prefill')
  for j in range(16):
   t=int(log[0,-1].argmax());out.append(t)
   if t==tok.id('|') or not tok.node_lo<=t<tok.node_lo+tok.n_node_tokens:break
   p=len(prefix)+j;cache.valid_length=p+1;log=model(torch.tensor([[t]],device='cuda'),positions=torch.tensor([[p]],device='cuda'),cache=cache,cache_mode='decode')
 return out
def main():
 OUT.mkdir(exist_ok=True);torch.set_num_threads(2);plan=json.loads((PREV/'plan.json').read_text());rows=[];goals=[];selection=[]
 for binding in json.loads((PREV/'models.json').read_text()):
  name=binding['name'];cp=Path(binding['checkpoint']);assert hashlib.sha256(cp.read_bytes()).hexdigest()==binding['sha256'];cfg=a.load_config([cp.parent.parent/'resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg);a.TOK=tok;model=a.build_model(cfg.model,len(tok),tok.pad).eval().cuda();model.requires_grad_(False);model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model']);store=a.ContextStore(ROOT/cfg.data.root)
  for spec in [s for s in plan['queries'] if s['split']=='test']:
   ix=spec['index'];data=store.render(ix,'dfs_state',tok);seq=data.tokens[:-1];P=data.prompt_len;recs=a.parse(seq,P,tok);edge=np.array(seq[:P-4]).reshape(-1,3);ids=[int(v) for v in store.node_vocab_ids(ix,tok)];inv={v:i for i,v in enumerate(ids)};choices=[]
   for ri,r in enumerate(recs):
    u=r['stack'][-1]
    if not ri or r['action']=='FOUND' or any(p['stack'][-1]==u for p in recs[:ri]):continue
    ns=set(edge[edge[:,1]==u,2].tolist())
    for v in sorted(ns&set(r['visited'])):
     if v in [seq[P-3],seq[P-2]]:continue
     ws=[w for w in ids if w not in ns|set(r['visited'])|{u,seq[P-3],seq[P-2]} and inv[w]>inv[u] and inv[w]//10==inv[v]//10]
     if ws:choices.append((ri,r,v,ws[0],ns))
   selection.append(dict(model=name,index=ix,label=spec['label'],fresh_cross_available=bool(choices)))
   if choices:
    ri,r,v,w,ns=min(choices,key=lambda z:(abs(z[0]-len(recs)/2),z[0],z[2]));u=r['stack'][-1];prefix=seq[:r['b']+1];gold=set(r['candidates']);jobs=[('baseline',prefix,gold)]
    perm=lambda t:w if t==v else v if t==w else t
    edited=prefix[:];edited[r['a']+1:r['b']]=[perm(t) for t in edited[r['a']+1:r['b']]];jobs.append(('current_visited_only',edited,gold|{v}))
    for role in ['selected_candidate','PUSH_argument','selected_and_argument','unselected_candidate']:
     edited=prefix[:]
     for past in recs[:ri]:
      pp=[]
      if past['action']=='PUSH' and past['argument']==v:
       if role in ['selected_candidate','selected_and_argument']:pp.append(past['b']+1)
       if role in ['PUSH_argument','selected_and_argument']:pp.append(past['c']+2)
      if role=='unselected_candidate':pp=[p for p in range(past['b']+1,past['c']) if not(p==past['b']+1 and past['action']=='PUSH')]
      for p in pp:
       if edited[p]==v:edited[p]=w
     jobs.append(('history_'+role+'_only',edited,gold|{v}))
    edited=prefix[:]
    for p in range(0,P-4,3):
     if edited[p+1]==u and edited[p+2]==v:edited[p+2]=w
    jobs.append(('current_edge_only',edited,gold|{w}))
    paired=prefix[:]
    for p in range(0,P-4,3):
     if paired[p+1]!=u:paired[p+1],paired[p+2]=perm(paired[p+1]),perm(paired[p+2])
    for p in range(P,len(paired)):paired[p]=perm(paired[p])
    adj=[[] for _ in ids]
    for _,s,t in np.array(paired[:P-4]).reshape(-1,3):adj[inv[int(s)]].append(inv[int(t)])
    check=a.replay_state(adj,int(store.arrays['s_topo'][ix]),int(store.arrays['t_topo'][ix]),paired[P:recs[ri-1]['end']],tok,inv);assert check['error']=='missing_terminal' and check['records']==ri
    jobs.append(('legal_graph_history_permutation',paired,gold|{v}))
    keep=paired[:];keep[r['a']+1:r['b']]=prefix[r['a']+1:r['b']];jobs.append(('paired_history_keep_original_current_visited',keep,gold|{v}))
    graph_only=prefix[:];graph_only[:P]=paired[:P];jobs.append(('paired_graph_only',graph_only,gold))
    history_only=prefix[:];history_only[P:]=paired[P:];jobs.append(('paired_history_only',history_only,gold|{v}))
    if CONTROL_ONLY:jobs=[j for j in jobs if j[0] in ['baseline','paired_graph_only','paired_history_only']]
    original_hash=hashlib.sha256(np.asarray(prefix,dtype=np.int64).tobytes()).hexdigest()
    for condition,edited,expected in jobs:
     out=generate(model,tok,edited);nodes=out[:-1] if out[-1]==tok.id('|') else out;well=out[-1]==tok.id('|') and len(nodes)==len(set(nodes));rows.append(dict(model=name,index=ix,label=spec['label'],record=ri+1,condition=condition,cur=tok.name(u),excluded=tok.name(v),alternate=tok.name(w),output=[tok.name(t) for t in out],expected=[tok.name(t) for t in sorted(expected)],expected_correct=well and set(nodes)==expected,original_correct=well and set(nodes)==gold,excluded_returned=v in nodes,original_prefix_hash=original_hash,input_hash=hashlib.sha256(np.asarray(edited,dtype=np.int64).tobytes()).hexdigest(),edited_positions=[p for p,(x,y) in enumerate(zip(prefix,edited)) if x!=y],no_activation_hooks=True,previous_records_legal=condition=='legal_graph_history_permutation'))
   # Same printed state and graph; a newly arrived empty-candidate node becomes goal.
   gg=[(ri,r) for ri,r in enumerate(recs) if ri and r['action']=='POP' and not r['candidates'] and len(r['stack'])>1 and not any(p['stack'][-1]==r['stack'][-1] for p in recs[:ri])]
   if gg and not CONTROL_ONLY:
    ri,r=min(gg,key=lambda z:abs(z[0]-len(recs)/2));prefix=seq[:r['c']+1];u=r['stack'][-1];new=prefix[:];new[P-2]=u
    audit=a.replay_state(store.adj(ix),int(store.arrays['s_topo'][ix]),inv[u],seq[P:recs[ri-1]['end']],tok,inv);assert audit['error']=='missing_terminal' and audit['records']==ri
    for condition,edited,expected in [('baseline',prefix,'POP'),('query_goal_is_current_node',new,'FOUND')]:
     with torch.inference_mode():log=model(torch.tensor(edited,device='cuda')[None])
     pred=int(log[0,-1].argmax());goals.append(dict(model=name,index=ix,label=spec['label'],record=ri+1,condition=condition,expected=expected,prediction=tok.name(pred).strip('<>'),correct=tok.name(pred).strip('<>')==expected,only_query_target_changed=condition!='baseline',previous_records_legal=True))
   save('semantic_results',rows);save('goal_results',goals);save('semantic_selection',selection);print(json.dumps(dict(model=name,index=ix,conditions=len(rows),goals=len(goals))),flush=True)
  del model;torch.cuda.empty_cache()
 save('SEMANTIC_COMPLETE',dict(models=8,conditions=len(rows),goal_conditions=len(goals),activation_and_input_arms_separate=True))
if __name__=='__main__':main()
