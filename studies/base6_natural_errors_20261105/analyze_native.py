"""First-illegal-token audit and attention on genuine native prefixes, old base6."""
import os,sys,json,gzip,hashlib
from pathlib import Path
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified');sys.path.insert(0,str(ROOT/'studies/dfs_attention_lifecycle_20261030'))
import analyze as a
os.environ['CUDA_VISIBLE_DEVICES']='0'
import torch,numpy as np
OUT=ROOT/'studies/base6_natural_errors_20261105'
def save(n,x):(OUT/(n+'.json')).write_text(json.dumps(x,ensure_ascii=False))

def oracle(seq,P,adj,source,target,tok):
 stack=[source];visited=[source];seen={source};tops=set();record=0;start=P;stage='stack';j=0;chosen=[];previous='ROOT';records=[];events=[];terminal=None;arg=None
 info=[dict(role=['graph_marker','graph_source','graph_target'][p%3],record=-1,description=f'边{p//3+1} / '+['EDGE','起点','终点'][p%3]) for p in range(P-4)]+[dict(role=r,record=-1,description=d) for r,d in [('syntax','QUERY'),('source','查询起点'),('target','查询目标'),('syntax','prompt结束 |')]]
 for p in range(P,len(seq)):
  ns=set(adj[stack[-1]])-seen;fresh=stack[-1] not in tops;sub='root' if record==0 else 'fresh' if fresh else 'revisit';r=dict(start=start,a=start+len(stack),b=start+len(stack)+1+len(visited),c=start+len(stack)+2+len(visited)+len(ns),stack=stack[:],visited=visited[:],candidates=chosen[:],action=None,argument=arg)
  if stage in ['stack','visited']:
   vals=stack if stage=='stack' else visited;allowed={vals[j]} if j<len(vals) else {tok.id('|')};phase=(stage+'_init_'+previous if stage=='stack' else 'visited_init') if j==0 else stage+'_end' if j==len(vals) else stage+'_continue';role=stage if j<len(vals) else 'syntax';remaining=len(vals)-j
  elif stage=='candidates':
   left=ns-set(chosen);allowed=left or {tok.id('|')};phase=('candidate_init_'+sub if left else 'candidate_empty') if not chosen else 'candidate_continue' if left else 'candidate_end';role='candidates' if left else 'syntax';remaining=len(left)
  elif stage=='action':
   action='FOUND' if stack[-1]==target else 'PUSH' if ns else 'POP' if len(stack)>1 else 'EXHAUST';allowed={tok.id('<'+action+'>')};phase='action_'+action;role='action';remaining=0
  elif stage=='argument':allowed={chosen[0]};phase='push_argument';role='argument';remaining=0
  elif stage=='semicolon':allowed={tok.id(';')};phase='record_end';role='syntax';remaining=0
  else:allowed={tok.yes if terminal=='FOUND' else tok.no};phase='answer';role='answer';remaining=0
  t=seq[p];legal=t in allowed;reason=None
  if not legal:
   reason=('early_end' if t==tok.id('|') else 'wrong_node' if tok.node_lo<=t<tok.node_lo+tok.n_node_tokens else 'wrong_symbol')+'_'+stage
  e=dict(index=None,p=p,q=p-1,record=record,phase=phase,sub=(previous if phase.startswith('stack') else sub),stage=stage,field_progress=j if stage in ['stack','visited'] else len(chosen),remaining=remaining,depth=len(stack),visited_size=len(visited),outdegree=len(ns),cur=stack[-1],start=start,expected=sorted(allowed),actual=t,legal=legal,reason=reason,current=r,history=[x.copy() for x in records])
  events.append(e);info.append(dict(role=role if t in allowed or t>=tok.node_lo else 'syntax',record=record,description=f'R{record+1} {phase}'+(' · 首错输出' if not legal else '')))
  if not legal:return dict(events=events,info=info,records=records,current=r,first_error=e,complete=False)
  if stage in ['stack','visited']:
   if t==tok.id('|'):stage='visited' if stage=='stack' else 'candidates';j=0;chosen=[]
   else:j+=1
  elif stage=='candidates':
   if t==tok.id('|'):stage='action'
   else:chosen.append(t)
  elif stage=='action':stage='argument' if action=='PUSH' else 'semicolon'
  elif stage=='argument':arg=t;stage='semicolon'
  elif stage=='semicolon':
   r.update(end=p+1,candidates=chosen[:],action=action,argument=arg if action=='PUSH' else None);records.append(r);tops.add(stack[-1]);previous=action
   if action=='PUSH':stack=stack+[arg];visited=visited+[arg];seen.add(arg)
   elif action=='POP':stack=stack[:-1]
   else:terminal=action
   record+=1;start=p+1;stage='answer' if terminal else 'stack';j=0;chosen=[];arg=None
  else:return dict(events=events,info=info,records=records,current=None,first_error=None,complete=True)
 return dict(events=events,info=info,records=records,current=r,first_error=None,complete=False)

def features(e,seq,P):
 q=e['q'];r=e['current'];history=e['history'];node=e['expected'][0] if len(e['expected'])==1 else None;edge=np.array(seq[:P-4]).reshape(-1,3);adj=[3*int(i)+2 for i in np.flatnonzero(edge[:,1]==e['cur'])]
 rt=dict(prompt_bar=[P-1],query_source=[P-3],query_target=[P-2],graph_outgoing_shift3=[p+3 for p in adj],graph_outgoing_raw=adj,current_stack=list(range(r['start'],r['a'])),current_visited=list(range(r['a']+1,r['b'])),current_candidates=list(range(r['b']+1,r['c'])),visited_end_bar=[r['b']],history_roots=[x['start'] for x in history],all_bars=[i for i in range(q+1) if seq[i]==a.TOK.id('|')])
 if history:
  prev=history[-1];rt['previous_semicolon']=[prev['end']-1];rt['previous_PUSH_argument']=[prev['c']+2] if prev['action']=='PUSH' else []
 old=[x for x in history if x['stack'][-1]==e['cur'] and x['action']=='PUSH'];rt['old_PUSH_pair']=[old[-1]['c']+1,old[-1]['c']+2] if old else []
 rt['successor_roots']=[x['start'] for i,x in enumerate(history+[r]) if i and (history+[r])[i-1]['action']=='PUSH' and (history+[r])[i-1]['visited'][-1]==seq[q]]
 rt['parent_first_visited']=[x['a']+1 for x in history if node is not None and len(x['stack'])>=2 and x['stack'][-2]==node]
 rt['chosen_candidate']=[p for p in range(r['b']+1,min(q+1,r['c'])) if seq[p] in e['expected']]
 if e['phase'].startswith('candidate'):
  rt['remaining_carriers']=[3*int(i)+5 for i in np.flatnonzero((edge[:,1]==e['cur']) & np.isin(edge[:,2],e['expected']))]
  rt['emitted_carriers']=[3*int(i)+5 for i in np.flatnonzero((edge[:,1]==e['cur']) & np.isin(edge[:,2],r['candidates']))]
  rt['visited_carriers']=[3*int(i)+5 for i in np.flatnonzero((edge[:,1]==e['cur']) & np.isin(edge[:,2],r['visited']))]
 return {k:[i for i in dict.fromkeys(v) if 0<=i<=q] for k,v in rt.items()}

def main():
 OUT.mkdir(exist_ok=True);(OUT/'explorer').mkdir(exist_ok=True);torch.set_num_threads(2);cfg=a.load_config([a.RUN/'resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg);a.TOK=tok;model=a.build_model(cfg.model,len(tok),tok.pad).eval().cuda();model.requires_grad_(False);cp=a.RUN/'checkpoints/best.pt';sha=hashlib.sha256(cp.read_bytes()).hexdigest();assert sha==json.loads((a.OUT/'plan.json').read_text())['checkpoint_sha256'];model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model']);store=a.ContextStore(a.ROOT/'data/scale_v1'/a.SETS['n100']);cases=json.loads((a.OUT/'free_rollouts.json').read_text());all_events=[];audits=[]
 save('plan',dict(checkpoint=str(cp),sha256=sha,step=185000,scope='All 12 pre-existing native middle/long rollouts; no additional generation or outcome selection',indices=[c['index'] for c in cases],labels=[c['label'] for c in cases],lags=[0,1,2,4,8,16],control_exclusion_tokens=16))
 for case in cases:
  ix=case['index'];data=store.render(ix,'dfs_state',tok);P=data.prompt_len;ids=[int(v) for v in store.node_vocab_ids(ix,tok)];mapping={v:f'N{i+1:02d}' for i,v in enumerate(ids)};inverse={v:i for i,v in enumerate(ids)};adj={ids[i]:[ids[j] for j in nn] for i,nn in enumerate(store.adj(ix))};seq=case['tokens'];o=oracle(seq,P,adj,seq[P-3],seq[P-2],tok);error=o['first_error'];
  if error:
   t=error['actual'];rr=error['current'];error['candidate_error_type']='outside_graph' if t not in ids else 'duplicate' if t in rr['candidates'] else 'already_visited' if t in rr['visited'] else 'not_outgoing'
  end=error['p']+1 if error else len(seq);seq=seq[:end];assert len(o['info'])==len(seq);assert len(o['records'])==case['valid_records'];assert bool(error)==(not case['full_valid'])
  legal_end=o['records'][-1]['end'] if o['records'] else P;audit=a.replay_state(store.adj(ix),int(store.arrays['s_topo'][ix]),int(store.arrays['t_topo'][ix]),seq[P:legal_end],tok,inverse);assert audit['records']==len(o['records']) and (audit['valid'] if case['full_valid'] else audit['error']=='missing_terminal')
  cap={}
  def grab5(m,args,out):cap['x']=out[0].clone()
  def grabA(m,args,out):cap['a']=out[0].clone()
  h=model.blocks[4].register_forward_hook(grab5);h2=model.blocks[5].attn.register_forward_hook(grabA)
  with torch.inference_mode():
   logits,ws=model(torch.tensor(seq,device='cuda')[None],return_attn=True);x=cap['x'];block=model.blocks[5];noa=model.lm_head(model.final_norm(x+block.ffn(block.norm2(x))))[0].argmax(-1).cpu().tolist();nof=model.lm_head(model.final_norm(x+cap['a']))[0].argmax(-1).cpu().tolist();lens=model.lm_head(model.final_norm(x))[0].argmax(-1).cpu().tolist()
  h.remove();h2.remove();del cap,x
  W=np.stack([w[0,0].cpu().numpy() for w in ws]);L=logits[0].cpu().numpy();entropy=-(W*np.log(np.maximum(W,1e-30))).sum(-1)/np.maximum(np.log(np.arange(len(seq))+1),np.log(2))[None,:];mismatches=[]
  for e in o['events']:
   q=e['q'];rt=features(e,seq,P);e['index']=ix;e['label']=case['label'];e['full_healthy']=case['full_valid'];e['error_q']=error['q'] if error else None;e['input_role']=o['info'][q]['role'];e['input']=seq[q];e['input_label']=mapping.get(seq[q],tok.name(seq[q]));e['actual_label']=mapping.get(e['actual'],tok.name(e['actual']));e['expected_labels']=[mapping.get(v,tok.name(v)) for v in e['expected']];e['routes']={k:W[:,q,v].sum(-1).tolist() for k,v in rt.items()};e['entropy']=entropy[:,q].tolist();e['top1_mass']=W[:,q].max(-1).tolist();
   kk=rt.get('graph_outgoing_shift3',[]);group=W[:,q,kk];mass=group.sum(-1);dist=group/np.maximum(mass[:,None],1e-30);e['edge_peak_share']=dist.max(-1).tolist() if len(kk) else [0.]*6;e['edge_entropy']=(-(dist*np.log(np.maximum(dist,1e-30))).sum(-1)/np.log(len(kk))).tolist() if len(kk)>1 else [0.]*6;e['outgoing_edges']=len(kk);e['last_readout']=dict(no_attention=tok.name(noa[q]),no_attention_legal=noa[q] in e['expected'],no_ffn=tok.name(nof[q]),no_ffn_legal=nof[q] in e['expected'],L5_lens=tok.name(lens[q]),L5_lens_legal=lens[q] in e['expected']);e['top']=[[dict(position=int(k),label=mapping.get(seq[k],tok.name(seq[k])),role=o['info'][k]['role'],record=o['info'][k]['record']+1,weight=float(w[k])) for k in np.argsort(-w[:q+1])[:3]] for w in W[:,q]]
   log=L[q];allowed=e['expected'];mask=np.ones(len(tok),bool);mask[allowed]=False;z=np.exp(log-log.max());z/=z.sum();e['legal_probability']=float(z[allowed].sum());e['legal_margin']=float(log[allowed].max()-log[mask].max());e['forward_matches_native']=int(log.argmax())==e['actual']
   if not e['forward_matches_native']:mismatches.append(q)
   e.pop('history');e.pop('current');all_events.append(e)
  audits.append(dict(index=ix,label=case['label'],full_healthy=case['full_valid'],legal_records=len(o['records']),first_error={k:error[k] for k in ['p','q','record','phase','reason','actual_label','expected_labels','forward_matches_native','candidate_error_type']} if error else None,replay_error=audit['error'],forward_mismatch_positions=mismatches))
  if error:
   labels=[mapping.get(t,tok.name(t).strip('<>')) for t in seq];records=[]
   rr=o['records']+([dict(o['current'],end=len(seq),action='未完成')] if o['current'] else [])
   for ri,r in enumerate(rr):records.append(dict(record=ri+1,start=r['start'],end=r['end'],a=r['a'],b=r['b'],c=r['c'],stack=[mapping.get(t,tok.name(t)) for t in seq[r['start']:min(r['a'],len(seq))]],visited=[mapping.get(t,tok.name(t)) for t in seq[r['a']+1:min(r['b'],len(seq))]],candidates=[mapping.get(t,tok.name(t)) for t in seq[r['b']+1:min(r['c'],len(seq))]],action=r.get('action') or '未完成',argument=mapping.get(r.get('argument'))))
   raw=W.astype('<f4').tobytes();(OUT/'explorer'/f'{ix}.attention.f32.gz').write_bytes(gzip.compress(raw,compresslevel=3));summary=dict(index=ix,label=case['label'],records=len(records),tokens=len(seq),max_depth=max(e['depth'] for e in o['events']),pushes=sum(r['action']=='PUSH' for r in records),pops=sum(r['action']=='POP' for r in records),visited=max(e['visited_size'] for e in o['events']),first_error_q=error['q'],first_error_p=error['p'],legal_records=len(o['records']),first_error_phase=error['phase'],first_error_reason=error['reason'])
   export=dict(labels=labels,raw_ids=seq,info=o['info'],prompt_len=P,records=records,graph=dict(labels=list(mapping.values()),edges=[[inverse[seq[p+1]],inverse[seq[p+2]]] for p in range(0,P-4,3)]),source=labels[P-3],target=labels[P-2],default_position=error['q'],summary=summary,attention_shape=list(W.shape),attention_sha256=hashlib.sha256(raw).hexdigest(),checkpoint=str(cp));(OUT/'explorer'/f'{ix}.json').write_text(json.dumps(export,ensure_ascii=False))
  save('audits',audits);print(json.dumps(audits[-1],ensure_ascii=False),flush=True);del logits,ws,W,L
 with gzip.open(OUT/'events.json.gz','wt') as f:json.dump(all_events,f,ensure_ascii=False)
 save('COMPLETE',dict(queries=len(cases),errors=sum(bool(a['first_error']) for a in audits),healthy=sum(a['full_healthy'] for a in audits),events=len(all_events),all_first_error_rows_native_match=all(a['first_error']['forward_matches_native'] for a in audits if a['first_error'])))
if __name__=='__main__':main()
