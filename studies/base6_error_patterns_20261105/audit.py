"""All-field clean-prefix mistakes plus native first errors and suffix consistency."""
from common import *
from cot_navigation.data.scale_prepared import identity,cache_path
from cot_navigation.models.attention import apply_rope
import math
def match(e,events,legal,seq):
 pool=[i for i,t in enumerate(events) if legal[i] and t['stage']==e['stage'] and t['sub']==e['sub'] and t['phase']==e['phase'] and t['remaining']==e['remaining'] and abs(t['depth']-e['depth'])<=1 and abs(t['field_progress']-e['field_progress'])<=1]
 if e['stage']=='candidates':pool=[i for i in pool if events[i]['degree']==e['degree']]
 if not pool:return None
 def score(i):
  t=events[i];return (seq[t['q']]!=seq[e['q']])*10+(t['phase']!=e['phase'])*6+abs(t['remaining']-e['remaining'])*3+abs(t['field_progress']-e['field_progress'])*2+abs(t['depth']-e['depth'])+abs(t['visited_size']-e['visited_size'])/5+abs(t['q']-e['q'])/1000
 return min(pool,key=score)
def diagnostic(model,cap,seq,events,indices,tok,info):
 positions=sorted(indices);N=len(seq);D=128;pp=torch.arange(N,device='cuda')[None];rot=[];allrows=[]
 with torch.inference_mode():
  for li in range(6):
   qkv=cap[li][0].reshape(N,3,1,D);Q=apply_rope(qkv[:,0].transpose(0,1)[None],pp,10000.);K=apply_rope(qkv[:,1].transpose(0,1)[None],pp,10000.);rot.append((Q,K));qs=[events[i]['q'] for i in positions];log=Q[:,:,qs]@K.transpose(-2,-1)/math.sqrt(D);mask=torch.arange(N,device='cuda')[None,None,None,:]>torch.tensor(qs,device='cuda')[None,None,:,None];log.masked_fill_(mask,-torch.inf);allrows.append(log.softmax(-1)[0,0].cpu().numpy())
 out={}
 for j,ei in enumerate(positions):
  e=events[ei];q=e['q'];rr=e['current'];rt=features(e,seq,e['P']);rt.update(current_field_emitted=list(range(rr['start'],q+1)) if e['stage']=='stack' else list(range(rr['a']+1,q+1)) if e['stage']=='visited' else list(range(rr['b']+1,q+1)) if e['stage']=='candidates' else [],expected_identity_occurrences=[i for i in range(q+1) if seq[i] in e['expected']],predicted_identity_occurrences=[i for i in range(q+1) if seq[i]==e['prediction']],current_field_end_bar=[rr['a'] if e['stage']=='stack' else rr['b'] if e['stage']=='visited' else rr['c']] if e['stage'] in ['stack','visited','candidates'] else [])
  rt={k:[p for p in v if 0<=p<=q] for k,v in rt.items()};W=np.stack([v[j] for v in allrows]);route={k:W[:,v].sum(-1).tolist() for k,v in rt.items()};entropy=-(W*np.log(np.maximum(W,1e-30))).sum(-1)/max(math.log(q+1),math.log(2));top=[]
  for li,w in enumerate(W):top.append([dict(p=int(p),token=seq[p],role=info[p]['role'] if p<len(info) else 'unknown',record=info[p]['record'],weight=float(w[p])) for p in np.argsort(-w[:q+1])[:5]])
  check=float(max(abs(W.sum(-1)-1)));assert check<1e-5
  goal_hop=[]
  if e['stage']=='action':
   keys=list(range(rr['start'],rr['a']))
   for li in range(1,6):
    if keys:
     Q,K=rot[li-1]
     with torch.inference_mode():z=(Q[:,:,keys]@K.transpose(-2,-1)/math.sqrt(D));z.masked_fill_(torch.arange(N,device='cuda')[None,None,None,:]>torch.tensor(keys,device='cuda')[None,None,:,None],-torch.inf);g=z.softmax(-1)[0,0,:,e['P']-2].cpu().numpy()
     goal_hop.append(float(W[li,keys]@g))
    else:goal_hop.append(0.)
  out[ei]=dict(routes=route,entropy=entropy.tolist(),top=top,goal_via_stack=goal_hop,max_weight_sum_error=check)
 return out
def main():
 cfg,tok,store,model,sha=setup();plan=read(R/'plan.json');Z=np.load(cache_path(store,identity(store,cfg,tok)));T=Z['tokens'];off=Z['offsets'];qo=Z['query_offsets'];f=Z['fields'];native=read(R/'native_rollouts.json');native_by={r['index']:r for r in native};allrows=[];diagnostics=[];audits=[];suffix=[];mathchecks=[]
 for job in plan['jobs']:
  ix=job['index'];ids,adj=environment(store,ix,tok);vi=int(qo[ix]+job['variant']);start,end=map(int,off[vi:vi+2]);reference=T[start:end].tolist();P=int(f[vi,0]);ns=native_by[ix]['tokens'];names={str(v):f'N{i+1:02d}' for i,v in enumerate(ids)}
  for mode,fullseq in [('native',ns),('reference',reference)]:
   # STOP is budget interruption, not an omitted DFS node; final answers are out of scope.
   seq=fullseq[:fullseq.index(tok.id('<STOP>'))] if tok.id('<STOP>') in fullseq else fullseq[:-1] if mode=='reference' else fullseq
   o=oracle(seq,P,adj,seq[P-3],seq[P-2],tok);events=[e for e in o['events'] if e['stage']!='answer'];err=o['first_error'] if o['first_error'] and o['first_error']['stage']!='answer' else None
   if mode=='reference':assert err is None,f'bad reference {ix} {err}'
   if mode=='native':
    first_p=err['p'] if err else None;suf=local_suffix(fullseq,P,adj,fullseq[P-3],fullseq[P-2],tok,first_p);suffix.append(dict(index=ix,label=job['label'],first_p=first_p,**suf));seq=seq[:err['p']+1] if err else seq
   if not events:continue
   cap={};hooks=[]
   for li,block in enumerate(model.blocks):
    def grab(m,args,out,li=li):cap[li]=out.detach()
    hooks.append(block.attn.qkv.register_forward_hook(grab))
   with torch.inference_mode():L=model(torch.tensor(seq,device='cuda')[None])[0].cpu()
   for h in hooks:h.remove()
   legal=[];rows=[];error_indices=[];mismatches=[]
   for ei,e in enumerate(events):
    q=e['q'];pred=e['actual'] if mode=='native' else int(L[q].argmax());e['prediction']=pred;e['P']=P;e['degree']=len(adj[e['cur']]);row=compact(e,ix,job['label'],pred,mode,adj,ids,seq,tok);row['forward_match']=int(L[q].argmax())==pred if mode=='native' else True;rows.append(row);legal.append(row['legal'])
    if not row['legal']:error_indices.append(ei)
    if mode=='native' and not row['forward_match']:mismatches.append(q)
   controls={ei:match(events[ei],events,legal,seq) for ei in error_indices};selected=set(error_indices)|{v for v in controls.values() if v is not None};diag=diagnostic(model,cap,seq,events,selected,tok,o['info']) if selected else {}
   for ei in error_indices:
    ci=controls[ei];diagnostics.append(dict(**rows[ei],**diag[ei],names=names,expected_names=[names.get(str(v),tok.name(v)) for v in events[ei]['expected']],prediction_name=names.get(str(rows[ei]['prediction']),tok.name(rows[ei]['prediction'])),control=dict(**rows[ci],**diag[ci]) if ci is not None else None,context=seq[max(P,events[ei]['q']-12):events[ei]['q']+1]))
   if mode=='reference' and not mathchecks and selected:
    ii=sorted(selected)[0];q=events[ii]['q']
    with torch.inference_mode():lm,ww=model(torch.tensor(seq,device='cuda')[None],return_attn=True)
    for li in range(6):
     QKV=cap[li][0].reshape(len(seq),3,1,128);pp=torch.arange(len(seq),device='cuda')[None];Q=apply_rope(QKV[:,0].transpose(0,1)[None],pp,10000.);K=apply_rope(QKV[:,1].transpose(0,1)[None],pp,10000.);score=(Q[:,:,q:q+1]@K.transpose(-2,-1)/math.sqrt(128));score[:,:,:,q+1:]=-torch.inf;sparse=score.softmax(-1)[0,0,0];difference=float((sparse-ww[li][0,0,q]).abs().max());assert difference<1e-5;mathchecks.append(dict(layer=li+1,max_attention_error=difference,max_logits_error=float((lm[0,q].cpu()-L[q]).abs().max())))
    del lm,ww
   allrows.extend(rows);audits.append(dict(index=ix,label=job['label'],mode=mode,tokens=len(seq),observed_clean_predictions=len(rows),errors=len(error_indices),first_error=rows[error_indices[0]] if error_indices else None,native_forward_mismatches=mismatches,censored_stop=tok.id('<STOP>') in fullseq,terminal_records=sum(r['action'] in ['FOUND','EXHAUST'] for r in o['records'])));del cap,L
  print(json.dumps(dict(index=ix,done=len(audits)//2,diagnostics=len(diagnostics),reference_errors=sum(a['errors'] for a in audits if a['mode']=='reference'))),flush=True)
 with gzip.open(R/'clean_events.json.gz','wt') as z:json.dump(allrows,z)
 with gzip.open(R/'diagnostics.json.gz','wt') as z:json.dump(diagnostics,z)
 save('audits',audits);save('suffix_audits',suffix);save('math_checks',mathchecks);save('COMPLETE',dict(queries=len(plan['jobs']),clean_prediction_events=len(allrows),diagnostic_errors=len(diagnostics),natural_queries=sum(a['mode']=='native' for a in audits),reference_queries=sum(a['mode']=='reference' for a in audits),native_forward_mismatch_events=sum(len(a['native_forward_mismatches']) for a in audits),scope='CoT errors only; no final answer classification'))
if __name__=='__main__':main()
