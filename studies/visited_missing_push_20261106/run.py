"""Cross-query L10 donors: outside graph vs graph node lacking PUSH history.

Frozen receiver positions from visited_l10_l12_20261105; reference-prefix study.
"""
import os, sys, json, hashlib
from pathlib import Path
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified')
sys.path.insert(0,str(ROOT/'studies/visited_l10_l12_20261105'))
import run as previous
os.environ['CUDA_VISIBLE_DEVICES']='0'
import torch, numpy as np
a=previous.a
OUT=ROOT/'studies/visited_missing_push_20261106'
OLD=ROOT/'studies/visited_l10_l12_20261105'
PREV=ROOT/'studies/depth_attention_20261104'
def save(n,x):(OUT/(n+'.json')).write_text(json.dumps(x,ensure_ascii=False))
def main():
 torch.set_num_threads(2)
 binding=next(x for x in json.loads((PREV/'models.json').read_text()) if x['name']=='L12_s1')
 cp=Path(binding['checkpoint']);assert hashlib.sha256(cp.read_bytes()).hexdigest()==binding['sha256']
 cfg=a.load_config([cp.parent.parent/'resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg);a.TOK=tok
 gpu=a.build_model(cfg.model,len(tok),tok.pad).eval().cuda();gpu.requires_grad_(False)
 gpu.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model'])
 model=a.build_model(cfg.model,len(tok),tok.pad).eval();model.requires_grad_(False);model.load_state_dict({k:v.cpu() for k,v in gpu.state_dict().items()})
 store=a.ContextStore(ROOT/cfg.data.root);plan=json.loads((PREV/'plan.json').read_text())
 specs=[x for x in plan['queries'] if x['split']=='test'];selected=[x for x in json.loads((OLD/'selection.json').read_text()) if x.get('available',True)]
 save('plan',dict(model=binding,queries=specs,receiver_positions=selected,donor_selection='other-query visited continuation; original donor prediction correct; up to 3 distinct target nodes per regime, matching visited offset, visited length, then absolute query position; no receiver-outcome selection',scope='one receiver position; original history; downstream recomputed; graph membership from full 100-node metadata',regimes=['same_target','pushed_wrong','unPUSHed_in_graph','outside_graph']))
 # Build natural donor bank; all donor positions are visited node continuations.
 bank=[]
 for spec in specs:
  ix=spec['index'];d=store.render(ix,'dfs_state',tok);seq=d.tokens[:-1];recs=a.parse(seq,d.prompt_len,tok);cap={}
  def grabA(m,args,out):cap['attention']=out[0].detach().cpu()
  def grabR(m,args,out):cap['residual']=out[0].detach().cpu()
  hs=[gpu.blocks[9].attn.register_forward_hook(grabA),gpu.blocks[9].register_forward_hook(grabR)]
  with torch.inference_mode():logits=gpu(torch.tensor(seq,device='cuda')[None])
  preds=logits[0].argmax(-1).cpu();del logits
  for h in hs:h.remove()
  for ri,r in enumerate(recs):
   for q in range(r['a']+1,r['b']-1):
    target=seq[q+1]
    if int(preds[q])!=target:continue
    bank.append(dict(index=ix,q=q,target=target,offset=q-r['a']-1,length=len(r['visited']),attention=cap['attention'][:,q:q+1].clone(),residual=cap['residual'][:,q:q+1].clone()))
  print('bank',ix,len(bank),flush=True)
 torch.save(bank,OUT/'donor_bank.pt')
 rows=[];checks=[];fullchecks=[];availability=[]
 for spec in specs:
  ix=spec['index'];jobs=[e for e in selected if e['index']==ix]
  if not jobs:continue
  d=store.render(ix,'dfs_state',tok);seq=d.tokens[:-1];P=d.prompt_len;recs=a.parse(seq,P,tok);roles,rids=a.metadata(seq,P,recs,tok);graph=set(store.node_vocab_ids(ix,tok));cap={}
  def grabI(m,args):cap['input']=args[0].detach().cpu()
  def grabA(m,args,out):cap['attention']=out[0].detach().cpu()
  hs=[gpu.blocks[9].register_forward_pre_hook(grabI),gpu.blocks[9].attn.register_forward_hook(grabA)]
  cache=gpu.new_cache(1,'cuda',torch.float32);cache.valid_length=len(seq)
  with torch.inference_mode():base,weights=gpu(torch.tensor(seq,device='cuda')[None],cache=cache,cache_mode='prefill',return_attn=True)
  for h in hs:h.remove()
  base=base.cpu();W12={e['q']:weights[11][0,0,e['q']].cpu() for e in jobs};del weights
  cache.k=[x.cpu() for x in cache.k];cache.v=[x.cpu() for x in cache.v];cache.lengths=cache.lengths.cpu()
  for e in jobs:
   q=e['q'];ri=e['record']-1;r=recs[ri];v=seq[q+1];vp=e['correct_argument'];args={rr['argument']:rr['c']+2 for rr in recs[:ri] if rr['action']=='PUSH'}
   assert int(base[0,q].argmax())==v
   root=seq[P];past_nodes={int(x) for x in seq[:q+1] if tok.name(int(x)).startswith('<V')}
   pushkeys=list(args.values());offset=q-r['a']-1;pos=torch.tensor([[q]]);cache.valid_length=q+1
   savedk=[x[:,:,q:q+1].clone() for x in cache.k];savedv=[x[:,:,q:q+1].clone() for x in cache.v];old=cap['attention'][:,q:q+1]
   def run(condition,donor=None,new10=None,residual=None,freeze=False,zeroatt=False,zeroffn=False,skip12=False,regime='baseline',rank=None):
    w=donor['target'] if donor else None
    with torch.inference_mode():
     x=residual if residual is not None else cap['input'][:,q:q+1]+(old if new10 is None else new10)
     if residual is None:x=x+model.blocks[9].ffn(model.blocks[9].norm2(x))
     x,_=model.blocks[10](x,pos,cache=cache,cache_mode='decode',layer_idx=10,return_attn=True)
     b=model.blocks[11];att,ww=b.attn(b.norm1(x),pos,cache=cache,cache_mode='decode',layer_idx=11,return_attn=True);weights12=ww[0,0,0].clone();used=weights12.clone()
     if freeze:
      used.zero_();n=min(len(used),len(W12[q]));used[:n]=W12[q][:n];att=torch.nn.functional.linear((used[:,None]*cache.v[11][0,0,:len(used)]).sum(0),b.attn.proj.weight)[None,None]
     y=x+(att*0 if zeroatt or skip12 else att);y=y+(b.ffn(b.norm2(y))*0 if zeroffn or skip12 else b.ffn(b.norm2(y)))
     log=model.lm_head(model.final_norm(y))[0,0];prob=log.softmax(-1);pred=int(log.argmax());before=model.lm_head(model.final_norm(x))[0,0];top=weights12.topk(7)
    entropy=float(-(weights12*weights12.clamp_min(1e-30).log()).sum())
    out=dict(index=ix,label=spec['label'],q=q,record=ri+1,condition=condition,regime=regime,rank=rank,correct=tok.name(v),target=tok.name(w) if w is not None else None,prediction=tok.name(pred),correct_output=pred==v,target_output=pred==w,stop=pred==tok.id('|'),prediction_in_graph=pred in graph,prediction_has_PUSH=pred in args,target_in_graph=w in graph if w is not None else None,target_has_PUSH=w in args if w is not None else None,target_anywhere_in_prefix=w in past_nodes if w is not None else None,donor_index=donor['index'] if donor else None,donor_q=donor['q'] if donor else None,donor_offset=donor['offset'] if donor else None,receiver_offset=offset,donor_visited_length=donor['length'] if donor else None,receiver_visited_length=len(r['visited']),prob_correct=float(prob[v]),prob_target=float(prob[w]) if w is not None else None,L12_correct_mass=float(weights12[vp]),L12_PUSH_mass=float(weights12[pushkeys].sum()),L12_used_correct_mass=float(used[vp]),L12_entropy=entropy,L12_max_mass=float(top.values[0]),L10_delta_norm=float((new10-old).norm()) if new10 is not None else None,pre_L12_lens_prediction=tok.name(int(before.argmax())),pre_L12_lens_target=bool(w is not None and int(before.argmax())==w),pattern_supported=e['pattern_supported'],top_L12=[dict(position=int(k),token=tok.name(seq[k]),role=a.ROLES[int(roles[k])],weight=float(weights12[k])) for k in top.indices],L12_role_mass={role:float(weights12[[k for k in range(q+1) if a.ROLES[int(roles[k])]==role]].sum()) for role in a.ROLES})
    rows.append(out)
    if condition=='baseline':
     err=float((log-base[0,q]).abs().max());assert err<.005 and pred==v;checks.append(dict(index=ix,q=q,error=err))
    if regime=='outside_graph' and rank==0 and condition=='replace_1.0' and not any(c['index']==ix for c in fullchecks):
     def patch(m,args,out):
      z=out[0].clone();z[:,q:q+1]=new10.cuda();return z,out[1]
     h=gpu.blocks[9].attn.register_forward_hook(patch)
     with torch.inference_mode():ff,fw=gpu(torch.tensor(seq[:q+1],device='cuda')[None],return_attn=True)
     h.remove();err=float((ff[0,-1].cpu()-log).abs().max());masserr=abs(float(fw[11][0,0,-1,vp])-float(weights12[vp]));assert err<.005 and masserr<1e-4 and int(ff[0,-1].argmax())==pred;fullchecks.append(dict(index=ix,q=q,error=err,mass_error=masserr));del ff,fw
    for j in range(12):cache.k[j][:,:,q:q+1].copy_(savedk[j]);cache.v[j][:,:,q:q+1].copy_(savedv[j])
   run('baseline')
   for regime in ['same_target','pushed_wrong','unPUSHed_in_graph','outside_graph']:
    def eligible(z):
     if z['index']==ix:return False
     w=z['target']
     if regime=='same_target':return w==v
     if w in [v,seq[q],root]:return False
     if regime=='pushed_wrong':return w in args
     if regime=='unPUSHed_in_graph':return w in graph and w not in args
     return w not in graph
    pool=sorted([z for z in bank if eligible(z)],key=lambda z:(abs(z['offset']-offset),abs(z['length']-len(r['visited'])),abs(z['q']-q),z['index'],z['q']))
    donors=[];seen=set()
    for z in pool:
     if z['target'] not in seen:donors.append(z);seen.add(z['target'])
     if len(donors)>=(1 if regime=='same_target' else 3):break
    availability.append(dict(index=ix,q=q,regime=regime,donors=len(donors)))
    for rank,donor in enumerate(donors):
     if regime=='outside_graph':assert donor['target'] not in seq[:q+1] and donor['target'] not in graph
     change=donor['attention']-old;rand=torch.tensor(np.random.default_rng(ix*10000+q*10+rank).normal(size=old.shape),dtype=old.dtype);rand=rand/rand.norm()*change.norm()
     common=dict(donor=donor,regime=regime,rank=rank)
     for dose in [1.,2.]:
      run('replace_'+str(dose),new10=old+dose*change,**common);run('random_'+str(dose),new10=old+dose*rand,**common)
     run('replace_freeze_L12',new10=donor['attention'],freeze=True,**common)
     run('replace_zero_L12_attention',new10=donor['attention'],zeroatt=True,**common)
     run('replace_zero_L12_ffn',new10=donor['attention'],zeroffn=True,**common)
     run('replace_skip_L12',new10=donor['attention'],skip12=True,**common)
     run('replace_L10_residual',residual=donor['residual'],**common)
  save('results',rows);save('checks',checks);save('full_checks',fullchecks);save('availability',availability);print('receiver',ix,len(rows),flush=True)
 save('COMPLETE',dict(model='L12_s1',planned_queries=len(specs),receiver_positions=len(checks),conditions=len(rows),bank_positions=len(bank),sham_max_error=max(c['error'] for c in checks),full_checks=len(fullchecks),full_max_error=max(c['error'] for c in fullchecks)))
if __name__=='__main__':main()

