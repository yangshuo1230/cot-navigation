"""Frozen base6 features, independent val probes, native mixture interventions."""
import sys,os,json,gzip,hashlib
from pathlib import Path
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified');sys.path.insert(0,str(ROOT/'studies/dfs_attention_lifecycle_20261030'))
import analyze as a
os.environ['CUDA_VISIBLE_DEVICES']='0'
import torch,numpy as np
from cot_navigation.models.attention import apply_rope,math_attention
R=ROOT/'studies/base6_mixture_probe_20261105/controls';NAT=ROOT/'studies/base6_natural_errors_20261105'
STAGES=['x4','after_A5','x5','after_A6','x6','final_norm','A5']
def save(n,x):(R/(n+'.json')).write_text(json.dumps(x,ensure_ascii=False))
def main():
 R.mkdir(exist_ok=True);torch.set_num_threads(2);cfg=a.load_config([a.RUN/'resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg);a.TOK=tok;cp=a.RUN/'checkpoints/best.pt';sha=hashlib.sha256(cp.read_bytes()).hexdigest();assert sha==json.loads((NAT/'plan.json').read_text())['sha256'];model=a.build_model(cfg.model,len(tok),tok.pad).eval().cuda();model.requires_grad_(False);model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model']);cpu=a.build_model(cfg.model,len(tok),tok.pad).eval();cpu.requires_grad_(False);cpu.load_state_dict({k:v.cpu() for k,v in model.state_dict().items()});store=a.ContextStore(a.ROOT/'data/scale_v1'/a.SETS['n100'])
 jobs=[]
 for label in [0,1]:
  eligible=[]
  for ix in store.indices('val'):
   if int(store.arrays['label'][ix])!=label:continue
   row=store.render(int(ix),'dfs_state',tok)
   if len(row.tokens)-1<=4096:eligible.append((len(row.tokens),int(ix)))
  eligible.sort();n=min(64,len(eligible));indices=np.unique(np.linspace(0,len(eligible)-1,n,dtype=int))
  for j,k in enumerate(indices):length,ix=eligible[int(k)];jobs.append(dict(index=ix,label=label,split='dev' if j%4==1 else 'train',length=length-1))
 native=json.load(gzip.open(NAT/'events.json.gz','rt'));native_by={ix:[e for e in native if e['index']==ix and e['stage']=='candidates' and not e['legal']] for ix in {e['index'] for e in native}};rolls={c['index']:c for c in json.loads((a.OUT/'free_rollouts.json').read_text())}
 native_by={ix:rows for ix,rows in native_by.items() if rows};jobs=[]
 for ix,rows in native_by.items():jobs.append(dict(index=ix,label=rows[0]['label'],split='test',length=rows[-1]['p']+1))
 assert not {j['index'] for j in jobs if j['split']=='test'}&{j['index'] for j in jobs if j['split']!='test'}
 save('plan',dict(checkpoint=str(cp),sha256=sha,step=185000,jobs=jobs,stages=STAGES,selection='up to64 val queries per label by uniformly spaced complete reference length; every fourth dev; no native test used to tune probes',alphas=[1e-5,1e-4,1e-3,.01,.1],mixtures=['uniform','power2','power4','power8','hard','power8_norm','hard_norm','random_power8','random_hard_norm','weight_permutation'],node_lo=tok.node_lo,node_count=tok.n_node_tokens,context=4096,scope='node probes and local candidate predictions; no final-answer evaluation'))
 CX=[];CM=[];QX=[];QM=[];test_vectors=[];test_single=[];test_weights=[];interventions=[];checks=[]
 for job in jobs:
  ix=job['index'];row=store.render(ix,'dfs_state',tok);P=row.prompt_len
  if job['split']=='test':
   es=native_by[ix];end=max(e['p'] for e in es)+1;seq=rolls[ix]['tokens'][:end];positions=[e['q'] for e in es]
  else:
   seq=row.tokens[:-1];recs=a.parse(seq,P,tok);es=[]
   for ri,r in enumerate(recs):
    for q in range(r['b'],r['c']):es.append(dict(q=q,p=q+1,expected=seq[q+1:r['c']] or [tok.id('|')],actual=seq[q+1],legal=True,cur=r['stack'][-1],phase='candidate_end' if q==r['c']-1 else 'candidate_node',visited_size=len(r['visited']),depth=len(r['stack'])))
   chosen=np.unique(np.linspace(0,len(es)-1,min(128,len(es)),dtype=int));es=[es[int(j)] for j in chosen];positions=[e['q'] for e in es]
  cap={};hooks=[]
  for key,module in [('x4',model.blocks[3]),('x5',model.blocks[4]),('x6',model.blocks[5]),('A5',model.blocks[4].attn),('A6',model.blocks[5].attn),('qkv5',model.blocks[4].attn.qkv)]:
   def grab(m,args,out,key=key):cap[key]=(out[0] if isinstance(out,tuple) else out).clone()
   hooks.append(module.register_forward_hook(grab))
  cache=model.new_cache(1,'cuda',torch.float32) if job['split']=='test' else None
  if cache:cache.valid_length=len(seq)
  with torch.inference_mode():log=model(torch.tensor(seq,device='cuda')[None],cache=cache,cache_mode='prefill' if cache else None)
  for h in hooks:h.remove()
  edge=np.array(seq[:P-4]).reshape(-1,3);carriers=np.arange(len(edge))*3+5;assert carriers.max()<P;v=cap['qkv5'][0].reshape(len(seq),3,cfg.model.d_model)[:,2]
  with torch.inference_mode():messages=model.blocks[4].attn.proj(v).cpu().numpy()
  for i,k in enumerate(carriers):CX.append(messages[k]);CM.append(dict(**job,edge=int(i),carrier=int(k),destination=int(edge[i,2])-tok.node_lo,boundary=bool(k>=P-4)))
  with torch.inference_mode():
   xx=torch.stack([cap['x4'][0,positions],(cap['x4']+cap['A5'])[0,positions],cap['x5'][0,positions],(cap['x5']+cap['A6'])[0,positions],cap['x6'][0,positions],model.final_norm(cap['x6'])[0,positions],cap['A5'][0,positions]],dim=1).cpu().numpy()
  if cache:
   cache.k=[x.cpu() for x in cache.k];cache.v=[x.cpu() for x in cache.v];cache.lengths=cache.lengths.cpu();c5={k:cap[k][0,positions].cpu().clone() for k in ['x4','x5','A5','A6','x6']};qkv=cap['qkv5'][0].reshape(len(seq),3,1,cfg.model.d_model);pp=torch.arange(len(seq),device='cuda')[None];qrot=apply_rope(qkv[:,0].transpose(0,1)[None],pp,model.blocks[4].attn.rope_base);krot=apply_rope(qkv[:,1].transpose(0,1)[None],pp,model.blocks[4].attn.rope_base);keep=torch.arange(len(seq),device='cuda')[None,None,None,:]<=torch.tensor(positions,device='cuda')[None,None,:,None]
   with torch.inference_mode():_,ww=math_attention(qrot[:,:,positions],krot,qkv[:,2].transpose(0,1)[None],keep,True)
   W=ww[0,0].cpu().numpy();base=log[0,positions].cpu();del qrot,krot,ww
  for si,e in enumerate(es):
   q=e['q'];allowed=[t-tok.node_lo for t in e['expected'] if tok.node_lo<=t<tok.node_lo+tok.n_node_tokens];gold=256 if seq[q+1]==tok.id('|') else seq[q+1]-tok.node_lo;graph=[int(t)-tok.node_lo for t in store.node_vocab_ids(ix,tok)];meta=dict(**job,q=q,remaining=allowed,graph=graph,next=gold,native_actual=e['actual']-tok.node_lo if e['actual']>=tok.node_lo else 256,phase=e['phase'],depth=e['depth'],visited_size=e['visited_size'],is_error=not e['legal'])
   qi=len(QM);QM.append(meta);QX.append(xx[si])
   if not cache:continue
   ii=np.flatnonzero(edge[:,1]==e['cur']);kk=carriers[ii];nodes=(edge[ii,2]-tok.node_lo).astype(int).tolist();a0=W[si,kk].astype(float);mass=float(a0.sum());w=a0/mass if mass>1e-30 else a0;ms=messages[kk].astype(float);original=(a0[:,None]*ms).sum(0);A=c5['A5'][si].numpy().astype(float);recon=W[si].astype(float)@messages.astype(float);assert np.max(np.abs(recon-A))<.005
   variants={'actual_mean':w@ms if len(ii) else np.zeros(128),'actual_sum':original,'total_A5':A};weights={}
   if len(ii):
    for name,power in [('uniform',0),('power2',2),('power4',4),('power8',8),('hard',np.inf)]:
     z=np.ones(len(ii))/len(ii) if power==0 else np.eye(len(ii))[int(w.argmax())] if not np.isfinite(power) else w**power/np.maximum((w**power).sum(),1e-30);weights[name]=z;variants[name]=z@ms
   else:
    for name in ['uniform','power2','power4','power8','hard']:weights[name]=np.zeros(0);variants[name]=np.zeros(128)
   test_vectors.append(np.stack([variants[k] for k in ['actual_mean','actual_sum','total_A5','uniform','power2','power4','power8','hard']]));test_single.append(ms);test_weights.append(w);meta.update(test_row=len(test_vectors)-1,contributing_nodes=nodes,attention_mass=mass,cur=int(e['cur'])-tok.node_lo,applicable=len(ii)>=2 and mass>1e-5,native_forward_match=int(base[si].argmax())==e['actual'])
   qpos=torch.tensor([[q]]);cache.valid_length=q+1;savek=cache.k[5][:,:,q:q+1].clone();savev=cache.v[5][:,:,q:q+1].clone();rng=np.random.default_rng(20261105+ix+q);random=rng.normal(size=128);random/=np.linalg.norm(random)
   deltas={k:mass*(variants[k]-variants['actual_mean']) for k in ['uniform','power2','power4','power8','hard']}
   for k in ['power8','hard']:
    new=mass*variants[k];new*=np.linalg.norm(original)/max(np.linalg.norm(new),1e-30);deltas[k+'_norm']=new-original
   deltas['random_power8']=random*np.linalg.norm(deltas['power8']);deltas['random_hard_norm']=random*np.linalg.norm(deltas['hard_norm']);perm=rng.permutation(len(ii));deltas['weight_permutation']=mass*(w[perm]@ms-variants['actual_mean']) if len(ii) else np.zeros(128);deltas['sham']=np.zeros(128)
   for rep in range(20):
    rd=rng.normal(size=128);rd/=np.linalg.norm(rd);deltas['random_hard_norm_'+str(rep)]=rd*np.linalg.norm(deltas['hard_norm']);deltas['random_power8_'+str(rep)]=rd*np.linalg.norm(deltas['power8']);perm=rng.permutation(len(ii));deltas['permutation_'+str(rep)]=mass*(w[perm]@ms-variants['actual_mean'])
   for condition,delta in deltas.items():
    newA=torch.tensor(A+delta,dtype=torch.float32)[None,None]
    with torch.inference_mode():
     x=c5['x4'][si][None,None]+newA;x=x+cpu.blocks[4].ffn(cpu.blocks[4].norm2(x));x,_=cpu.blocks[5](x,qpos,cache=cache,cache_mode='decode',layer_idx=5,return_attn=True);predlog=cpu.lm_head(cpu.final_norm(x))[0,0]
    pred=int(predlog.argmax());ok=pred in e['expected'];interventions.append(dict(query_row=qi,index=ix,q=q,label=job['label'],condition=condition,is_error=meta['is_error'],remaining=len(allowed),degree=len(ii),applicable=meta['applicable'],prediction=pred-tok.node_lo if tok.node_lo<=pred<tok.node_lo+256 else 256 if pred==tok.id('|') else -1,raw_prediction=pred,legal=ok,native_baseline_legal=e['legal'],delta_norm=float(np.linalg.norm(delta)),relative_A5_norm=float(np.linalg.norm(delta)/max(np.linalg.norm(A),1e-30)),top_edge_remaining=bool(nodes and nodes[int(w.argmax())] in allowed)))
    if condition=='sham':
     error=float((predlog-base[si]).abs().max());checks.append(dict(index=ix,q=q,kind='sham',error=error,same_token=pred==e['actual']));assert error<.005
    if condition=='power8' and meta['is_error']:
     def patch(m,args,out):z=out[0].clone();z[:,q:q+1]=newA.cuda();return z,out[1]
     h=model.blocks[4].attn.register_forward_hook(patch)
     with torch.inference_mode():full=model(torch.tensor(seq[:q+1],device='cuda')[None])[0,q].cpu()
     h.remove();error=float((full-predlog).abs().max());assert error<.005;checks.append(dict(index=ix,q=q,kind='full_hook',error=error,same_token=int(full.argmax())==pred))
    cache.k[5][:,:,q:q+1].copy_(savek);cache.v[5][:,:,q:q+1].copy_(savev)
  print(json.dumps(dict(index=ix,split=job['split'],carrier_rows=len(CM),query_rows=len(QM))),flush=True)
  del cap,log
 np.savez_compressed(R/'features.npz',carrier=np.asarray(CX,dtype=np.float32),query=np.asarray(QX,dtype=np.float32),mixtures=np.asarray(test_vectors,dtype=np.float32))
 np.savez_compressed(R/'mixture_sources.npz',**{str(i):x.astype(np.float32) for i,x in enumerate(test_single)},**{'weights_'+str(i):x.astype(np.float32) for i,x in enumerate(test_weights)})
 save('carrier_metadata',CM);save('query_metadata',QM);save('interventions',interventions);save('checks',checks);save('COMPLETE',dict(queries=len(jobs),validation_queries=sum(j['split']!='test' for j in jobs),native_queries=12,carrier_rows=len(CM),query_rows=len(QM),causal_conditions=len(interventions),native_first_errors=10,max_check_error=max(c['error'] for c in checks),all_shams_match=all(c['same_token'] for c in checks),original_transformer_frozen=True))
if __name__=='__main__':main()
