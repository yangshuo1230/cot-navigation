"""Fixed-weight, true-score/norm preserving interventions and physical edge mixing.

Exploratory causal follow-up on the frozen native panel; no probe retraining.
"""
import os,sys,json,gzip,hashlib,itertools
from pathlib import Path
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified')
sys.path.insert(0,str(ROOT/'studies/dfs_attention_lifecycle_20261030'))
import analyze as a
os.environ['CUDA_VISIBLE_DEVICES']='0'
import numpy as np,torch
BASE=ROOT/'studies/base6_mixture_probe_20261105';OUT=BASE/'causal_followup'
def read(path):return json.loads(path.read_text())
def save(name,obj):(OUT/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False))
def main():
 OUT.mkdir(exist_ok=True);torch.set_num_threads(2);cfg=a.load_config([a.RUN/'resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg);cp=a.RUN/'checkpoints/best.pt';sha=hashlib.sha256(cp.read_bytes()).hexdigest();assert sha==read(BASE/'plan.json')['sha256'];model=a.build_model(cfg.model,len(tok),tok.pad).eval().cuda();model.requires_grad_(False);model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model']);cpu=a.build_model(cfg.model,len(tok),tok.pad).eval();cpu.requires_grad_(False);cpu.load_state_dict({k:v.cpu() for k,v in model.state_dict().items()});coef=np.load(BASE/'probe_parameters.npz')['cross_entropy_coef'].astype(float);F=np.load(BASE/'features.npz');sources=np.load(BASE/'mixture_sources.npz');qm=read(BASE/'query_metadata.json');selected=[(i,m) for i,m in enumerate(qm) if m['split']=='test' and m['remaining'] and m['applicable']];rolls={r['index']:r for r in read(a.OUT/'free_rollouts.json')};population=[dict(index=m['index'],q=m['q'],label=m['label'],is_error=m['is_error']) for _,m in selected]
 save('plan',dict(sha256=sha,probe='frozen independent-validation cross-entropy zero-bias probe, no retraining',population=population,selection='all native candidate node predictions with outgoing degree >=2 and outgoing route mass>1e-5; 10 first errors +109 normal positions',direction='freeze L5 QK weights; rotate outgoing projected value sum within nullspace of all true outgoing-node probe columns, preserving their scores AND outgoing contribution norm',error_target='native first wrong token; four exact-probe-match errors are primary specificity subset',normal_target='highest probe-scoring non-outgoing node, chosen without model output',dose=[.5,1,2,4],random_controls='20 nullspace geodesic directions with same edit norm, doses1/4',false_class_controls='20 unrelated false-node directions with same edit norm, doses1/4, first errors only',physical_mix='all outgoing vertices and all unordered pairs at t=0,.05,...,1; original group mass and optional group vector norm preserved',scope='local next-token behavior, not final reachability answers'))
 rows=[];checks=[];single=[];pair=[];geometry=[];direction_vertices=[];subsets=[];ramps=[]
 for ix in sorted({m['index'] for _,m in selected}):
  jobs=[(i,m) for i,m in selected if m['index']==ix];end=max(m['q'] for _,m in jobs)+1;seq=rolls[ix]['tokens'][:end];cap={};hooks=[]
  for key,module in [('x4',model.blocks[3]),('A5',model.blocks[4].attn)]:
   def grab(mod,args,out,key=key):cap[key]=out[0].detach().cpu()
   hooks.append(module.register_forward_hook(grab))
  cache=model.new_cache(1,'cuda',torch.float32);cache.valid_length=len(seq)
  with torch.inference_mode():base=model(torch.tensor(seq,device='cuda')[None],cache=cache,cache_mode='prefill').cpu()
  for h in hooks:h.remove()
  cache.k=[v.cpu() for v in cache.k];cache.v=[v.cpu() for v in cache.v];cache.lengths=cache.lengths.cpu()
  for qi,m in jobs:
   q=m['q'];i=m['test_row'];ms=sources[str(i)].astype(float);w=sources['weights_'+str(i)].astype(float);mu=w@ms;mass=m['attention_mass'];original=mass*mu;A=cap['A5'][0,q].numpy().astype(float);x4=cap['x4'][0,q][None,None];assert np.max(abs(A-F['query'][qi,6]))<.005;nodes=m['contributing_nodes'];allowed=m['remaining'];target=m['native_actual'] if m['is_error'] else int(max((v for v in range(256) if v not in nodes),key=lambda v:(mu@coef)[v]));s=mu@coef;T=coef[:,nodes];U=np.linalg.svd(T,full_matrices=False)[0];P=np.eye(128)-U@U.T;u=P@mu;fixed=mu-u;r=float(np.linalg.norm(u));unit=u/r;dd=P@coef[:,target];e=dd/np.linalg.norm(dd);ax=float(u@e);ort=u-ax*e;b=float(np.linalg.norm(ort));assert b>1e-10;besttrue=float(max(s[nodes]));gap=max(float(s[target]-besttrue),0)+1 if m['is_error'] else abs(float(s[target]-besttrue))+1;cache.valid_length=q+1;oldk=cache.k[5][:,:,q:q+1].clone();oldv=cache.v[5][:,:,q:q+1].clone();pos=torch.tensor([[q]]);rng=np.random.default_rng(20261105+ix*10000+q)
   def evaluate(newmu,kind,**extra):
    delta=newmu-mu;newA=torch.tensor(A+mass*delta,dtype=torch.float32)[None,None]
    with torch.inference_mode():
     x=x4+newA;x=x+cpu.blocks[4].ffn(cpu.blocks[4].norm2(x));x,_=cpu.blocks[5](x,pos,cache=cache,cache_mode='decode',layer_idx=5,return_attn=True);lg=cpu.lm_head(cpu.final_norm(x))[0,0]
    cache.k[5][:,:,q:q+1].copy_(oldk);cache.v[5][:,:,q:q+1].copy_(oldv);pred=int(lg.argmax());p=pred-tok.node_lo if tok.node_lo<=pred<tok.node_lo+256 else 256 if pred==tok.id('|') else -1;ps=newmu@coef;sourcepred=((ms+delta)@coef).argmax(1);ret=dict(index=ix,q=q,label=m['label'],is_error=m['is_error'],target=target,baseline_probe=int(s.argmax()),probe_match_native=bool(m['is_error'] and s.argmax()==m['native_actual']),kind=kind,prediction=p,legal=p in allowed,target_output=p==target,probe_prediction=int(ps.argmax()),probe_target_margin=float(ps[target]-max(ps[nodes])),target_logit=float(lg[target+tok.node_lo]),best_legal_logit=float(lg[torch.tensor(allowed)+tok.node_lo].max()),model_target_margin=float(lg[target+tok.node_lo]-lg[torch.tensor(allowed)+tok.node_lo].max()),delta_norm=float(np.linalg.norm(mass*delta)),relative_route_delta=float(np.linalg.norm(delta)/np.linalg.norm(mu)),route_norm_error=float(abs(np.linalg.norm(newmu)-np.linalg.norm(mu))/np.linalg.norm(mu)),true_score_error=float(np.max(abs(ps[nodes]-s[nodes]))),single_probe_intact=bool(np.all(sourcepred==nodes)),**extra)
    if kind=='sham':
     err=float((lg-base[0,q]).abs().max());checks.append(dict(index=ix,q=q,kind='sham',max_error=err,same_token=p==m['native_actual']));assert err<.005 and p==m['native_actual']
    return ret,newA,lg
   rr,_,_=evaluate(mu,'sham');rows.append(rr)
   directions={}
   for dose in [.5,1,2,4]:
    newax=float(np.clip(ax+(-1 if m['is_error'] else 1)*dose*gap/np.linalg.norm(dd),-r+1e-10,r-1e-10));newmu=fixed+newax*e+np.sqrt(max(r*r-newax*newax,0))*ort/b;rr,newA,lg=evaluate(newmu,'suppress_wrong' if m['is_error'] else 'inject_wrong',dose=dose,geometric_saturation=bool(abs(newax)>r-1e-8));assert rr['true_score_error']<1e-7 and rr['route_norm_error']<1e-10;rows.append(rr);directions[dose]=newmu
    if dose==1 and m['is_error']:
     def patch(mod,args,out):z=out[0].clone();z[:,q:q+1]=newA.cuda();return z,out[1]
     h=model.blocks[4].attn.register_forward_hook(patch)
     with torch.inference_mode():full=model(torch.tensor(seq[:q+1],device='cuda')[None])[0,q].cpu()
     h.remove();err=float((full-lg).abs().max());checks.append(dict(index=ix,q=q,kind='full_hook',max_error=err,same_token=int(full.argmax())==int(lg.argmax())));assert err<.005
   for dose in [1,4]:
    dist=np.linalg.norm(directions[dose]-mu);cos=float(np.clip(1-dist*dist/(2*r*r),-1,1));sin=np.sqrt(max(1-cos*cos,0))
    for rep in range(20):
     z=P@rng.normal(size=128);z-=unit*(z@unit);z/=np.linalg.norm(z);newmu=fixed+cos*u+sin*r*z;rr,_,_=evaluate(newmu,'random_direction',dose=dose,repeat=rep);rows.append(rr);assert rr['true_score_error']<1e-7 and rr['route_norm_error']<1e-10
     if m['is_error']:
      false=int(rng.choice([v for v in range(256) if v not in nodes and v!=target]));z=-P@coef[:,false];z-=unit*(z@unit);z/=np.linalg.norm(z);rr,_,_=evaluate(fixed+cos*u+sin*r*z,'unrelated_false_direction',dose=dose,repeat=rep,false_target=false);rows.append(rr)
   for j in range(len(nodes)):
    for when,ddelta in [('before',np.zeros(128)),('after',directions[1]-mu)]:
     rr,_,_=evaluate(ms[j]+ddelta,'direction_vertex',when=when,edge=j,source_node=nodes[j]);direction_vertices.append(rr)
   geometry.append(dict(index=ix,q=q,is_error=m['is_error'],label=m['label'],nodes=nodes,remaining=allowed,weights=w.tolist(),target=target,probe_match_native=bool(s.argmax()==target),nullspace_rank=128-len(nodes),wrong_direction_preserved_fraction=float(np.linalg.norm(dd)/np.linalg.norm(coef[:,target])),original_probe=int(s.argmax())))
   if m['is_error']:
    vertices={}
    for j in range(len(nodes)):
     rr,_,_=evaluate(ms[j],'vertex',edge=j,source_node=nodes[j],norm_preserved=False);vertices[j]=rr['prediction'];single.append(rr)
     vv=ms[j]*np.linalg.norm(mu)/np.linalg.norm(ms[j]);rr,_,_=evaluate(vv,'vertex',edge=j,source_node=nodes[j],norm_preserved=True);single.append(rr)
    for j,k in itertools.combinations(range(len(nodes)),2):
     for t in np.linspace(0,1,21):
      vv=t*ms[j]+(1-t)*ms[k]
      for norm in [False,True]:
       newmu=vv*np.linalg.norm(mu)/np.linalg.norm(vv) if norm else vv;rr,_,_=evaluate(newmu,'pair',a=j,b=k,node_a=nodes[j],node_b=nodes[k],t=float(t),norm_preserved=norm,model_nonoutgoing=False,both_raw_vertices_identity=bool(vertices[j]==nodes[j] and vertices[k]==nodes[k]));rr['model_nonoutgoing']=rr['prediction'] not in nodes;rr['probe_nonoutgoing']=rr['probe_prediction'] not in nodes;pair.append(rr)
    for size in range(1,len(nodes)+1):
     for subset in itertools.combinations(range(len(nodes)),size):
      ii=list(subset);z=w[ii]/sum(w[ii]);vv=z@ms[ii]
      for norm in [False,True]:
       newmu=vv*np.linalg.norm(mu)/np.linalg.norm(vv) if norm else vv;rr,_,_=evaluate(newmu,'subset',edges=ii,size=size,degree=len(nodes),norm_preserved=norm);rr['model_nonoutgoing']=rr['prediction'] not in nodes;subsets.append(rr)
    for j in range(len(nodes)):
     for t in np.linspace(0,1,21):
      vv=(1-t)*mu+t*ms[j]
      for norm in [False,True]:
       newmu=vv*np.linalg.norm(mu)/np.linalg.norm(vv) if norm else vv;rr,_,_=evaluate(newmu,'full_to_vertex',edge=j,source_node=nodes[j],t=float(t),norm_preserved=norm);rr['model_nonoutgoing']=rr['prediction'] not in nodes;ramps.append(rr)
   print(json.dumps(dict(index=ix,q=q,is_error=m['is_error'],directions=len(rows),pair_rows=len(pair))),flush=True)
  del cap,cache,base
 save('directions',rows);save('vertices',single);save('pairs',pair);save('geometry',geometry);save('checks',checks);save('direction_vertices',direction_vertices);save('subsets',subsets);save('ramps',ramps);save('COMPLETE',dict(receivers=len(selected),first_errors=sum(m['is_error'] for _,m in selected),direction_rows=len(rows),vertex_rows=len(single),pair_rows=len(pair),direction_vertex_rows=len(direction_vertices),subset_rows=len(subsets),ramp_rows=len(ramps),all_checks_pass=all(c['same_token'] for c in checks),max_check_error=max(c['max_error'] for c in checks),scope='no final-answer evaluation'))
if __name__=='__main__':main()
