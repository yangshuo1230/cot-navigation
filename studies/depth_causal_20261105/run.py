"""Local route-value and component interventions on the matched depth cohort.
Only receiver q is changed; clean history and all future keys remain masked.
"""
import os,sys,json,gzip,hashlib,time
from pathlib import Path
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified');sys.path.insert(0,str(ROOT/'studies/dfs_attention_lifecycle_20261030'))
import analyze as a
os.environ['CUDA_VISIBLE_DEVICES']='0'
import torch,numpy as np
RUN_PREFIX='fresh.' if '--fresh-only' in sys.argv else ''
OUT=ROOT/'studies/depth_causal_20261105';PREV=ROOT/'studies/depth_attention_20261104'
def save(n,v):(OUT/(RUN_PREFIX+n+'.json')).write_text(json.dumps(v,ensure_ascii=False))

def route_keys(seq,P,recs,e,offset):
 q,ri=e['q'],e['ri'];r=recs[ri];p=e['phase'];rt=a.routes(seq,P,recs,e);out={}
 if p.startswith('stack_init') or p=='visited_init':out['prompt_source_register']=[P-1]
 if p=='stack_continue':
  if e['sub']=='POP':out['parent_first_visited']=rt.get('parent_matched_first_visited_carrier',[])
  else:out['previous_PUSH_argument']=rt.get('previous_push_argument',[])
 if p.startswith('stack') and p!='stack_init_ROOT':out['previous_semicolon']=rt.get('previous_semicolon',[])
 if p.startswith('visited'):
  out['history_stack_roots']=[rr['start'] for rr in recs[:ri]]
  out['successor_roots']=[rr['start'] for k,rr in enumerate(recs[:ri+1]) if k and recs[k-1]['action']=='PUSH' and recs[k-1]['visited'][-1]==seq[q]]
 if p.startswith('candidate'):
  if e['sub'] in ['fresh','root'] or p in ['candidate_init_fresh','candidate_init_root']:
   edge=np.asarray(seq[:P-4]).reshape(-1,3);out['current_outgoing_carriers']=[3*int(i)+2+offset for i in np.flatnonzero(edge[:,1]==r['stack'][-1])]
   out['previous_PUSH_argument']=rt.get('previous_push_argument',[])
  else:out['old_same_node_PUSH_pair']=rt.get('previous_same_current_PUSH_pair',[])
  out['visited_end_bar']=[r['b']]
 if p.startswith('action'):
  out['current_stack']=list(range(r['start'],r['a']));out['query_target']=[P-2];out['current_candidates']=list(range(r['b']+1,r['c']))
 if p=='push_argument':out['chosen_candidate']=rt.get('chosen_candidate',[]);out['candidate_end_bar']=[r['c']]
 return {k:[i for i in dict.fromkeys(v) if 0<=i<=q] for k,v in out.items()}

def main():
 OUT.mkdir(exist_ok=True);torch.set_num_threads(2);torch.cuda.set_device(0);bindings=json.loads((PREV/'models.json').read_text());plan=json.loads((PREV/'plan.json').read_text());selected=json.loads((PREV/'summary.json').read_text())['selected'];save('models',bindings);save('plan',dict(source_plan=plan,scope='18 test queries, 9 positive and 9 negative; local interventions, no new final-answer evaluation',device='GPU0 FP32 dense capture; CPU FP32 sparse causal suffix'))
 checks=[];availability=[];totals={};started=time.time()
 for binding in bindings:
  name=binding['name'];cp=Path(binding['checkpoint']);assert hashlib.sha256(cp.read_bytes()).hexdigest()==binding['sha256'];cfg=a.load_config([cp.parent.parent/'resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg);a.TOK=tok;model=a.build_model(cfg.model,len(tok),tok.pad).eval().cuda();model.requires_grad_(False);model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model']);depth=model.n_layers;store=a.ContextStore(ROOT/cfg.data.root);count=0;cpu_model=a.build_model(cfg.model,len(tok),tok.pad).eval();cpu_model.requires_grad_(False);cpu_model.load_state_dict({k:v.cpu() for k,v in model.state_dict().items()})
  offset=selected[name]['首次候选读边']['offset']
  with gzip.open(OUT/(RUN_PREFIX+name+'.results.jsonl.gz'),'wt') as f:
   for spec in [s for s in plan['queries'] if s['split']=='test']:
    ix=spec['index'];row=store.render(ix,'dfs_state',tok);seq=row.tokens[:-1];P=row.prompt_len;assert hashlib.sha256(np.asarray(seq,dtype=np.int64).tobytes()).hexdigest()==spec['sha256'];recs=a.parse(seq,P,tok);cap={};hooks=[];cache=model.new_cache(1,'cuda',torch.float32);cache.valid_length=len(seq)
    for l,block in enumerate(model.blocks):
     def before(m,args,l=l):cap[l,'input']=args[0].clone()
     hooks.append(block.register_forward_pre_hook(before))
     for kind,module in [('attention',block.attn),('ffn',block.ffn),('qkv',block.attn.qkv)]:
      def grab(m,args,out,l=l,kind=kind):cap[l,kind]=(out[0] if isinstance(out,tuple) else out).clone()
      hooks.append(module.register_forward_hook(grab))
    with torch.inference_mode():base,ws=model(torch.tensor(seq,device='cuda')[None],cache=cache,cache_mode='prefill',return_attn=True)
    for h in hooks:h.remove()
    events=[e for e in a.events(seq,P,recs) if not e['phase'].startswith(('answer','record_end','stack_init_ROOT'))];chosen=[]
    for phase in dict.fromkeys(e['phase'] for e in events):
     zz=[e for e in events if e['phase']==phase];chosen.append(zz[len(zz)//2])
    # Include the exact default action position of the existing explorer.
    qdefault=recs[len(recs)//2]['c']
    for e in events:
     if e['q']==qdefault and e not in chosen:chosen.append(e)
    cache.k=[z.cpu() for z in cache.k];cache.v=[z.cpu() for z in cache.v];cache.lengths=cache.lengths.cpu();cap={k:v.cpu() for k,v in cap.items()};base=base.cpu();weights={(l,e['q']):ws[l][0,0,e['q']].cpu() for l in range(depth) for e in chosen};del ws
    if RUN_PREFIX:chosen=[e for e in chosen if e['phase'] in ['candidate_init_fresh','candidate_init_root']]
    for ei,e in enumerate(chosen):
     if e['phase'].startswith('candidate_init_'):e=dict(e,sub=e['phase'].split('_')[-1])
     q=e['q'];cache.valid_length=q+1;original=base[0,q];prediction=int(original.argmax());keys=route_keys(seq,P,recs,e,offset);saved_k=[z[:,:,q:q+1].clone() for z in cache.k];saved_v=[z[:,:,q:q+1].clone() for z in cache.v];pos=torch.tensor([[q]]);baseprob=original.softmax(-1);target=seq[q+1];node=tok.node_lo<=target<tok.node_lo+tok.n_node_tokens;phase=e['phase']
     if phase.startswith('candidate'):
      r=recs[e['ri']];allowed=set(seq[q+1:r['c']]) if node else {target}
     else:allowed={target}
     original_legal=prediction in allowed
     # Natural opposite-boundary donors, matched on field and visible receiver token.
     field='stack' if phase.startswith('stack') else 'visited' if phase.startswith('visited') else 'candidate' if phase.startswith('candidate') else 'action' if phase.startswith('action') else None
     donors=[z for z in events if z['phase'].startswith(field) and seq[z['q']]==seq[q] and ((seq[z['q']+1]==tok.id('|'))!=(target==tok.id('|')))] if field and field!='action' else []
     donor=min(donors,key=lambda z:abs(z['q']-q)) if donors else None
     common=dict(model=name,index=ix,label=spec['label'],phase=phase,sub=e['sub'],record=e['ri']+1,q=q,input=tok.name(seq[q]),target=tok.name(target),allowed=[tok.name(t) for t in sorted(allowed)],baseline=tok.name(prediction),baseline_legal=original_legal,baseline_stop=prediction==tok.id('|'))
     def evaluate(l,kind,new,condition,route='',extra=None):
      block=cpu_model.blocks[l];x=cap[l,'input'][:,q:q+1]
      with torch.inference_mode():
       if kind=='attention':x=x+new;x=x+block.ffn(block.norm2(x))
       else:x=x+cap[l,'attention'][:,q:q+1]+new
       for j in range(l+1,depth):x,_=cpu_model.blocks[j](x,pos,cache=cache,cache_mode='decode',layer_idx=j,return_attn=True)
       log=cpu_model.lm_head(cpu_model.final_norm(x))[0,0]
      pred=int(log.argmax());prob=log.softmax(-1);result=dict(**common,layer=l+1,component=kind,condition=condition,route=route,prediction=tok.name(pred),legal=pred in allowed,changed=pred!=prediction,stop=pred==tok.id('|'),node=tok.node_lo<=pred<tok.node_lo+tok.n_node_tokens,stop_margin_change=float((log[tok.id('|')]-log[tok.node_lo:tok.node_lo+tok.n_node_tokens].max())-(original[tok.id('|')]-original[tok.node_lo:tok.node_lo+tok.n_node_tokens].max())),target_logp_change=float(log.log_softmax(-1)[target]-original.log_softmax(-1)[target]),delta_norm=float((new-cap[l,kind][:,q:q+1]).norm()),**(extra or {}));f.write(json.dumps(result)+'\n')
      nonlocal count
      count+=1
      if condition=='sham':
       err=float((log-original).abs().max());checks.append(dict(model=name,index=ix,q=q,layer=l+1,error=err,same_prediction=pred==prediction));assert err<.005
      # Restore the one modified cache position so later receivers never inherit it.
      for j in range(depth):cache.k[j][:,:,q:q+1].copy_(saved_k[j]);cache.v[j][:,:,q:q+1].copy_(saved_v[j])
      return log
     for l in range(depth):
      A=cap[l,'attention'][:,q:q+1];F=cap[l,'ffn'][:,q:q+1];rng=np.random.default_rng(20261105+ix*1000+q+l);rand=torch.tensor(rng.normal(size=A.shape),dtype=torch.float32);rand/=rand.norm()
      evaluate(l,'attention',A,'sham')
      for kind,old in [('attention',A),('ffn',F)]:
       evaluate(l,kind,old*0,'zero_component');evaluate(l,kind,old+rand*old.norm(),'component_norm_random')
       if donor is not None:
        new=cap[l,kind][:,donor['q']:donor['q']+1];extra=dict(donor_q=donor['q'],donor_target=tok.name(seq[donor['q']+1]),donor_baseline=tok.name(int(base[0,donor['q']].argmax())))
        evaluate(l,kind,new,'opposite_donor',extra=extra);evaluate(l,kind,old+rand*(new-old).norm(),'donor_norm_random',extra=extra)
      v=cap[l,'qkv'][0].reshape(len(seq),3,cfg.model.d_model)[:,2];z=weights[l,q];proj=cpu_model.blocks[l].attn.proj.weight
      for route,kk in keys.items():
       if not kk:
        if l==0:availability.append(dict(**common,route=route,available=False))
        continue
       with torch.inference_mode():contribution=torch.nn.functional.linear((z[kk,None]*v[kk]).sum(0),proj)[None,None]
       extra=dict(keys=kk,attention_mass=float(z[kk].sum()))
       evaluate(l,'attention',A-contribution,'zero_route',route,extra);evaluate(l,'attention',A+rand*contribution.norm(),'route_norm_random',route,extra)
       # Matched visible-symbol controls where possible; otherwise nearest positions.
       wrong=[]
       for k in kk:
        pool=[j for j in range(q+1) if j not in kk and j not in wrong and seq[j]==seq[k]]
        if not pool:pool=[j for j in range(q+1) if j not in kk and j not in wrong]
        if pool:wrong.append(min(pool,key=lambda j:abs(j-k)))
       if wrong:
        with torch.inference_mode():wc=torch.nn.functional.linear((z[wrong,None]*v[wrong]).sum(0),proj)[None,None];wc=wc*(contribution.norm()/wc.norm().clamp_min(1e-12))
        evaluate(l,'attention',A-wc,'route_norm_wrong_keys',route,dict(**extra,wrong_keys=wrong))
     # Independent full-prefix hook verification for one nontrivial receiver/query.
     if ei==0:
      l=depth//2;module=model.blocks[l].attn
      def patch(m,args,out):zz=out[0].clone();zz[:,q:q+1]=0;return zz,out[1]
      h=module.register_forward_hook(patch)
      with torch.inference_mode():full,_=model(torch.tensor(seq[:q+1],device='cuda')[None],return_attn=True)
      h.remove();cached=evaluate(l,'attention',cap[l,'attention'][:,q:q+1]*0,'full_check_zero');error=float((full[0,q].cpu()-cached).abs().max());assert error<.005;checks.append(dict(model=name,index=ix,full_check=True,error=error,same_prediction=int(full[0,q].argmax())==int(cached.argmax())))
    f.flush();print(json.dumps(dict(model=name,index=ix,conditions=count,elapsed=round(time.time()-started))),flush=True);del cap,cache,base,weights
   totals[name]=count;save('checks',checks);save('availability',availability);save('progress',totals)
  del model,cpu_model;torch.cuda.empty_cache()
 save('COMPLETE',dict(models=8,counts=totals,queries_per_model=18,full_check_and_sham_max_error=max(x['error'] for x in checks),sham_prediction_disagreements=sum(not x['same_prediction'] for x in checks if not x.get('full_check')),single_layer_single_receiver=True,past_cache_restored=True))
if __name__=='__main__':main()
