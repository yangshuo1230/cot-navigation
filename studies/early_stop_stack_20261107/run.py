"""Natural first-error attention gallery and local component/route interventions."""
import os,sys,json,gzip,hashlib
from pathlib import Path
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified')
sys.path.insert(0,str(ROOT/'studies/base6_natural_errors_20261105'))
import analyze_native as native
a=native.a
os.environ['CUDA_VISIBLE_DEVICES']='0'
import torch,numpy as np
R=ROOT/'studies/early_stop_stack_20261107'
def save(name,x):(R/(name+'.json')).write_text(json.dumps(x,ensure_ascii=False))
def small(e):return {k:e[k] for k in ['q','p','record','phase','sub','stage','field_progress','remaining','depth','visited_size','cur','expected','actual','legal']}
def routes(e,seq,P):
 q=e['q'];r=e['current'];hist=e['history'];edge=np.asarray(seq[:P-4]).reshape(-1,3);kk=np.flatnonzero(edge[:,1]==e['cur']);remaining=set(e['expected']);prior=hist[-1] if hist else None;priorpush=prior and prior['action']=='PUSH';target=next(iter(remaining)) if len(remaining)==1 else None;same=[h for h in hist if h['stack'][-1]==e['cur'] and h['action']=='PUSH']
 rt=dict(graph_outgoing_shift2=[3*int(k)+4 for k in kk],graph_remaining_shift2=[3*int(k)+4 for k in kk if int(edge[k,2]) in remaining],visited_end_bar=[r['b']],current_visited=list(range(r['a']+1,r['b'])),current_field_prefix=list(range(r['start'] if e['stage']=='stack' else r['b']+1,q+1)),history_same_node_PUSH=[h['c']+1 for h in same],history_same_node_candidates=[p for h in same for p in range(h['b']+1,h['c'])],previous_stack=list(range(prior['start'],prior['a'])) if prior else [],previous_PUSH_argument=[prior['c']+2] if priorpush else [],previous_semicolon=[prior['end']-1] if prior else [],correct_node_occurrences=[p for p in range(q+1) if seq[p] in remaining],wrong_node_occurrences=[p for p in range(q+1) if seq[p]==e['actual']] if e['actual']!=4 else [],parent_first_visited=[h['a']+1 for h in hist if len(h['stack'])>=2 and h['stack'][-2]==target],history_roots=[h['start'] for h in hist])
 return {name:[k for k in dict.fromkeys(keys) if 0<=k<=q] for name,keys in rt.items()}
def main():
 torch.set_num_threads(2);plan=json.loads((R/'plan.json').read_text());binding=next(x for x in json.loads((ROOT/'studies/depth_attention_20261104/models.json').read_text()) if x['name']==plan['model']);cp=Path(binding['checkpoint']);assert hashlib.sha256(cp.read_bytes()).hexdigest()==binding['sha256'];cfg=a.load_config([cp.parent.parent/'resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg);a.TOK=tok;store=a.ContextStore(ROOT/cfg.data.root)
 path=cp.parents[1]/'eval/predictions_test_last.jsonl';cached={c['query_id']:c for c in map(json.loads,path.read_text().splitlines())};assert len(cached)==512
 def environment(ix):
  nn=store.node_vocab_ids(ix,tok);adj={nn[u]:[nn[v] for v in vs] for u,vs in enumerate(store.adj(ix))};c=cached[ix];P=len(c['prompt_tokens']);seq=c['prompt_tokens']+c['trace_tokens'];o=native.oracle(seq,P,adj,seq[P-3],seq[P-2],tok);return nn,adj,P,seq,o
 errors={};best={};samebest={};donorbest={}
 for case in plan['cases']:
  ix=case['index'];nn,adj,P,seq,o=environment(ix);e=o['first_error'];assert e['q']==case['first_error']['q'] and e['actual']==case['first_error']['actual'] and e['actual']!=tok.id('<STOP>');errors[ix]=e
 error_inputs={ix:(cached[ix]['prompt_tokens']+cached[ix]['trace_tokens'])[e['q']] for ix,e in errors.items()}
 # Normal events only before their own first error. Matching never uses attention.
 for ix,c in cached.items():
  nn,adj,P,seq,o=environment(ix)
  for z in o['events']:
   if not z['legal'] or z['q']>1800 or z['stage'] not in ['stack','candidates']:continue
   if z['stage']=='candidates' and z['remaining']==0:continue
   for case in plan['cases']:
    ex=case['index'];e=errors[ex]
    if z['stage']!=e['stage'] or z['q']==e['q'] and ix==ex:continue
    if ix==ex and z['q']>=e['q']:continue
    fields=(z['phase']!=e['phase'],z['sub']!=e['sub'],z['remaining']!=e['remaining'],z['field_progress']!=e['field_progress'],abs(z['depth']-e['depth']),seq[z['q']]!=error_inputs[ex],abs(z['visited_size']-e['visited_size']),abs(z['q']-e['q']))
    score=(c['label']!=case['label'],)+fields+(ix,z['q'])
    item=dict(index=ix,label=c['label'],event=small(z),score=score)
    if ex not in best or score<best[ex]['score']:best[ex]=item
    if ix==ex and (ex not in samebest or fields<samebest[ex]['score']):samebest[ex]=dict(item,score=fields)
    # Strong semantic donor: same query, same visible input, expected receiver node.
    if ix==ex and seq[z['q']]==error_inputs[ex] and z['actual'] in e['expected'] and z['phase']==e['phase'] and z['sub']==e['sub']:
     if ex not in donorbest or fields<donorbest[ex]['score']:donorbest[ex]=dict(item,score=fields)
  del o
 selection=[];receivers={};maxq={}
 for case in plan['cases']:
  ix=case['index'];case=dict(case);case['controls']=[]
  for kind,pool in [('matched',best),('same_query',samebest),('semantic_donor',donorbest)]:
   if ix not in pool:continue
   item=pool[ix];z=item['event'];control=dict(kind=kind,index=item['index'],label=item['label'],**z);control['matching']={k:z[k]==errors[ix][k] for k in ['phase','sub','remaining','field_progress','depth']};case['controls'].append(control)
  selection.append(case)
  for ix0,q,mode in [(ix,errors[ix]['q'],'error')]+[(c['index'],c['q'],'control') for c in case['controls']]:
   receivers[ix0,q]=mode if (ix0,q) not in receivers else receivers[ix0,q];maxq[ix0]=max(q,maxq.get(ix0,0))
 save('selection',dict(binding=binding,cases=selection,scope='representative native first errors, not final-answer evaluation',controls_are_offline_independent_prefixes=True))
 gpu=a.build_model(cfg.model,len(tok),tok.pad).eval().cuda();gpu.requires_grad_(False);gpu.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model']);cpu=a.build_model(cfg.model,len(tok),tok.pad).eval();cpu.requires_grad_(False);cpu.load_state_dict({k:v.cpu() for k,v in gpu.state_dict().items()});diagnostics=[];results=[];checks=[];fullchecks=[];frames=[]
 for ix,endq in maxq.items():
  nn,adj,P,full,o=environment(ix);seq=full[:endq+2];oo=native.oracle(seq,P,adj,seq[P-3],seq[P-2],tok);events={e['q']:e for e in o['events']};names={v:f'N{i+1:02d}' for i,v in enumerate(nn)};name=lambda v:names.get(v,tok.name(v).strip('<>'));cap={};hooks=[]
  for l,b in enumerate(gpu.blocks):
   def pre(m,args,l=l):cap[l,'input']=args[0].clone()
   hooks.append(b.register_forward_pre_hook(pre))
   for k,m in [('attention',b.attn),('ffn',b.ffn),('qkv',b.attn.qkv)]:
    def grab(m,args,out,l=l,k=k):cap[l,k]=(out[0] if isinstance(out,tuple) else out).clone()
    hooks.append(m.register_forward_hook(grab))
  cache=gpu.new_cache(1,'cuda',torch.float32);cache.valid_length=len(seq)
  with torch.inference_mode():base,ws=gpu(torch.tensor(seq,device='cuda')[None],cache=cache,cache_mode='prefill',return_attn=True)
  for h in hooks:h.remove()
  base=base.cpu();W=np.stack([w[0,0].cpu().numpy() for w in ws]);del ws;cap={k:v.cpu() for k,v in cap.items()};cache.k=[x.cpu() for x in cache.k];cache.v=[x.cpu() for x in cache.v];cache.lengths=cache.lengths.cpu()
  # Full FP32 matrices for the existing explorer, including the first-error output.
  raw=W.astype('<f4').tobytes();file=f'L12_s1_{ix}';(R/'explorer'/(file+'.attention.f32.gz')).write_bytes(gzip.compress(raw,compresslevel=3));recs=[]
  for ri,r in enumerate(oo['records']+([oo['current']] if oo['current'] else [])):
   recs.append(dict(record=ri+1,start=r['start'],end=r.get('end',len(seq)),a=r['a'],b=r['b'],c=r['c'],stack=[name(t) for t in seq[r['start']:min(r['a'],len(seq))]],visited=[name(t) for t in seq[r['a']+1:min(r['b'],len(seq))]],candidates=[name(t) for t in seq[r['b']+1:min(r['c'],len(seq))]],action=r.get('action') or '未完成／首错',argument=name(r['argument']) if r.get('argument') is not None else None))
  default=errors[ix]['q'] if ix in errors else endq;inv={v:i for i,v in enumerate(nn)};summary=dict(index=ix,label=cached[ix]['label'],records=len(recs),tokens=len(seq),max_depth=max(e['depth'] for e in oo['events']),pushes=sum(r['action']=='PUSH' for r in recs),pops=sum(r['action']=='POP' for r in recs),visited=max(e['visited_size'] for e in oo['events']),first_error_q=errors[ix]['q'] if ix in errors else None)
  export=dict(labels=[name(t) for t in seq],raw_ids=seq,info=oo['info'],prompt_len=P,records=recs,graph=dict(labels=[names[v] for v in nn],edges=[[inv[seq[p+1]],inv[seq[p+2]]] for p in range(0,P-4,3)]),source=name(seq[P-3]),target=name(seq[P-2]),default_position=default,summary=summary,attention_shape=list(W.shape),attention_sha256=hashlib.sha256(raw).hexdigest(),checkpoint=str(cp),model='L12_s1',native_first_error=ix in errors)
  (R/'explorer'/(file+'.json')).write_text(json.dumps(export,ensure_ascii=False));frames.append(dict(index=ix,file=file,default_position=default,shape=list(W.shape),native_first_error=ix in errors));del raw
  for (rix,q),mode in receivers.items():
   if rix!=ix:continue
   e=events[q];rt=routes(e,seq,P);allowed=set(e['expected']);prediction=int(base[0,q].argmax());cache.valid_length=q+1;pos=torch.tensor([[q]]);savedk=[x[:,:,q:q+1].clone() for x in cache.k];savedv=[x[:,:,q:q+1].clone() for x in cache.v];common=dict(index=ix,label=cached[ix]['label'],q=q,mode=mode,phase=e['phase'],sub=e['sub'],stage=e['stage'],remaining=e['remaining'],field_progress=e['field_progress'],depth=e['depth'],visited_size=e['visited_size'],record=e['record']+1,current=name(e['cur']),input=name(seq[q]),native_prediction=name(e['actual']),native_prediction_id=e['actual'],replay_prediction=name(prediction),replay_prediction_id=prediction,reproduces_native=prediction==e['actual'],replay_legal=prediction in allowed,expected=[name(t) for t in e['expected']],expected_ids=e['expected'],correct_stack=[name(v) for v in e['current']['stack']],printed_field=[name(t) for t in seq[e['start'] if e['stage']=='stack' else e['current']['b']+1:q+1]],routes=rt)
   prob=base[0,q].softmax(-1);common.update(prob_allowed=float(prob[list(allowed)].sum()),prob_bar=float(prob[tok.id('|')]),bar_margin=float(base[0,q,tok.id('|')]-base[0,q,list(allowed)].max()),route_mass={k:[float(W[l,q,kk].sum()) for l in range(12)] for k,kk in rt.items()},top=[[dict(position=int(k),token=name(seq[k]),role=oo['info'][k]['role'],record=oo['info'][k]['record']+1,weight=float(W[l,q,k])) for k in np.argsort(W[l,q])[-6:][::-1]] for l in range(12)])
   diagnostics.append(common)
   def run(l,kind,new,condition,route=''):
    b=cpu.blocks[l]
    with torch.inference_mode():
     x=cap[l,'input'][:,q:q+1]+(new if kind=='attention' else cap[l,'attention'][:,q:q+1]);x=x+b.ffn(b.norm2(x)) if kind=='attention' else x+new
     for j in range(l+1,12):x,_=cpu.blocks[j](x,pos,cache=cache,cache_mode='decode',layer_idx=j,return_attn=True)
     log=cpu.lm_head(cpu.final_norm(x))[0,0];p=int(log.argmax());pr=log.softmax(-1)
    results.append(dict(index=ix,q=q,mode=mode,layer=l+1,component=kind,condition=condition,route=route,prediction=name(p),prediction_id=p,legal=p in allowed,node=tok.node_lo<=p<tok.node_lo+tok.n_node_tokens,stop=p==tok.id('|'),prob_allowed=float(pr[list(allowed)].sum()),prob_bar=float(pr[tok.id('|')]),bar_margin=float(log[tok.id('|')]-log[list(allowed)].max()),delta_norm=float((new-cap[l,kind][:,q:q+1]).norm())))
    if condition=='sham':
     err=float((log-base[0,q]).abs().max());assert err<.005 and p==prediction;checks.append(dict(index=ix,q=q,layer=l+1,error=err))
    if mode=='error' and condition=='zero' and kind=='attention' and l==9:
     def patch(m,args,out):
      z=out[0].clone();z[:,q:q+1]=new.cuda();return z,out[1]
     h=gpu.blocks[l].attn.register_forward_hook(patch)
     with torch.inference_mode():ff,_=gpu(torch.tensor(seq[:q+1],device='cuda')[None],return_attn=True)
     h.remove();err=float((ff[0,-1].cpu()-log).abs().max());assert err<.005 and int(ff[0,-1].argmax())==p;fullchecks.append(dict(index=ix,q=q,error=err));del ff
    for j in range(12):cache.k[j][:,:,q:q+1].copy_(savedk[j]);cache.v[j][:,:,q:q+1].copy_(savedv[j])
   selected_routes=['graph_outgoing_shift2','graph_remaining_shift2','visited_end_bar','current_visited','history_same_node_PUSH','history_same_node_candidates'] if e['stage']=='candidates' else ['previous_stack','previous_PUSH_argument','parent_first_visited','history_roots','correct_node_occurrences','wrong_node_occurrences']
   for l in range(12):
    A=cap[l,'attention'][:,q:q+1];F=cap[l,'ffn'][:,q:q+1];rng=np.random.default_rng(20261107+ix+q+l);rand=torch.tensor(rng.normal(size=A.shape),dtype=A.dtype);rand/=rand.norm();run(l,'attention',A,'sham')
    for kind,old in [('attention',A),('ffn',F)]:
     run(l,kind,old*0,'zero');run(l,kind,old*.5,'half');run(l,kind,old+rand*old.norm(),'norm_random')
    if l>=7:
     V=cap[l,'qkv'][0].reshape(len(seq),3,cfg.model.d_model)[:,2];w=torch.from_numpy(W[l,q])
     for route in selected_routes:
      kk=rt[route]
      if not kk:continue
      with torch.inference_mode():contribution=torch.nn.functional.linear((w[kk,None]*V[kk]).sum(0),cpu.blocks[l].attn.proj.weight)[None,None]
      run(l,'attention',A-contribution,'delete_route',route);run(l,'attention',A+rand*contribution.norm(),'route_random',route)
    if ix in donorbest and mode=='error':
     donorq=donorbest[ix]['event']['q'];assert donorq<q
     for kind in ['attention','ffn']:run(l,kind,cap[l,kind][:,donorq:donorq+1],'semantic_donor')
  save('diagnostics',diagnostics);save('results',results);save('checks',checks);save('full_checks',fullchecks);save('frames',frames);print(ix,len(seq),len(results),'native_errors_reproduced',sum(d['mode']=='error' and d['reproduces_native'] for d in diagnostics),flush=True)
 save('COMPLETE',dict(model='L12_s1',cases=len(selection),frames=len(frames),positions=len(diagnostics),conditions=len(results),native_errors_reproduced=sum(d['mode']=='error' and d['reproduces_native'] for d in diagnostics),native_control_predictions_reproduced=sum(d['mode']=='control' and d['reproduces_native'] for d in diagnostics),shams=len(checks),sham_max_error=max(x['error'] for x in checks),full_checks=len(fullchecks),full_max_error=max(x['error'] for x in fullchecks)))
if __name__=='__main__':main()
