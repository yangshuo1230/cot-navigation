"""True-end controls for manipulations that rescue premature end errors."""
import sys,json,gzip,hashlib
from pathlib import Path
R=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified/studies/early_stop_stack_20261107');sys.path.insert(0,str(R))
import run as study
a,native,torch,np=study.a,study.native,study.torch,study.np
def main():
 torch.set_num_threads(2);selection=json.loads((R/'selection.json').read_text());cp=Path(selection['binding']['checkpoint']);cfg=a.load_config([cp.parent.parent/'resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg);a.TOK=tok;store=a.ContextStore(study.ROOT/cfg.data.root);cached={c['query_id']:c for c in map(json.loads,(cp.parents[1]/'eval/predictions_test_last.jsonl').read_text().splitlines())};frames=json.loads((R/'frames.json').read_text());indices={f['index'] for f in frames};errors={};pools={}
 def env(ix):
  c=cached[ix];nn=store.node_vocab_ids(ix,tok);adj={nn[u]:[nn[v] for v in vs] for u,vs in enumerate(store.adj(ix))};seq=c['prompt_tokens']+c['trace_tokens'];P=len(c['prompt_tokens']);return nn,P,seq,native.oracle(seq,P,adj,seq[P-3],seq[P-2],tok)
 for case in selection['cases']:
  ix=case['index'];nn,P,seq,o=env(ix);errors[ix]=o['first_error']
 for ix in indices:
  nn,P,seq,o=env(ix)
  for z in o['events']:
   if not z['legal'] or z['remaining']!=0 or z['stage'] not in ['stack','candidates'] or z['q']>1800:continue
   for case in selection['cases']:
    ex=case['index'];e=errors[ex]
    if e['stage']!=z['stage'] or ix==ex and z['q']>=e['q']:continue
    eseq=cached[ex]['prompt_tokens']+cached[ex]['trace_tokens'];score=(ix!=ex,cached[ix]['label']!=case['label'],z['sub']!=e['sub'],abs(z['field_progress']-e['field_progress']),abs(z['depth']-e['depth']),seq[z['q']]!=eseq[e['q']],abs(z['q']-e['q']),ix,z['q'])
    if ex not in pools or score<pools[ex]['score']:pools[ex]=dict(index=ix,q=z['q'],score=score,event=study.small(z))
 for case in selection['cases']:
  if case['index'] in pools:case['end_control']=pools[case['index']]
 study.save('selection',selection)
 gpu=a.build_model(cfg.model,len(tok),tok.pad).eval().cuda();gpu.requires_grad_(False);gpu.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model']);cpu=a.build_model(cfg.model,len(tok),tok.pad).eval();cpu.requires_grad_(False);cpu.load_state_dict({k:v.cpu() for k,v in gpu.state_dict().items()});diagnostics=json.loads((R/'diagnostics.json').read_text());results=json.loads((R/'results.json').read_text());endchecks=[]
 jobs={}
 for z in pools.values():jobs.setdefault(z['index'],set()).add(z['q'])
 for ix,qq in jobs.items():
  nn,P,full,o=env(ix);seq=full[:max(qq)+2];names={v:f'N{i+1:02d}' for i,v in enumerate(nn)};name=lambda v:names.get(v,tok.name(v).strip('<>'));cap={};hs=[]
  for l,b in enumerate(gpu.blocks):
   def pre(m,args,l=l):cap[l,'input']=args[0].clone()
   hs.append(b.register_forward_pre_hook(pre))
   for k,m in [('attention',b.attn),('ffn',b.ffn),('qkv',b.attn.qkv)]:
    def grab(m,args,out,l=l,k=k):cap[l,k]=(out[0] if isinstance(out,tuple) else out).clone()
    hs.append(m.register_forward_hook(grab))
  cache=gpu.new_cache(1,'cuda',torch.float32);cache.valid_length=len(seq)
  with torch.inference_mode():base,ws=gpu(torch.tensor(seq,device='cuda')[None],cache=cache,cache_mode='prefill',return_attn=True)
  for h in hs:h.remove()
  W=np.stack([w[0,0].cpu().numpy() for w in ws]);del ws;base=base.cpu();cap={k:v.cpu() for k,v in cap.items()};cache.k=[x.cpu() for x in cache.k];cache.v=[x.cpu() for x in cache.v];cache.lengths=cache.lengths.cpu();file=f'L12_s1_{ix}';path=R/'explorer'/(file+'.json')
  # Extend a normal-control frame if its original prefix ended too early.
  old=json.loads(path.read_text()) if path.exists() else None
  if old is None or len(old['labels'])<len(seq):
   oo=native.oracle(seq,P,{nn[u]:[nn[v] for v in vs] for u,vs in enumerate(store.adj(ix))},seq[P-3],seq[P-2],tok);recs=[]
   for ri,r in enumerate(oo['records']+([oo['current']] if oo['current'] else [])):
    recs.append(dict(record=ri+1,start=r['start'],end=r.get('end',len(seq)),a=r['a'],b=r['b'],c=r['c'],stack=[name(t) for t in seq[r['start']:min(r['a'],len(seq))]],visited=[name(t) for t in seq[r['a']+1:min(r['b'],len(seq))]],candidates=[name(t) for t in seq[r['b']+1:min(r['c'],len(seq))]],action=r.get('action') or '未完成／对照',argument=name(r['argument']) if r.get('argument') is not None else None))
   raw=W.astype('<f4').tobytes();(R/'explorer'/(file+'.attention.f32.gz')).write_bytes(gzip.compress(raw,compresslevel=3));inv={v:i for i,v in enumerate(nn)};summary=dict(index=ix,label=cached[ix]['label'],records=len(recs),tokens=len(seq),max_depth=max(e['depth'] for e in oo['events']),pushes=sum(r['action']=='PUSH' for r in recs),pops=sum(r['action']=='POP' for r in recs),visited=max(e['visited_size'] for e in oo['events']),first_error_q=None)
   d=dict(labels=[name(t) for t in seq],raw_ids=seq,info=oo['info'],prompt_len=P,records=recs,graph=dict(labels=[names[v] for v in nn],edges=[[inv[seq[p+1]],inv[seq[p+2]]] for p in range(0,P-4,3)]),source=name(seq[P-3]),target=name(seq[P-2]),default_position=old['default_position'] if old else min(qq),summary=summary,attention_shape=list(W.shape),attention_sha256=hashlib.sha256(raw).hexdigest(),checkpoint=str(cp),model='L12_s1',native_first_error=False);path.write_text(json.dumps(d,ensure_ascii=False))
   frames=[f for f in frames if f['index']!=ix]+[dict(index=ix,file=file,default_position=d['default_position'],shape=list(W.shape),native_first_error=False)]
  for q in sorted(qq):
   if any(d['index']==ix and d['q']==q for d in diagnostics):continue
   e=next(e for e in o['events'] if e['q']==q);rt=study.routes(e,seq,P);pred=int(base[0,q].argmax());pr=base[0,q].softmax(-1);d=dict(index=ix,label=cached[ix]['label'],q=q,mode='end_control',phase=e['phase'],sub=e['sub'],stage=e['stage'],remaining=e['remaining'],field_progress=e['field_progress'],depth=e['depth'],visited_size=e['visited_size'],record=e['record']+1,current=name(e['cur']),input=name(seq[q]),native_prediction='|',native_prediction_id=4,replay_prediction=name(pred),replay_prediction_id=pred,reproduces_native=pred==4,replay_legal=pred==4,expected=['|'],expected_ids=[4],correct_stack=[name(v) for v in e['current']['stack']],printed_field=[name(t) for t in seq[e['start'] if e['stage']=='stack' else e['current']['b']+1:q+1]],routes=rt,prob_allowed=float(pr[4]),prob_bar=float(pr[4]),bar_margin=0.,route_mass={k:[float(W[l,q,kk].sum()) for l in range(12)] for k,kk in rt.items()},top=[[dict(position=int(k),token=name(seq[k]),role=o['info'][k]['role'],record=o['info'][k]['record']+1,weight=float(W[l,q,k])) for k in np.argsort(W[l,q])[-6:][::-1]] for l in range(12)]);diagnostics.append(d)
   cache.valid_length=q+1;pos=torch.tensor([[q]]);savedk=[x[:,:,q:q+1].clone() for x in cache.k];savedv=[x[:,:,q:q+1].clone() for x in cache.v]
   def evaluate(l,kind,new,condition,route=''):
    b=cpu.blocks[l]
    with torch.inference_mode():
     x=cap[l,'input'][:,q:q+1]+(new if kind=='attention' else cap[l,'attention'][:,q:q+1]);x=x+b.ffn(b.norm2(x)) if kind=='attention' else x+new
     for j in range(l+1,12):x,_=cpu.blocks[j](x,pos,cache=cache,cache_mode='decode',layer_idx=j,return_attn=True)
     log=cpu.lm_head(cpu.final_norm(x))[0,0];p=int(log.argmax());prob=log.softmax(-1)
    results.append(dict(index=ix,q=q,mode='end_control',layer=l+1,component=kind,condition=condition,route=route,prediction=name(p),prediction_id=p,legal=p==4,node=tok.node_lo<=p<tok.node_lo+tok.n_node_tokens,stop=p==4,prob_allowed=float(prob[4]),prob_bar=float(prob[4]),bar_margin=0.,delta_norm=float((new-cap[l,kind][:,q:q+1]).norm())))
    if condition=='sham':
     err=float((log-base[0,q]).abs().max());assert err<.005 and p==pred;endchecks.append(dict(index=ix,q=q,layer=l+1,error=err))
    for j in range(12):cache.k[j][:,:,q:q+1].copy_(savedk[j]);cache.v[j][:,:,q:q+1].copy_(savedv[j])
   for l in range(7,12):
    A=cap[l,'attention'][:,q:q+1];F=cap[l,'ffn'][:,q:q+1];rand=torch.tensor(np.random.default_rng(ix+q+l).normal(size=A.shape),dtype=A.dtype);rand/=rand.norm();evaluate(l,'attention',A,'sham')
    for kind,old in [('attention',A),('ffn',F)]:evaluate(l,kind,old*0,'zero');evaluate(l,kind,old*.5,'half');evaluate(l,kind,old+rand*old.norm(),'norm_random')
    for route in (['visited_end_bar'] if e['stage']=='candidates' else ['parent_first_visited']):
     kk=rt[route]
     if not kk:continue
     V=cap[l,'qkv'][0].reshape(len(seq),3,cfg.model.d_model)[:,2];w=torch.from_numpy(W[l,q]);delta=torch.nn.functional.linear((w[kk,None]*V[kk]).sum(0),cpu.blocks[l].attn.proj.weight)[None,None];evaluate(l,'attention',A-delta,'delete_route',route);evaluate(l,'attention',A+rand*delta.norm(),'route_random',route)
 study.save('frames',frames);study.save('diagnostics',diagnostics);study.save('results',results);study.save('end_control_checks',endchecks);study.save('END_COMPLETE',dict(cases_with_end_control=len(pools),unique_end_positions=len(endchecks)//5,positions=len(diagnostics),conditions=len(results),sham_max_error=max(c['error'] for c in endchecks)));print('end controls',len(pools),len(endchecks)//5)
if __name__=='__main__':main()
