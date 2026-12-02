"""Matched first/revisit candidates: L10 PUSH/graph, L11 graph, L12 history."""
import os,sys,json,hashlib
from pathlib import Path
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified');sys.path.insert(0,str(ROOT/'studies/dfs_attention_lifecycle_20261030'))
import analyze as a
os.environ['CUDA_VISIBLE_DEVICES']='0'
import torch,numpy as np
OUT=ROOT/'studies/candidate_routes_20261106';PREV=ROOT/'studies/depth_attention_20261104'
def save(n,x):(OUT/(n+'.json')).write_text(json.dumps(x,ensure_ascii=False))
def select(recs,ix):
 bynode={}
 for ri,r in enumerate(recs):bynode.setdefault(r['stack'][-1],[]).append(ri)
 eligible=[(node,rr) for node,rr in bynode.items() if recs[rr[0]]['candidates'] and any(recs[i]['candidates'] for i in rr[1:])]
 take=np.unique(np.linspace(0,len(eligible)-1,min(2,len(eligible)),dtype=int)) if eligible else []
 record_ids=set()
 for k in take:
  node,rr=eligible[k];returns=[i for i in rr[1:] if recs[i]['candidates']];record_ids.update([rr[0],returns[0],returns[-1]])
 # Explicit same-node example already discussed, no output-based selection.
 if ix==50895:record_ids.update([12,14,20,22])
 jobs=[]
 for ri in sorted(record_ids):
  r=recs[ri];rr=bynode[r['stack'][-1]];stage='first' if ri==rr[0] else 'revisit'
  if not r['candidates']:continue
  jobs.append(dict(q=r['b'],ri=ri,stage=stage,kind='init',first_record=rr[0]+1))
  if len(r['candidates'])>=2:jobs.append(dict(q=r['b']+1,ri=ri,stage=stage,kind='continue',first_record=rr[0]+1))
 return jobs
def main():
 torch.set_num_threads(2);binding=next(x for x in json.loads((PREV/'models.json').read_text()) if x['name']=='L12_s1');cp=Path(binding['checkpoint']);assert hashlib.sha256(cp.read_bytes()).hexdigest()==binding['sha256']
 cfg=a.load_config([cp.parent.parent/'resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg);a.TOK=tok
 gpu=a.build_model(cfg.model,len(tok),tok.pad).eval().cuda();gpu.requires_grad_(False);gpu.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model']);cpu=a.build_model(cfg.model,len(tok),tok.pad).eval();cpu.requires_grad_(False);cpu.load_state_dict({k:v.cpu() for k,v in gpu.state_dict().items()});store=a.ContextStore(ROOT/cfg.data.root);specs=[s for s in json.loads((PREV/'plan.json').read_text())['queries'] if s['split']=='test'];rows=[];selection=[];checks=[];fullchecks=[]
 save('plan',dict(model=binding,queries=specs,selection='up to two uniformly spaced nodes/query with nonempty first and revisit candidate fields; first, first nonempty revisit, last nonempty revisit; init and first continuation; plus explicit query50895 N86 example',scope='reference prefixes; local next-token legality, not full candidate set or final answer evaluation; all candidate permutations allowed'))
 for spec in specs:
  ix=spec['index'];d=store.render(ix,'dfs_state',tok);seq=d.tokens[:-1];P=d.prompt_len;recs=a.parse(seq,P,tok);jobs=select(recs,ix)
  if not jobs:selection.append(dict(index=ix,label=spec['label'],available=False));continue
  roles,rids=a.metadata(seq,P,recs,tok);cap={};hs=[]
  def pre(m,args):cap['input']=args[0].clone()
  hs.append(gpu.blocks[9].register_forward_pre_hook(pre))
  for l in [9,10,11]:
   for name,module in [('attention',gpu.blocks[l].attn),('qkv',gpu.blocks[l].attn.qkv)]:
    def grab(m,args,out,l=l,name=name):cap[l,name]=(out[0] if isinstance(out,tuple) else out).clone()
    hs.append(module.register_forward_hook(grab))
  cache=gpu.new_cache(1,'cuda',torch.float32);cache.valid_length=len(seq)
  with torch.inference_mode():base,ws=gpu(torch.tensor(seq,device='cuda')[None],cache=cache,cache_mode='prefill',return_attn=True)
  for h in hs:h.remove()
  cap={k:v.cpu() for k,v in cap.items()};base=base.cpu();weights={(l,e['q']):ws[l][0,0,e['q']].cpu() for l in [9,10,11] for e in jobs};del ws
  cache.k=[x.cpu() for x in cache.k];cache.v=[x.cpu() for x in cache.v];cache.lengths=cache.lengths.cpu();V10=cap[9,'qkv'][0].reshape(len(seq),3,cfg.model.d_model)[:,2]
  for e in jobs:
   q,ri=e['q'],e['ri'];r=recs[ri];node=r['stack'][-1];allowed=set(seq[q+1:r['c']]);pred=int(base[0,q].argmax());edges=np.asarray(seq[:P-4]).reshape(-1,3);outedges=np.flatnonzero(edges[:,1]==node);carriers=[3*int(k)+4 for k in outedges if 3*int(k)+4<P];same=[z for z in recs[:ri] if z['stack'][-1]==node and z['action']=='PUSH'];push=[z['c']+1 for z in same];pushargs=[z['c']+2 for z in same];histcand=[k for z in same for k in range(z['b']+1,z['c'])];allpush=[z['c']+1 for z in recs[:ri] if z['action']=='PUSH'];remaining=set(r['candidates']);emitted=set(seq[r['b']+1:q+1]);visited=set(r['visited']);previous=same[-1] if same else None;cross_drop=[v for v in previous['candidates'] if v!=previous['argument'] and v not in remaining] if previous else []
   groups=dict(graph=carriers,push=push,push_argument=pushargs,all_PUSH=allpush,history_candidates=histcand)
   common=dict(index=ix,label=spec['label'],q=q,record=ri+1,stage=e['stage'],kind=e['kind'],first_record=e['first_record'],node=tok.name(node),input=tok.name(seq[q]),target=tok.name(seq[q+1]),candidates=[tok.name(v) for v in r['candidates']],allowed=[tok.name(v) for v in sorted(allowed)],visited=[tok.name(v) for v in r['visited']],previous_same_PUSH_record=recs.index(previous)+1 if previous else None,previous_PUSH_argument=tok.name(previous['argument']) if previous else None,cross_branch_removed=[tok.name(v) for v in cross_drop],baseline=tok.name(pred),baseline_legal=pred in allowed,route_keys=groups,graph_edges=[dict(edge=int(k),source=tok.name(int(edges[k,1])),destination=tok.name(int(edges[k,2])),carrier=3*int(k)+4,carrier_token=tok.name(seq[3*int(k)+4])) for k in outedges if 3*int(k)+4<P])
   common['is_source_node']=node==seq[P]
   common['top_L10']=[dict(position=int(k),token=tok.name(seq[k]),role=a.ROLES[int(roles[k])],record=int(rids[k])+1,weight=float(weights[9,q][k])) for k in weights[9,q].topk(5).indices]
   common['baseline_mass']={f'L{l+1}_{name}':float(weights[l,q][kk].sum()) for l in [9,10,11] for name,kk in groups.items()};selection.append(common)
   cache.valid_length=q+1;pos=torch.tensor([[q]]);savedk=[x[:,:,q:q+1].clone() for x in cache.k];savedv=[x[:,:,q:q+1].clone() for x in cache.v];old=cap[9,'attention'][:,q:q+1]
   def run(condition,route10=None,route11=None,route12=None,random=False,freeze11=False,zero10=False,zero11=False,swap10=False):
    with torch.inference_mode():
     change=torch.zeros_like(old)
     if route10 is not None:change=-torch.nn.functional.linear((weights[9,q][route10,None]*V10[route10]).sum(0),cpu.blocks[9].attn.proj.weight)[None,None]
     if zero10:change=-old
     if swap10:
      k=max(push,key=lambda k:float(weights[9,q][k]));donor=max((j for j in push if j!=k),key=lambda j:abs(j-k));change=torch.nn.functional.linear(weights[9,q][k]*(V10[donor]-V10[k]),cpu.blocks[9].attn.proj.weight)[None,None]
     rng=np.random.default_rng(20261106+ix+q)
     def randomize(delta):
      z=torch.tensor(rng.normal(size=delta.shape),dtype=delta.dtype);return z/z.norm()*delta.norm()
     if random:change=randomize(change)
     new10=old+change;x=cap['input'][:,q:q+1]+new10;x=x+cpu.blocks[9].ffn(cpu.blocks[9].norm2(x));actual={};used11=None
     for l,kk in [(10,route11),(11,route12)]:
      b=cpu.blocks[l];att,w=b.attn(b.norm1(x),pos,cache=cache,cache_mode='decode',layer_idx=l,return_attn=True);ww=w[0,0,0].clone();actual[l]=ww;used=ww
      if l==10 and freeze11:
       used=torch.zeros_like(ww);n=min(len(ww),len(weights[l,q]));used[:n]=weights[l,q][:n];att=torch.nn.functional.linear((used[:,None]*cache.v[l][0,0,:len(used)]).sum(0),b.attn.proj.weight)[None,None]
      if l==10:used11=used
      if kk is not None:
       delta=-torch.nn.functional.linear((used[kk,None]*cache.v[l][0,0,kk]).sum(0),b.attn.proj.weight)[None,None];att=att+(randomize(delta) if random else delta)
      if l==10 and zero11:att=att*0
      x=x+att;x=x+b.ffn(b.norm2(x))
     log=cpu.lm_head(cpu.final_norm(x))[0,0];pred=int(log.argmax());prob=log.softmax(-1)
    clean11=torch.zeros_like(actual[10]);n=min(len(clean11),len(weights[10,q]));clean11[:n]=weights[10,q][:n]
    out=dict(**common,L11_attention_TV=float((actual[10]-clean11).abs().sum()/2),L11_edge_weights=[dict(**edge,weight=float(actual[10][edge['carrier']])) for edge in common['graph_edges']],condition=condition,prediction=tok.name(pred),legal=pred in allowed,reference_exact=pred==seq[q+1],stop=pred==tok.id('|'),repeats_current_candidate=pred in emitted,predicts_visited=pred in visited,predicts_previous_PUSH=bool(previous and pred==previous['argument']),outgoing=pred in set(int(v) for v in edges[outedges,2]),prob_allowed=float(prob[list(allowed)].sum()),L10_delta_norm=float(change.norm()),L11_mass={name:float(actual[10][kk].sum()) for name,kk in groups.items()},L12_mass={name:float(actual[11][kk].sum()) for name,kk in groups.items()},L11_used_graph_mass=float(used11[carriers].sum()),top={f'L{l+1}':[dict(position=int(k),token=tok.name(seq[k]),role=a.ROLES[int(roles[k])],record=int(rids[k])+1,weight=float(w[k])) for k in w.topk(5).indices] for l,w in actual.items()})
    rows.append(out)
    if condition=='baseline':
     err=float((log-base[0,q]).abs().max());assert err<.005 and pred==int(base[0,q].argmax());checks.append(dict(index=ix,q=q,error=err))
    if condition=='delete_L10_PUSH' and push and not any(c['index']==ix for c in fullchecks):
     def patch(m,args,out):
      z=out[0].clone();z[:,q:q+1]=new10.cuda();return z,out[1]
     h=gpu.blocks[9].attn.register_forward_hook(patch)
     with torch.inference_mode():ff,fw=gpu(torch.tensor(seq[:q+1],device='cuda')[None],return_attn=True)
     h.remove();err=float((ff[0,-1].cpu()-log).abs().max());masserr=abs(float(fw[10][0,0,-1,carriers].sum())-out['L11_mass']['graph']);assert err<.005 and masserr<1e-4 and int(ff[0,-1].argmax())==pred;fullchecks.append(dict(index=ix,q=q,error=err,mass_error=masserr));del ff,fw
    for j in range(12):cache.k[j][:,:,q:q+1].copy_(savedk[j]);cache.v[j][:,:,q:q+1].copy_(savedv[j])
   run('baseline');run('zero_L10_attention',zero10=True);run('zero_L11_attention',zero11=True)
   for layer,name,kk in [(10,'graph',carriers),(11,'graph',carriers),(12,'history_candidates',histcand),(10,'PUSH',push),(10,'PUSH_argument',pushargs),(10,'all_PUSH',allpush)]:
    if not kk:continue
    kw={f'route{layer}':kk};run(f'delete_L{layer}_{name}',**kw);run(f'random_L{layer}_{name}',random=True,**kw)
   if push:
    run('delete_L10_PUSH_freeze_L11',route10=push,freeze11=True)
    run('delete_L10_PUSH_and_L11_graph',route10=push,route11=carriers);run('random_L10_PUSH_and_L11_graph',route10=push,route11=carriers,random=True)
    run('delete_L10_PUSH_and_L12_history',route10=push,route12=histcand);run('random_L10_PUSH_and_L12_history',route10=push,route12=histcand,random=True)
    run('delete_all_three',route10=push,route11=carriers,route12=histcand);run('random_all_three',route10=push,route11=carriers,route12=histcand,random=True)
   if histcand:run('delete_L11_graph_and_L12_history',route11=carriers,route12=histcand);run('random_L11_graph_and_L12_history',route11=carriers,route12=histcand,random=True)
   if len(push)>=2:run('swap_L10_PUSH_value',swap10=True);run('random_L10_PUSH_swap',swap10=True,random=True)
  save('results',rows);save('selection',selection);save('checks',checks);save('full_checks',fullchecks);print(ix,len(jobs),len(rows),flush=True)
 save('COMPLETE',dict(model='L12_s1',planned_queries=18,positions=len(checks),conditions=len(rows),sham_max_error=max(x['error'] for x in checks),full_checks=len(fullchecks),full_max_error=max(x['error'] for x in fullchecks)))
if __name__=='__main__':main()
