"""L12 seed1 visited: L10 proposals, L12 routing/value and 2x2 ablations."""
import os,sys,json,hashlib,time
from pathlib import Path
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified');sys.path.insert(0,str(ROOT/'studies/dfs_attention_lifecycle_20261030'));import analyze as a
os.environ['CUDA_VISIBLE_DEVICES']='0'
import torch,numpy as np
OUT=ROOT/'studies/visited_l10_l12_20261105';PREV=ROOT/'studies/depth_attention_20261104'
def save(n,v):(OUT/(n+'.json')).write_text(json.dumps(v,ensure_ascii=False))
def main():
 OUT.mkdir(exist_ok=True);torch.set_num_threads(2);binding=next(b for b in json.loads((PREV/'models.json').read_text()) if b['name']=='L12_s1');cp=Path(binding['checkpoint']);assert hashlib.sha256(cp.read_bytes()).hexdigest()==binding['sha256'];cfg=a.load_config([cp.parent.parent/'resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg);a.TOK=tok;gpu=a.build_model(cfg.model,len(tok),tok.pad).eval().cuda();gpu.requires_grad_(False);gpu.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model']);model=a.build_model(cfg.model,len(tok),tok.pad).eval();model.requires_grad_(False);model.load_state_dict({k:v.cpu() for k,v in gpu.state_dict().items()});store=a.ContextStore(ROOT/cfg.data.root);plan=json.loads((PREV/'plan.json').read_text());rows=[];selection=[];checks=[];fullchecks=[]
 save('plan',dict(model=binding,queries=[s for s in plan['queries'] if s['split']=='test'],selection='up to four uniformly spaced visited-continuation positions/query plus two prior display examples; no outcome selection',pattern_subset='original L10 all-root mass >= .5 and L12 correct argument mass >= .3',scope='reference prefixes; receiver-local interventions, future recomputed'))
 for spec in [s for s in plan['queries'] if s['split']=='test']:
  ix=spec['index'];data=store.render(ix,'dfs_state',tok);seq=data.tokens[:-1];P=data.prompt_len;recs=a.parse(seq,P,tok);events=[dict(q=q,ri=ri,target=seq[q+1]) for ri,r in enumerate(recs) for q in range(r['a']+1,r['b']-1)];take=np.unique(np.linspace(0,len(events)-1,min(4,len(events)),dtype=int)) if events else [];jobs=[events[int(i)] for i in take]
  for q in ([1123] if ix==50895 else [1287] if ix==50820 else []):
   if q not in [e['q'] for e in jobs]:jobs += [e for e in events if e['q']==q]
  if not jobs:selection.append(dict(index=ix,label=spec['label'],available=False));continue
  cap={};hooks=[];cache=gpu.new_cache(1,'cuda',torch.float32);cache.valid_length=len(seq)
  for l in [9,10,11]:
   def pre(m,args,l=l):cap[l,'input']=args[0].clone()
   hooks.append(gpu.blocks[l].register_forward_pre_hook(pre))
   for kind,module in [('attention',gpu.blocks[l].attn),('qkv',gpu.blocks[l].attn.qkv),('residual',gpu.blocks[l])]:
    def grab(m,args,out,l=l,kind=kind):cap[l,kind]=(out[0] if isinstance(out,tuple) else out).clone()
    hooks.append(module.register_forward_hook(grab))
  with torch.inference_mode():base,weights=gpu(torch.tensor(seq,device='cuda')[None],cache=cache,cache_mode='prefill',return_attn=True)
  for h in hooks:h.remove()
  cap={k:v.cpu() for k,v in cap.items()};base=base.cpu();W10={e['q']:weights[9][0,0,e['q']].cpu() for e in jobs};W12={e['q']:weights[11][0,0,e['q']].cpu() for e in jobs};del weights;cache.k=[x.cpu() for x in cache.k];cache.v=[x.cpu() for x in cache.v];cache.lengths=cache.lengths.cpu()
  for e in jobs:
   q,ri,v=e['q'],e['ri'],e['target'];r=recs[ri];roots=[rr['start'] for rr in recs[:ri+1] if rr['start']<=q];args={rr['argument']:rr['c']+2 for rr in recs[:ri] if rr['action']=='PUSH'};vp=args.get(v);assert vp is not None;vroot=[rr['start'] for k,rr in enumerate(recs[:ri+1]) if k and recs[k-1]['action']=='PUSH' and recs[k-1]['argument']==v];donors=[z for z in events if z['target'] in args and z['target'] not in [v,seq[q]] and z['q']!=q];donor=min(donors,key=lambda z:(z['q']>q,abs(len(recs[z['ri']]['visited'])-len(r['visited'])),abs(z['q']-q))) if donors else None;w=donor['target'] if donor else None;wp=args.get(w);same=[z for z in events if z['target']==v and z['q']!=q];same_donor=min(same,key=lambda z:abs(z['q']-q)) if same else None
   cache.valid_length=q+1;pos=torch.tensor([[q]]);savedk=[x[:,:,q:q+1].clone() for x in cache.k];savedv=[x[:,:,q:q+1].clone() for x in cache.v];old=cap[9,'attention'][:,q:q+1];V10=cap[9,'qkv'][0].reshape(len(seq),3,128)[:,2];pr10=model.blocks[9].attn.proj.weight
   def contribution(kk):return torch.nn.functional.linear((W10[q][kk,None]*V10[kk]).sum(0),pr10)[None,None]
   allroot=contribution(roots);ownroot=contribution(vroot);v_mass=float(W12[q][vp]);root_mass=float(W10[q][roots].sum());common=dict(index=ix,label=spec['label'],q=q,record=ri+1,input=tok.name(seq[q]),correct=tok.name(v),wrong=tok.name(w) if w else None,correct_argument=vp,wrong_argument=wp,donor_q=donor['q'] if donor else None,donor_future=bool(donor and donor['q']>q),baseline=tok.name(int(base[0,q].argmax())),baseline_correct=int(base[0,q].argmax())==v,L10_root_mass=root_mass,L12_correct_argument_mass=v_mass,pattern_supported=root_mass>=.5 and v_mass>=.3)
   common.update(donor_baseline=tok.name(int(base[0,donor['q']].argmax())) if donor else None,donor_baseline_correct=bool(donor and int(base[0,donor['q']].argmax())==w),same_target_donor_q=same_donor['q'] if same_donor else None,same_target_donor_future=bool(same_donor and same_donor['q']>q),same_target_donor_baseline_correct=bool(same_donor and int(base[0,same_donor['q']].argmax())==v))
   selection.append(common)
   def run(condition,new10=None,residual=None,drop12=None,swap12=False,freeze=False,random12=False,zeroatt=False,zeroffn=False,skip12=False):
    with torch.inference_mode():
     if residual is not None:x=residual
     else:x=cap[9,'input'][:,q:q+1]+(old if new10 is None else new10);x=x+model.blocks[9].ffn(model.blocks[9].norm2(x))
     x,_=model.blocks[10](x,pos,cache=cache,cache_mode='decode',layer_idx=10,return_attn=True);b=model.blocks[11];att,ws=b.attn(b.norm1(x),pos,cache=cache,cache_mode='decode',layer_idx=11,return_attn=True);actual=ws[0,0,0].clone();original_weights=torch.zeros_like(actual);n=min(len(actual),len(W12[q]));original_weights[:n]=W12[q][:n];used=original_weights if freeze else actual;vv=cache.v[11][0,0,:len(actual)];pr=b.attn.proj.weight
     if freeze:att=torch.nn.functional.linear((used[:,None]*vv).sum(0),pr)[None,None]
     delta=torch.zeros_like(att)
     if drop12 is not None:delta=-torch.nn.functional.linear((used[drop12,None]*vv[drop12]).sum(0),pr)[None,None]
     if swap12:delta=torch.nn.functional.linear(used[vp]*(vv[wp]-vv[vp]),pr)[None,None]
     if random12:
      rand=torch.tensor(np.random.default_rng(20261105+ix+q).normal(size=att.shape),dtype=att.dtype);delta=rand/rand.norm()*delta.norm()
     y=x+(att*0 if zeroatt or skip12 else att+delta);y=y+(b.ffn(b.norm2(y))*0 if zeroffn or skip12 else b.ffn(b.norm2(y)));log=model.lm_head(model.final_norm(y))[0,0];pred=int(log.argmax());prob=log.softmax(-1);top=actual.topk(5)
    out=dict(**common,condition=condition,prediction=tok.name(pred),correct_output=pred==v,wrong_output=pred==w,stop=pred==tok.id('|'),L12_v_mass=float(actual[vp]),L12_w_mass=float(actual[wp]) if wp is not None else None,L12_used_v_mass=float(used[vp]),L12_used_w_mass=float(used[wp]) if wp is not None else None,prob_v=float(prob[v]),prob_w=float(prob[w]) if w else None,L10_delta_norm=float((new10-old).norm()) if new10 is not None else float((residual-cap[9,'residual'][:,q:q+1]).norm()) if residual is not None else 0.,L12_delta_norm=float(delta.norm()),top_L12=[dict(position=int(k),token=tok.name(seq[k]),weight=float(actual[k])) for k in top.indices])
    rows.append(out)
    if condition=='wrong_L10_donor_1.0' and not any(c['index']==ix for c in fullchecks):
     def fullpatch(m,args,out):
      zz=out[0].clone();zz[:,q:q+1]=new10.cuda();return zz,out[1]
     h=gpu.blocks[9].attn.register_forward_hook(fullpatch)
     with torch.inference_mode():ff,ww=gpu(torch.tensor(seq[:q+1],device='cuda')[None],return_attn=True)
     h.remove();err=float((ff[0,-1].cpu()-log).abs().max());masserr=abs(float(ww[11][0,0,-1,wp])-float(actual[wp]));assert err<.005 and int(ff[0,-1].argmax())==pred and masserr<1e-4;fullchecks.append(dict(index=ix,q=q,logit_error=err,L12_mass_error=masserr));del ff,ww
    if condition=='baseline':error=float((log-base[0,q]).abs().max());assert error<.005 and pred==int(base[0,q].argmax());checks.append(dict(index=ix,q=q,sham_error=error))
    for j in range(12):cache.k[j][:,:,q:q+1].copy_(savedk[j]);cache.v[j][:,:,q:q+1].copy_(savedv[j])
   run('baseline');run('zero_L12_attention',zeroatt=True);run('zero_L12_ffn',zeroffn=True);run('skip_L12',skip12=True);run('zero_L10_attention',new10=old*0);run('zero_L10_all_roots',new10=old-allroot);run('zero_L10_correct_root',new10=old-ownroot);rootrand=torch.tensor(np.random.default_rng(ix+q+100).normal(size=old.shape),dtype=old.dtype);rootrand=rootrand/rootrand.norm()*allroot.norm();run('L10_root_norm_random',new10=old+rootrand);run('L12_argument_norm_random',drop12=[vp],random12=True);run('root_random_plus_drop_argument',new10=old+rootrand,drop12=[vp]);run('zero_L12_correct_argument',drop12=[vp]);run('zero_both_roots_and_argument',new10=old-allroot,drop12=[vp]);run('zero_both_correct_root_and_argument',new10=old-ownroot,drop12=[vp])
   if same_donor:run('same_target_L10_donor',new10=cap[9,'attention'][:,same_donor['q']:same_donor['q']+1])
   if donor:
    change=cap[9,'attention'][:,donor['q']:donor['q']+1]-old;random=torch.tensor(np.random.default_rng(ix+q).normal(size=old.shape),dtype=old.dtype);random=random/random.norm()*change.norm()
    for dose in [.5,1.,2.]:run('wrong_L10_donor_'+str(dose),new10=old+change*dose);run('L10_random_'+str(dose),new10=old+random*dose)
    changed=old+change;run('wrong_L10_residual',residual=cap[9,'residual'][:,donor['q']:donor['q']+1]);run('wrong_L10_freeze_L12_weights',new10=changed,freeze=True);run('wrong_L10_drop_wrong_argument',new10=changed,drop12=[wp]);run('wrong_L10_random_L12',new10=changed,drop12=[wp],random12=True);run('swap_L12_correct_value_to_wrong',swap12=True);run('L12_value_norm_random',swap12=True,random12=True)
  save('results',rows);save('selection',selection);save('checks',checks);save('full_checks',fullchecks);print(ix,len(jobs),len(rows),flush=True)
 save('COMPLETE',dict(model='L12_s1',queries=18,positions=sum(x.get('available',True) for x in selection),conditions=len(rows),baseline_shams=len(checks),maximum_error=max(x['sham_error'] for x in checks),L12_contributions_recomputed_after_L10=True,full_forward_checks=len(fullchecks),full_maximum_error=max(c['logit_error'] for c in fullchecks)))
if __name__=='__main__':main()
