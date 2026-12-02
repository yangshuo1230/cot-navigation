"""Matched clean DFS-state attention audit; independent of deprecated cohorts."""
import os,sys,json,gzip,hashlib,time
from pathlib import Path
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified')
sys.path.insert(0,str(ROOT/'studies/dfs_attention_lifecycle_20261030'))
import analyze as a
os.environ['CUDA_VISIBLE_DEVICES']='0'
import torch,numpy as np
OUT=ROOT/'studies/depth_attention_20261104';SOURCE=ROOT/'outputs/depth_sweep_4096_20261101/hard/dfs_state'
def save(n,x):(OUT/(n+'.json')).write_text(json.dumps(x,ensure_ascii=False))
def main():
 OUT.mkdir(exist_ok=True);torch.set_num_threads(4);assert torch.cuda.is_available();device='cuda';cfg=a.load_config([SOURCE/'L3/s0/resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg);store=a.ContextStore(ROOT/cfg.data.root);plan=[];excluded={}
 for split in ['val','test']:
  for label in [0,1]:
   candidates=[];bad=0
   for ix in store.indices(split):
    row=store.render(int(ix),'dfs_state',tok)
    if int(store.arrays['label'][ix])!=label:continue
    if len(row.tokens)-1>4096:bad+=1;continue
    candidates.append((len(row.tokens),int(ix)))
   candidates.sort();chosen=np.unique(np.linspace(0,len(candidates)-1,9,dtype=int));assert len(chosen)==9
   for j in chosen:
    length,ix=candidates[int(j)];seq=store.render(ix,'dfs_state',tok).tokens[:-1];plan.append(dict(index=ix,split=split,label=label,length=length-1,sha256=hashlib.sha256(np.asarray(seq,dtype=np.int64).tobytes()).hexdigest()))
   excluded[split+str(label)]=dict(over_context=bad,eligible=len(candidates))
 save('plan',dict(queries=plan,excluded=excluded,selection='9 uniformly spaced lengths within each split/label; no output-based selection',dataset=str(store.root),fingerprint=store.fingerprint,precision='FP32',device='GPU0',scope='clean reference prefixes, not native generation'))
 bindings=[]
 for depth in [3,6,9,12]:
  for seed in [0,1]:
   name=f'L{depth}_s{seed}';run=SOURCE/f'L{depth}/s{seed}';cp=run/'checkpoints/step_01000000.pt';cfg=a.load_config([run/'resolved_config.yaml']);mt=a.Tokenizer.from_config(cfg);a.TOK=mt;state=torch.load(cp,map_location='cpu',weights_only=False);assert state['step']==1000000 and cfg.model.layers==depth and cfg.model.heads==1
   model=a.build_model(cfg.model,len(mt),mt.pad).eval().to(device);model.requires_grad_(False);model.load_state_dict(state['model']);del state
   bindings.append(dict(name=name,depth=depth,seed=seed,checkpoint=str(cp),sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),step=1000000,heads=1));save('models',bindings)
   with gzip.open(OUT/(name+'.events.jsonl.gz'),'wt') as f:
    for spec in plan:
     row=store.render(spec['index'],'dfs_state',mt);seq=row.tokens[:-1];assert hashlib.sha256(np.asarray(seq,dtype=np.int64).tobytes()).hexdigest()==spec['sha256'];P=row.prompt_len;recs=a.parse(seq,P,mt);roles,rids=a.metadata(seq,P,recs,mt);events=a.events(seq,P,recs)
     for ri,r in enumerate(recs):
      if ri and recs[ri-1]['action']=='PUSH':events.append(dict(phase='root_write_after_PUSH',q=r['start'],target=r['start']+1,ri=ri,sub=''))
     sampled=[]
     for phase in dict.fromkeys(e['phase'] for e in events):
      zz=[e for e in events if e['phase']==phase];sampled.extend(zz[int(i)] for i in np.unique(np.linspace(0,len(zz)-1,min(6,len(zz)),dtype=int)))
     cap={}
     def pre(m,args,out):cap['x']=out[0].clone()
     def att(m,args,out):cap['A']=out[0].clone()
     h=model.blocks[-2].register_forward_hook(pre);h2=model.blocks[-1].attn.register_forward_hook(att)
     with torch.inference_mode():
      log,ws=model(torch.tensor(seq,device=device)[None],return_attn=True);x=cap['x'];block=model.blocks[-1];na=model.lm_head(model.final_norm(x+block.ffn(block.norm2(x))));nf=model.lm_head(model.final_norm(x+cap['A']))
     h.remove();h2.remove();edges=np.array(seq[:P-4]).reshape(-1,3)
     for e in sampled:
      q=e['q'];ri=e['ri'];r=recs[ri];routes=a.routes(seq,P,recs,e);cur=r['stack'][-1];dest=[3*int(i)+2 for i in np.flatnonzero(edges[:,1]==cur)]
      for off in range(-3,4):routes['edge_offset_'+str(off)]=[p+off for p in dest if 0<=p+off<P-4]
      routes['successor_roots']=[rr['start'] for k,rr in enumerate(recs[:ri+1]) if k and recs[k-1]['action']=='PUSH' and recs[k-1]['visited'][-1]==seq[q]]
      routes['history_roots']=[rr['start'] for rr in recs[:ri]]
      routes['history_selected_candidates']=[rr['b']+1 for rr in recs[:ri] if rr['action']=='PUSH']
      prior=[rr for rr in recs[:ri] if rr['stack'][-1]==cur and rr['action']=='PUSH']
      if prior:
       for key,pos in [('old_PUSH',prior[-1]['c']+1),('old_argument',prior[-1]['c']+2)]:routes[key]=[pos]
      routes={k:[p for p in dict.fromkeys(v) if 0<=p<=q] for k,v in routes.items()};w=np.stack([z[0,0,q,:q+1].cpu().numpy() for z in ws]);g=a.groupmask(roles,rids,ri,q);pred=int(log[0,q].argmax());out=dict(model=name,**spec,phase=e['phase'],sub=e['sub'],q=q,record=ri+1,input=mt.name(seq[q]),next=mt.name(seq[q+1]),prediction=mt.name(pred),groups=[[float(z[g==j].sum()) for j in range(len(a.GROUPS))] for z in w],routes={k:w[:,v].sum(1).tolist() for k,v in routes.items()},top=[[dict(position=int(k),token=mt.name(seq[k]),role=a.ROLES[int(roles[k])],weight=float(z[k])) for k in np.argsort(-z)[:3]] for z in w],last=dict(no_attention_agrees=int(na[0,q].argmax())==pred,no_ffn_agrees=int(nf[0,q].argmax())==pred))
      f.write(json.dumps(out)+'\n')
     f.flush();print(json.dumps(dict(model=name,index=spec['index'],events=len(sampled))),flush=True);del ws,log,na,nf,cap
   del model;torch.cuda.empty_cache()
 save('COMPLETE',dict(models=len(bindings),queries_per_model=len(plan),identical_tokens=True,groups=a.GROUPS))
if __name__=='__main__':main()

