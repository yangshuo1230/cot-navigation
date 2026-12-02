"""All-position top-16 attention rows for six measured error examples.

No training. Exact frozen QK softmax; residual links are architectural only.
"""
from common import *
from cot_navigation.data.scale_prepared import identity,cache_path
from cot_navigation.models.attention import apply_rope
import math
CASES=[('native',50733,925,'候选未列完却重复'),('native',50700,2123,'候选尚未输出却结束'),('reference',50906,2357,'旧栈未抄完就提前追加'),('reference',50894,3915,'visited历史接续混读'),('reference',50821,3981,'stack应结束却重复'),('native',50777,1308,'空候选泄漏已访问后继')]
def main():
 cfg,tok,store,model,sha=setup();outdir=R/'traces';outdir.mkdir(exist_ok=True);diagnostics=json.load(gzip.open(R/'diagnostics.json.gz','rt'));native={r['index']:r for r in read(R/'native_rollouts.json')};jobs={j['index']:j for j in read(R/'plan.json')['jobs']};Z=np.load(cache_path(store,identity(store,cfg,tok)));tokens=Z['tokens'];off=Z['offsets'];qo=Z['query_offsets'];fields=Z['fields'];manifest=[];checks=[]
 for mode,ix,q,title in CASES:
  error=next(d for d in diagnostics if d['mode']==mode and d['index']==ix and d['q']==q);control=error['control'];cq=control['q'] if control else None;end=max(q,cq if cq is not None else q)+1
  if mode=='native':full=native[ix]['tokens'];P=native[ix]['prompt_len']
  else:ri=int(qo[ix]+jobs[ix]['variant']);full=tokens[off[ri]:off[ri+1]].tolist();P=int(fields[ri,0])
  ids,adj=environment(store,ix,tok);o=oracle(full,P,adj,full[P-3],full[P-2],tok);seq=full[:end];info=o['info'][:end];assert len(info)==end;names={v:f'N{i+1:02d}' for i,v in enumerate(ids)};labels=[names.get(t,tok.name(t).strip('<>')) for t in seq];cap={};hooks=[]
  for li,block in enumerate(model.blocks):
   def grab(mod,args,result,li=li):cap[li]=result.detach()
   hooks.append(block.attn.qkv.register_forward_hook(grab))
  with torch.inference_mode():logits=model(torch.tensor(seq,device='cuda')[None])[0]
  for h in hooks:h.remove()
  assert int(logits[q].argmax())==error['prediction']
  if control:assert int(logits[cq].argmax())==control['prediction']
  layers=[];pp=torch.arange(end,device='cuda')[None]
  for li in range(6):
   qkv=cap[li][0].reshape(end,3,1,128)
   with torch.inference_mode():
    Q=apply_rope(qkv[:,0].transpose(0,1)[None],pp,10000.);K=apply_rope(qkv[:,1].transpose(0,1)[None],pp,10000.);rows=[]
    for begin in range(0,end,192):
     stop=min(end,begin+192);score=Q[:,:,begin:stop]@K.transpose(-2,-1)/math.sqrt(128);score.masked_fill_(torch.arange(end,device='cuda')[None,None,None,:]>torch.arange(begin,stop,device='cuda')[None,None,:,None],-torch.inf);A=score.softmax(-1)[0,0];w,pos=A.topk(min(16,end),dim=-1);pos=pos.cpu().numpy();w=w.cpu().numpy()
     for j in range(stop-begin):
      p=begin+j;valid=(pos[j]<=p)&(w[j]>0);kk=pos[j][valid];vv=w[j][valid];assert float(vv.sum())<=1.00001;rows.append([kk.astype(int).tolist(),np.round(vv.astype(float),7).tolist()])
    layers.append(rows)
   measured=error['top'][li][0];saved=layers[li][q];assert saved[0][0]==measured['p'];difference=abs(saved[1][0]-measured['weight']);assert difference<2e-5;checks.append(dict(mode=mode,index=ix,q=q,layer=li+1,top1_match=True,max_top1_difference=difference))
  records=a.parse(seq,P,tok);rdata=[dict(record=i,start=r['start'],end=r['end'],a=r['a'],b=r['b'],c=r['c'],stack=[names.get(t,tok.name(t)) for t in r['stack']],visited=[names.get(t,tok.name(t)) for t in r['visited']],candidates=[names.get(t,tok.name(t)) for t in r['candidates']],action=r['action'],argument=names.get(r['argument'],tok.name(r['argument'])) if r['argument'] is not None else None) for i,r in enumerate(records)]
  def endpoint(d):
   if d is None:return None
   ev=next(e for e in o['events'] if e['q']==d['q']);routes=features(ev,full,P);return dict(q=d['q'],prediction=d['prediction'],prediction_name=names.get(d['prediction'],tok.name(d['prediction'])),expected=d['expected'],expected_names=[names.get(t,tok.name(t)) for t in d['expected']],phase=d['phase'],routes=routes,record=d['record'])
  data=dict(title=title,index=ix,mode=mode,sha256=sha,prompt_len=P,labels=labels,raw_ids=seq,info=info,records=rdata,layers=layers,error=endpoint(error),control=endpoint(control),top_k=16,direction='attention arrows go from L(l-1) source to Ll receiver; exploration walks upstream',residual='dashed edges are architecture, carry no attention score and no causal attribution',ffn='node is complete block output including FFN; attention chains alone do not measure content attribution',future='error mode never exposes sources after its receiver; later offline control has its own causal prefix')
  filename=f'{mode}_{ix}_{q}.json';raw=json.dumps(data,ensure_ascii=False,allow_nan=False).encode();(outdir/filename).write_bytes(raw);(outdir/(filename+'.gz')).write_bytes(gzip.compress(raw));manifest.append(dict(title=title,mode=mode,index=ix,q=q,control_q=cq,file='/base6_error_patterns_20261105/traces/'+filename,compressed='/base6_error_patterns_20261105/traces/'+filename+'.gz',rows=6*end,bytes=len(raw)));print(json.dumps(manifest[-1],ensure_ascii=False),flush=True);del cap,logits,layers
 save('trace_manifest',dict(cases=manifest,checks=checks,sha256=sha,top_k=16,all_checks_pass=True));save('TRACE_COMPLETE',dict(cases=len(manifest),attention_rows=sum(c['rows'] for c in manifest),validated_layers=len(checks),all_frozen=True))
if __name__=='__main__':main()
