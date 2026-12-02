"""Targeted L10 history-source intervention for query50667/q806."""
from pathlib import Path
import sys,json
R=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified/studies/early_stop_stack_20261107');sys.path.insert(0,str(R));import run as study
a,torch,np=study.a,study.torch,study.np
def main():
 torch.set_num_threads(2);selection=json.loads((R/'selection.json').read_text());cp=Path(selection['binding']['checkpoint']);cfg=a.load_config([cp.parent.parent/'resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg);model=a.build_model(cfg.model,len(tok),tok.pad).eval().cuda();model.requires_grad_(False);model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model']);d=json.loads((R/'explorer/L12_s1_50667.json').read_text());q=806;seq=d['raw_ids'][:q+1];y=d['raw_ids'][q+1];target=245;assert d['labels'][q+1]=='N30';cap={}
 def att(m,args,out):cap['A']=out[0][0,q].clone()
 def qkv(m,args,out):cap['V']=out[0].reshape(len(seq),3,128)[:,2].clone()
 hs=[model.blocks[9].attn.register_forward_hook(att),model.blocks[9].attn.qkv.register_forward_hook(qkv)]
 with torch.inference_mode():base,W=model(torch.tensor(seq,device='cuda')[None],return_attn=True)
 for h in hs:h.remove()
 assert int(base[0,q].argmax())==y
 V=cap['V'];w=W[9][0,0,q];old=cap['A'];pr=model.blocks[9].attn.proj.weight;bad=[759,727];good=791;rows=[];keyrows=[]
 for k in [*bad,good]:
  w8,j=W[7][0,0,k].max(0);j=int(j);keyrows.append(dict(position=k,token=d['labels'][k],record=d['info'][k]['record']+1,L10_weight=float(w[k]),L8_source=j,L8_source_token=d['labels'][j],L8_weight=float(w8)))
 def project(x):return torch.nn.functional.linear(x,pr)
 def check(condition,delta):
  def patch(m,args,out):z=out[0].clone();z[0,q]=old+delta;return z,out[1]
  h=model.blocks[9].attn.register_forward_hook(patch)
  with torch.inference_mode():log,_=model(torch.tensor(seq,device='cuda')[None],return_attn=True)
  h.remove();p=log[0,q].softmax(-1);pred=int(p.argmax());rows.append(dict(condition=condition,prediction_id=pred,prediction=d['labels'][d['raw_ids'].index(pred)] if pred in d['raw_ids'] else tok.name(pred),legal=pred==target,prob_correct=float(p[target]),prob_wrong=float(p[y]),delta_norm=float(delta.norm())))
 check('sham',old*0)
 with torch.inference_mode():
  delbad=-project((w[bad,None]*V[bad]).sum(0));delgood=-project(w[good]*V[good]);swap=project((w[bad,None]*(V[good]-V[bad])).sum(0))
  check('delete_both_N30_history_sources',delbad);check('delete_N31_history_source',delgood)
  for k in bad:check('delete_history_'+str(k),-project(w[k]*V[k]))
  check('replace_N30_history_values_with_N31',swap);check('replace_N31_history_value_with_N30',project(w[good]*(V[759]-V[good])))
  for i in range(8):
   z=torch.tensor(np.random.default_rng(20261107+i).normal(size=old.shape),device=old.device,dtype=old.dtype);z/=z.norm();check('delete_norm_random_'+str(i),z*delbad.norm());check('replace_norm_random_'+str(i),z*swap.norm())
 assert rows[0]['prediction_id']==y
 study.save('stack_sources',dict(index=50667,q=q,source_analysis='Exploratory same-query historical source choice after inspecting original attention. Only L10 recipient value sum edited; K/Q and history unchanged; full GPU replay downstream.',keys=keyrows,rows=rows,correct='N31',wrong='N30'))
 print([(r['condition'],r['prediction'],round(r['prob_correct'],3)) for r in rows[:7]])
if __name__=='__main__':main()
