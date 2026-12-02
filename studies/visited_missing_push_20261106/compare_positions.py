"""Describe the actual events behind the original attention-defined subsets."""
import sys, json, hashlib, os
from pathlib import Path
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified')
sys.path.insert(0,str(ROOT/'studies/dfs_attention_lifecycle_20261030'))
import analyze as a
os.environ['CUDA_VISIBLE_DEVICES']='0'
import torch
R=ROOT/'studies/visited_missing_push_20261106'
def main():
 torch.set_num_threads(2);plan=json.loads((R/'plan.json').read_text());binding=plan['model'];cp=Path(binding['checkpoint']);assert hashlib.sha256(cp.read_bytes()).hexdigest()==binding['sha256']
 cfg=a.load_config([cp.parent.parent/'resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg);a.TOK=tok
 model=a.build_model(cfg.model,len(tok),tok.pad).eval().cuda();model.requires_grad_(False);model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model']);store=a.ContextStore(ROOT/cfg.data.root);out=[]
 for spec in plan['queries']:
  ix=spec['index'];jobs=[e for e in plan['receiver_positions'] if e['index']==ix]
  if not jobs:continue
  d=store.render(ix,'dfs_state',tok);seq=d.tokens[:-1];recs=a.parse(seq,d.prompt_len,tok);roles,rids=a.metadata(seq,d.prompt_len,recs,tok);source=seq[d.prompt_len];first=next(r for r in recs if r['action']=='PUSH');first_arg=first['c']+2
  with torch.inference_mode():_,ws=model(torch.tensor(seq,device='cuda')[None],return_attn=True)
  for e in jobs:
   q=e['q'];ri=e['record']-1;r=recs[ri];offset=q-r['a']-1;vp=e['correct_argument'];roots=[z['start'] for z in recs[:ri+1]]
   item=dict(index=ix,label=spec['label'],q=q,record=ri+1,input=tok.name(seq[q]),target=tok.name(seq[q+1]),source=tok.name(source),offset=offset,visited_length=len(r['visited']),is_second_visited_node=offset==0,input_is_source=seq[q]==source,target_is_first_PUSH=seq[q+1]==first['argument'],first_PUSH_argument=first_arg,correct_argument=vp,pattern_supported=e['pattern_supported'])
   for layer in [10,12]:
    w=ws[layer-1][0,0,q].cpu();top=w.topk(6);item['L'+str(layer)]=dict(root_mass=float(w[roots].sum()),self_mass=float(w[q]),correct_argument_mass=float(w[vp]),first_PUSH_mass=float(w[first_arg]),top=[dict(position=int(k),token=tok.name(seq[k]),role=a.ROLES[int(roles[k])],record=int(rids[k])+1,weight=float(w[k])) for k in top.indices])
   out.append(item)
  del ws
 (R/'position_routes.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print('positions',len(out),'second',sum(r['is_second_visited_node'] for r in out))
if __name__=='__main__':main()
