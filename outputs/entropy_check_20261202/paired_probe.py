import json,random,sys
from pathlib import Path
from collections import Counter
import torch
from frontier_outcome_grpo import POOLS,ContextStore,Tokenizer,TransformerLM,query,allowed,parents_of,rollout,Decoder,score
from frontier_pair_sft import demonstration,frontier_at,greedy
from dfs_warm_rl import probe_logp
arm,step=sys.argv[1:3];ex=arm.endswith('explicit');depth=int(arm.split('_')[0][1:])
tok=Tokenizer(256,enable_stop=True)
result={}
for n,path in POOLS.items():
 s=ContextStore(path);qs=[query(s,int(i),tok) for i in s.indices('test')]
 probes=[];dead=[]
 if n in (16,32):
  for q in qs:
   ref=demonstration(q,tok,random.Random(q.index),random.Random(321+q.index),ex)
   ps=parents_of(q);done=set()
   for j in range(len(ref)):
    h=ref[:j];legal=allowed(q,h,tok,ex,ps)
    if not h:k='start'
    elif h[-1]==q.dst:k='yes'
    elif not frontier_at(q,set(h)):k='no'
    elif legal=={q.dst}:k='goal'
    elif not(q.adj[h[-1]]-set(h)):k='dead'
    else:k='expand'
    if k in done:continue
    done.add(k);probes.append((q,h,legal,k))
    if k=='dead':dead.append((q,h))
 for role,folder in [('base','frontier_outcome_grpo_50k'),('entropy','__COT_PRIVATE_TEXT_00000__')]:
  ck=Path('outputs')/folder/arm/f'grpo_{int(step):05}.pt'
  m=TransformerLM(len(tok),depth,1,128,512,4096,dropout=0).cuda().eval()
  m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['model']);m.to(torch.bfloat16)
  dec=Decoder(m,tok);a={};wins=[];rec=[]
  with torch.no_grad():
   for i in range(0,len(qs),64):
    sub=qs[i:i+64];seq,_=rollout(dec,sub,True)
    wins.extend(q.index for q,t in zip(sub,seq) if score(q,t,tok,ex)[0])
   for i in range(0,len(probes),32):
    sub=probes[i:i+32];lp,mask=probe_logp(m,sub,tok);p=lp.exp()
    prob,idx=p.max(1);ok=mask.gather(1,idx[:,None]).flatten()
    vals=torch.stack([prob,-(p*lp).sum(1),(p*mask).sum(1),ok.float(),((~ok)&(prob>=.9)).float()],1).tolist()
    for (_,_,_,k),v in zip(sub,vals):a.setdefault(k,[]).append(v)
   for i in range(0,len(dead),32):
    sub=dead[i:i+32];sts,_=greedy(m,sub,tok,ex,128)
    rec.extend(q.index for (q,h),st in zip(sub,sts) if st=='recovered')
  result[f'{n}_{role}']=dict(wins=wins,recovered=rec,dead=len(dead),prefix={k:[sum(c)/len(c) for c in zip(*vs)] for k,vs in a.items()})
  del dec,m
(Path(sys.argv[3])/f'{arm}_{step}.json').write_text(json.dumps(result))

