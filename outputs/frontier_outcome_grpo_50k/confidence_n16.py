import json,random,sys,gzip
from pathlib import Path
import torch
from frontier_outcome_grpo import POOLS,ContextStore,Tokenizer,TransformerLM,query,allowed,parents_of
from frontier_pair_sft import demonstration,frontier_at
from dfs_warm_rl import probe_logp

arm=sys.argv[1];out=Path('outputs/frontier_outcome_grpo_50k')/arm
explicit=arm.endswith('explicit');depth=int(arm.split('_')[0][1:])
tok=Tokenizer(256,enable_stop=True);store=ContextStore(POOLS[16]);panel=[]
for i in store.indices('test'):
    q=query(store,int(i),tok)
    trace=demonstration(q,tok,random.Random(q.index),random.Random(321+q.index),explicit)
    ps=parents_of(q);done=set()
    for j,t in enumerate(trace):
        h=trace[:j];legal=allowed(q,h,tok,explicit,ps)
        assert t in legal
        if not h:k='start'
        elif h[-1]==q.dst:k='yes'
        elif not frontier_at(q,set(h)):k='no'
        elif legal=={q.dst}:k='goal'
        elif not(q.adj[h[-1]]-set(h)):k='dead'
        else:k='expand'
        if k in done:continue
        done.add(k);panel.append((q,h,legal,k))
rows=[]
for role,ck in [('sft',Path(json.loads((out/'config.json').read_text())['parent'])),('rl',out/'grpo_50000.pt')]:
    m=TransformerLM(len(tok),depth,1,128,512,4096,dropout=0).cuda().eval()
    m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['model']);m.to(torch.bfloat16)
    with torch.no_grad():
        for off in range(0,len(panel),32):
            sub=panel[off:off+32];lp,mask=probe_logp(m,sub,tok);p=lp.exp()
            prob,idx=p.max(-1);ok=mask.gather(1,idx[:,None]).flatten()
            values=torch.stack([prob,-(p*lp).sum(-1),(p*mask).sum(-1),ok.float()],1).cpu().tolist()
            for j,((q,h,opt,k),v) in enumerate(zip(sub,values)):
                if role=='sft':rows.append(dict(id=q.index,pos=len(h),kind=k,nlegal=len(opt),sft=v))
                else:rows[off+j]['rl']=v
    del m
(out/'confidence_n16.json.gz').write_bytes(gzip.compress(json.dumps(dict(fields=['top1','entropy_nats','legal_mass','legal_top1'],rows=rows)).encode()))
