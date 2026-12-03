import json,random,sys
from collections import Counter
from pathlib import Path
from frontier_outcome_grpo import *
from frontier_pair_sft import demonstration,frontier_at,moves,greedy

def analyze(q,seq,tok,ex):
    parents=parents_of(q);h=[];counts=Counter();pending=False;ever=False
    for t in seq:
        legal=allowed(q,h,tok,ex,parents)
        if h and h[-1]!=q.dst and frontier_at(q,set(h)) and not(q.adj[h[-1]]-set(h)) and q.dst not in frontier_at(q,set(h)) and not ever:
            ever=True;pending=True;counts['dead']=1
        if h and legal=={q.dst}:
            counts['goal_available']+=1
            counts['goal_chosen']+=int(t==q.dst)
        ok=t in legal
        if not h:counts['start']=int(ok)
        if not ok:break
        if t in (tok.no,tok.yes):
            counts['joint']=1
            if q.label:
                counts['positive']=1
                counts['path_positive']=int(all(b in q.adj[a] for a,b in zip(h,h[1:])) and len(h)==len(set(h)))
                counts['positive_after_recovery']=counts['recover']
            break
        if pending and t not in h:
            counts['recover']=1;pending=False
        if h and t not in h and t not in q.adj[h[-1]]:counts['offpath_new']+=1
        h.append(t)
    return counts

arm=sys.argv[1];out=Path('outputs/frontier_outcome_grpo_50k')/arm
ex=arm.endswith('explicit'); depth=int(arm.split('_')[0][1:]);tok=Tokenizer(256,enable_stop=True)
s=ContextStore(POOLS[16]);qs=[query(s,int(i),tok) for i in s.indices('test')]
fixed=[]
for q in qs:
    ref=demonstration(q,tok,random.Random(q.index),random.Random(321+q.index),ex)
    for i in range(1,len(ref)-1):
        h=ref[:i];seen=set(h);fr=frontier_at(q,seen)
        if fr and q.dst not in (fr|seen) and not(q.adj[h[-1]]-seen):
            fixed.append((q,h));break
outdata={}
for role,ck in [('sft',Path(json.loads((out/'config.json').read_text())['parent'])),('rl',out/'grpo_50000.pt')]:
    m=TransformerLM(len(tok),depth,1,128,512,4096,dropout=0).cuda().eval()
    m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['model']);m.to(torch.bfloat16)
    dec=Decoder(m,tok);rows=[]
    for i in range(0,len(qs),64):
        sub=qs[i:i+64];seq,_=rollout(dec,sub,True)
        for q,t in zip(sub,seq):rows.append([q.index,dict(analyze(q,t,tok,ex))])
    refrows=json.loads((out/('test_n16_'+('00000' if role=='sft' else '50000')+'.json')).read_text())['rows']
    assert all((i,bool(r.get('joint')))==(b['index'],b['joint']) for (i,r),b in zip(rows,refrows))
    wins=[]
    for i in range(0,len(fixed),32):
        sub=fixed[i:i+32];sts,_=greedy(m,sub,tok,ex,128)
        wins.extend([q.index,st=='recovered'] for (q,h),st in zip(sub,sts))
    total=Counter()
    for _,r in rows:total.update(r)
    print(arm,role,dict(total),len(wins),sum(x[1] for x in wins),flush=True)
    outdata[role]=dict(rows=rows,fixed=wins,counts=dict(total))
    del dec,m
(out/'behavior_n16_50k.json').write_text(json.dumps(outdata))

