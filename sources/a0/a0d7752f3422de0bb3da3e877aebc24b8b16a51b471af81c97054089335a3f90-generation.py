import json,time
from pathlib import Path
import torch
from cot_navigation.evaluation.rollout import _decode_step

def save(name,obj):
    (R/(name+".json")).write_text(json.dumps(obj,ensure_ascii=False,indent=2))

class OnlineOracle:
    def __init__(self,job):
        self.adj=job['adj'];self.target=job['prompt'][-2];self.stack=[job['prompt'][-3]];self.visited=self.stack[:];self.seen=set(self.stack);self.chosen=[];self.stage='stack';self.j=0;self.action=None;self.arg=None
    def consume(self,t):
        ns=set(self.adj[self.stack[-1]])-self.seen
        if self.stage in ['stack','visited']:
            vals=self.stack if self.stage=='stack' else self.visited
            allowed={vals[self.j]} if self.j<len(vals) else {h.bar}
        elif self.stage=='candidates':allowed=(ns-set(self.chosen)) or {h.bar}
        elif self.stage=='action':
            self.action='FOUND' if self.stack[-1]==self.target else 'PUSH' if ns else 'POP' if len(self.stack)>1 else 'EXHAUST'
            allowed={tok.id('<'+self.action+'>')}
        elif self.stage=='argument':allowed={self.chosen[0]}
        else:allowed={h.semi}
        if t not in allowed:return 'error'
        if self.stage in ['stack','visited']:
            if t==h.bar:self.stage='visited' if self.stage=='stack' else 'candidates';self.j=0;self.chosen=[]
            else:self.j+=1
        elif self.stage=='candidates':
            if t==h.bar:self.stage='action'
            else:self.chosen.append(t)
        elif self.stage=='action':self.stage='argument' if self.action=='PUSH' else 'semicolon'
        elif self.stage=='argument':self.arg=t;self.stage='semicolon'
        else:
            if self.action=='PUSH':self.stack.append(self.arg);self.visited.append(self.arg);self.seen.add(self.arg)
            elif self.action=='POP':self.stack.pop()
            else:return 'terminal'
            self.stage='stack';self.j=0;self.chosen=[];self.arg=None
        return None

@torch.inference_mode()
def generate_first(model,jobs,context):
    # One common full-population batch avoids padding and keeps the same batch
    # rule at every checkpoint. Compact only after rows finish, as native decode.
    B=len(jobs);P=len(jobs[0]['prompt']);device=next(model.parameters()).device
    inputs=torch.tensor([j['prompt'] for j in jobs],device=device)
    cache=model.new_cache(B,device,torch.float32)
    positions=torch.arange(P,device=device).expand(B,-1)
    logits=model(inputs,positions=positions,cache=cache,cache_mode='prefill')[:,-1,:]
    cache.lengths.fill_(P);cache.valid_length=P
    live=list(range(B));oracles=[OnlineOracle(j) for j in jobs];traces=[[] for j in jobs];reasons=[None]*B
    for offset in range(model.max_seq_len-P):
        picked=logits.argmax(-1).tolist();keep=[];feed=[]
        for local,i in enumerate(live):
            t=picked[local];traces[i].append(t);reason=oracles[i].consume(t)
            if reason:reasons[i]=reason
            elif offset+1==model.max_seq_len-P:reasons[i]='budget'
            else:keep.append(local);feed.append(t)
        if offset%200==0:save('progress',dict(**context,decoded=offset+1,active=len(keep),finished=B-len(keep),updated_utc=time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime())))
        if not keep:break
        if len(keep)!=len(live):cache.select_batch(torch.tensor(keep,device=device));live=[live[k] for k in keep]
        cache.valid_length=P+offset
        logits=_decode_step(model,cache,torch.tensor(feed,device=device)[:,None],'fp32')
    del cache,logits
    return traces,reasons
