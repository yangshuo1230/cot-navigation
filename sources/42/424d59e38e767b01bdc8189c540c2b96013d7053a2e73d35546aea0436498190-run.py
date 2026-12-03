"""Matched N16/N24/N100 full-test first-error generation at 200k/400k/1M.

All checkpoints use identical FP32 greedy/cache/budget rules. Stop after the
first illegal sampled token or completed FOUND/EXHAUST record; never edit logits.
"""
import os,sys,json,gzip,hashlib,time
from pathlib import Path
from collections import Counter,defaultdict
os.environ['CUDA_VISIBLE_DEVICES']='0'
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified')
sys.path.insert(0,str(ROOT/'src'))
import torch
from cot_navigation.config import load_config
from cot_navigation.models.transformer import build_model
from cot_navigation.evaluation.rollout import _decode_step
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.data.dataset import ContextStore
from cot_navigation.protocols.trace_audit import validate_trace
import helpers as h
R=ROOT/'studies/depth_training_first_errors_20261106';R.mkdir(exist_ok=True)
def save(name,obj):(R/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
bindings=json.loads((ROOT/'studies/depth_attention_20261104/models.json').read_text())
cfg0=load_config([Path(bindings[0]['checkpoint']).parents[1]/'resolved_config.yaml'])
tok=Tokenizer.from_config(cfg0);h.tok=tok;h.bar=tok.id('|');h.semi=tok.id(';')
worlds={};plan=[]
for n in [16,24,100]:
    path=next(p for p in cfg0.train.scale_roots if f'_n{n}_' in p)
    store=ContextStore(ROOT/path);jobs=[]
    for ix in sorted(map(int,store.indices('test'))):
        nn=store.node_vocab_ids(ix,tok);edges=list(zip(store.arrays['edge_src'][ix].astype(int).tolist(),store.arrays['edge_dst'][ix].astype(int).tolist()))
        prompt=[]
        for u,v in edges:prompt.extend([tok.id('<EDGE>'),nn[u],nn[v]])
        s=nn[int(store.arrays['s_topo'][ix])];t=nn[int(store.arrays['t_topo'][ix])]
        prompt.extend([tok.id('<QUERY>'),s,t,h.bar])
        adj={v:[] for v in nn}
        for u,v in edges:adj[nn[u]].append(nn[v])
        seen={s};queue=[s]
        for u in queue:
            for v in adj[u]:
                if v not in seen:seen.add(v);queue.append(v)
        label=int(store.arrays['label'][ix]);assert int(t in seen)==label
        jobs.append(dict(index=ix,label=label,prompt=prompt,nodes=list(map(int,nn)),adj=adj))
    assert len(jobs)==512 and Counter(j['label'] for j in jobs)=={0:256,1:256}
    sig=hashlib.sha256(json.dumps([(j['index'],j['label'],j['prompt']) for j in jobs]).encode()).hexdigest()
    worlds[n]=jobs;plan.append(dict(nodes=n,dataset=str(store.root),fingerprint=store.fingerprint,queries=512,positive=256,negative=256,prompt_len=len(jobs[0]['prompt']),population_sha256=sig,indices=[j['index'] for j in jobs]))
save('plan',dict(scope='All full test512 per N16/N24/N100, same queries/prompts across all depths/seeds/checkpoints; no final answer evaluation',worlds=plan,steps=[200000,400000,1000000],precision='FP32 model/cache, TF32 disabled',device='GPU0',generation='Greedy unrestricted argmax; no teacher forcing, repairs, STOP injection or class restriction; stop on first CoT error/completed terminal; 4096 total tokens',reuse='All three checkpoints rerun at same precision; prior BF16 native results are not pooled',selection='All test queries, no output-dependent selection'))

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

summaries=[];checks=[];started=time.time()
for binding in bindings:
    run=Path(binding['checkpoint']).parents[1];cfg=load_config([run/'resolved_config.yaml'])
    model=build_model(cfg.model,len(tok),tok.pad).eval().cuda();model.requires_grad_(False)
    for step in [200000,400000,1000000]:
        cp=Path(binding['checkpoint']) if step==1000000 else run/'checkpoints'/f'stage_{step:08d}.pt'
        state=torch.load(cp,map_location='cpu',weights_only=False);assert state['step']==step
        sha=hashlib.sha256(cp.read_bytes()).hexdigest();model.load_state_dict(state['model']);del state
        if step==1000000:assert sha==binding['sha256']
        for n in [16,24,100]:
            name=f"{binding['name']}_{step}_N{n}";output=R/(name+'.json.gz');summary_file=R/(name+'.summary.json')
            if output.exists() and summary_file.exists():
                summaries.append(json.loads(summary_file.read_text()));continue
            jobs=worlds[n];context=dict(model=binding['name'],step=step,nodes=n);t0=time.time()
            traces,reasons=generate_first(model,jobs,context)
            risk=defaultdict(lambda:Counter(n=0,errors=0));rows=[]
            for j,trace,reason in zip(jobs,traces,reasons):
                error,complete=h.replay(j['prompt'],trace,j['nodes'],risk,j['label'])
                assert (error is not None)==(reason=='error') and complete==(reason=='terminal')
                if error:assert error['p']==len(j['prompt'])+len(trace)-1
                independent=validate_trace(trace,j['label'],'dfs_state',j['adj'],j['prompt'][-3],j['prompt'][-2],tok)
                if complete:assert independent['valid']
                else:assert not independent['valid']
                rows.append(dict(index=j['index'],label=j['label'],prompt=j['prompt'],trace=trace,first_error=error,complete=complete,budget=reason=='budget',forced_stop=False))
            # Validate actual cache argmax against an independent full-prefix
            # forward at both labels and the longest observed prefix.
            ids=list(dict.fromkeys([next(i for i,j in enumerate(jobs) if j['label']==y) for y in [0,1]]+[max(range(len(rows)),key=lambda i:len(rows[i]['trace']))]))
            forwards=[]
            for i in ids:
                row=rows[i];seq=row['prompt']+row['trace'][:-1]
                with torch.inference_mode():full=model(torch.tensor(seq,device='cuda')[None])[0]
                predicted=full[len(row['prompt'])-1:].argmax(-1).cpu().tolist()
                wrong=[p for p,(x,y) in enumerate(zip(predicted,row['trace'])) if x!=y]
                forwards.append(dict(index=row['index'],predictions=len(predicted),argmax_mismatches=wrong))
                assert not wrong,(name,forwards[-1])
                del full
            summary=dict(**context,depth=binding['depth'],seed=binding['seed'],checkpoint=str(cp),sha256=sha,population_sha256=next(w['population_sha256'] for w in plan if w['nodes']==n),precision='FP32',slices=h.summarize(rows),risks=[dict(axis=a,key=k,label=y,**v) for (a,k,y),v in risk.items()],seconds=time.time()-t0,full_prefix_checks=forwards)
            with gzip.open(output,'wt') as f:json.dump(dict(summary=summary,rows=rows),f)
            summary_file.write_text(json.dumps(summary,ensure_ascii=False))
            summaries.append(summary);checks.append(dict(**context,oracle_agrees=True,independent_replay_passed=True,full_forward_matches=True))
            save('summary',dict(scope='Matched full-test first CoT errors only; not final answers',cohorts=summaries));print(json.dumps(dict(**context,errors=summary['slices'][0]['first_errors'],categories=summary['slices'][0]['categories'],seconds=summary['seconds'],elapsed=time.time()-started)),flush=True)
    del model;torch.cuda.empty_cache()
save('COMPLETE',dict(cohorts=len(summaries),queries_per_cohort=512,trajectories=512*len(summaries),positive=256,negative=256,matched_precision=True,no_oracle_token_edits=True,full_forward_checks=sum(len(s['full_prefix_checks']) for s in summaries),minimum_full_forward_checks_per_cohort=min(len(s['full_prefix_checks']) for s in summaries),total_seconds=time.time()-started))
