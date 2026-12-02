"""Probability distributions on existing natural prefixes, without regeneration.

Cached teacher-forced replay preserves the original fixed batch and validates
argmaxes and saved onset anchors. Legal labels use a linear-time DFS prefix
machine, cross-checked against the public semantic replay oracle.
"""
import argparse
from collections import defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES']='0';os.environ['WANDB_MODE']='disabled'
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TORCHINDUCTOR_COMPILE_THREADS']:
    os.environ.setdefault(key,'2')
import numpy as np
import torch
from error_logit_margin import ROOT,load_model,graph,legal_tokens,read,write
from cot_navigation.models.compiled_inference import CompiledInference
from cot_navigation.evaluation.rollout import pad_rows,_gather_row,_autocast,_decode_step
from cot_navigation.experiments.artifacts import atomic_json,sha_file

SOURCE=ROOT/'outputs/analysis/error_logit_margin/legacy6_full_exact_b128_20261104'
OUT=ROOT/'outputs/analysis/error_logit_margin/legacy6_probability_distribution_20261104'
METRICS=['p_correct_sum','p_correct_max','p_wrong_max','p_wrong_sum','logit_margin','p_generated']
PROB_EDGES=np.linspace(0,1,1001)
MARGIN_EDGES=np.linspace(-24,24,961)
FIELDS=['frontier','visited','candidate','action']


def prefix_labels(row,g,tok):
    """Advance ONLY a verified clean prefix; include but do not consume onset.

    Visited/candidate order is free, stack order and PUSH priority are strict.
    MISTAKE is excluded from navigation choices, with clean cancellations
    explicitly censored as control rather than falsely called first errors.
    """
    adj,src,dst=g;stack=[src];visited={src};field=0;seq=[];candidate=[];action=[]
    bar,semi=tok.id('|'),tok.id(';');mistake=tok.stoi.get('<MISTAKE>',-1)
    stop=tok.stoi.get('<STOP>',-2);terminal=False;labels=[];excluded=defaultdict(int)
    tau=row['first']['token']-1 if row['first'] else len(row['trace'])
    for pos,natural in enumerate(row['trace']):
        if pos>tau:break
        if natural==stop:excluded['stop_token']+=1;break
        if terminal:
            excluded['no_DFS_continuation_after_terminal']+=1;break
        current=stack[-1];eligible=set(adj[current])-visited
        if field==0:
            allowed=[stack[len(seq)]] if len(seq)<len(stack) else [bar]
        elif field==1:
            remaining=visited-set(seq);allowed=sorted(remaining) if remaining else [bar]
        elif field==2:
            remaining=eligible-set(seq);allowed=sorted(remaining) if remaining else [bar]
        elif not action:
            wanted='<FOUND>' if current==dst else '<PUSH>' if eligible else '<POP>' if len(stack)>1 else '<EXHAUST>'
            allowed=[tok.id(wanted)]
        elif action==[tok.id('<PUSH>')]:allowed=[candidate[0]]
        else:allowed=[semi]
        cancellation=(field==3 and not action and natural==mistake)
        if cancellation:
            excluded['clean_MISTAKE_control']+=1
        else:
            correct=natural in allowed
            assert correct==(pos<tau),(row['query'],pos,row['first'],field,allowed,natural)
            role='node' if any(tok.node_lo<=a<tok.node_lo+tok.n_node_tokens for a in allowed) else 'boundary' if allowed in ([bar],[semi]) else 'operator'
            labels.append(dict(position=pos,field=FIELDS[field],role=role,correct=correct,allowed=allowed))
        if pos==tau:break
        if field<3:
            if natural==bar:
                if field==2:candidate=list(seq)
                field+=1;seq=[]
            else:seq.append(natural)
        elif natural==semi:
            if action==[mistake]:pass
            elif action[0]==tok.id('<PUSH>'):
                stack.append(action[1]);visited.add(action[1])
            elif action[0]==tok.id('<POP>'):stack.pop()
            else:terminal=True
            field=0;seq=[];candidate=[];action=[]
        else:action.append(natural)
    old={s['position']:s for s in row['sites']}
    for label in labels:
        if label['position'] in old:
            assert set(label['allowed'])==set(old[label['position']]['legal_tokens'])
    return labels,dict(excluded)


def add_hist(aggregate,key,values,mistake_p,stop_p):
    if not len(values):return
    item=aggregate.setdefault(key,dict(n=0,queries=0,metrics={},mistake_p_sum=0.,stop_p_sum=0.))
    item['n']+=len(values);item['queries']+=1
    item['mistake_p_sum']+=float(mistake_p.sum());item['stop_p_sum']+=float(stop_p.sum())
    for j,name in enumerate(METRICS):
        vv=values[:,j];edges=MARGIN_EDGES if name=='logit_margin' else PROB_EDGES
        hist=np.histogram(np.clip(vv,edges[0],edges[-1]),edges)[0]
        metric=item['metrics'].setdefault(name,dict(hist=np.zeros(len(edges)-1,np.int64),
            query_hist=np.zeros(len(edges)-1,np.float64),sum=0.,query_mean_sum=0.,min=float('inf'),max=-float('inf'),below=0,above=0))
        metric['hist']+=hist;metric['query_hist']+=hist/len(values)
        metric['sum']+=float(vv.sum());metric['query_mean_sum']+=float(vv.mean())
        metric['min']=min(metric['min'],float(vv.min()));metric['max']=max(metric['max'],float(vv.max()))
        metric['below']+=int((vv<edges[0]).sum());metric['above']+=int((vv>edges[-1]).sum())


@torch.inference_mode()
def replay_batch(am,model,rows,prompts,labels):
    batch=len(rows);width=max((ls[-1]['position']+1 for ls in labels if ls),default=0)
    if not width:return [np.empty((0,10),np.float32) for _ in rows],dict(n=0,matches=0,anchor_n=0,anchor_max_abs=0.)
    vocab=len(am.tok);mask=np.zeros((width,batch,vocab),bool)
    valid=np.zeros((width,batch),bool);feed=np.full((width,batch),am.tok.pad,np.int64)
    active=np.zeros((width,batch),bool)
    for i,(r,ls) in enumerate(zip(rows,labels)):
        n=min(width,len(r['trace']));feed[:n,i]=r['trace'][:n];active[:n,i]=True
        for lab in ls:
            t=lab['position'];mask[t,i,lab['allowed']]=True;valid[t,i]=True
    masks=torch.as_tensor(mask,device=am.device);feeds=torch.as_tensor(feed,device=am.device)
    active_masks=torch.as_tensor(active,device=am.device)
    tokens,lengths=pad_rows(prompts,am.tok.pad,am.device)
    cache=model.new_cache(batch,am.device,torch.bfloat16)
    with _autocast(am.device,'bf16'):
        pos=torch.arange(tokens.shape[1],device=am.device).expand(batch,-1)
        first=model(tokens,positions=pos,cache=cache,cache_mode='prefill')
    cache.lengths.copy_(lengths);cache.valid_length=tokens.shape[1]
    z=_gather_row(first,lengths-1);del first
    columns=[]
    for t in range(width):
        zz=z.float();prob=zz.softmax(-1);allowed=masks[t]
        best_c=zz.masked_fill(~allowed,-float('inf')).max(-1).values
        best_w=zz.masked_fill(allowed,-float('inf')).max(-1).values
        lognorm=zz.logsumexp(-1)
        mass=prob.masked_fill(~allowed,0).sum(-1)
        mistake=prob[:,am.tok.id('<MISTAKE>')] if '<MISTAKE>' in am.tok.stoi else torch.zeros_like(mass)
        stopp=prob[:,am.tok.id('<STOP>')] if '<STOP>' in am.tok.stoi else torch.zeros_like(mass)
        gen=prob.gather(1,feeds[t].unsqueeze(1)).squeeze(1)
        columns.append(torch.stack([mass,(best_c-lognorm).exp(),(best_w-lognorm).exp(),1-mass,
            best_c-best_w,gen,zz.argmax(-1).float(),mistake,stopp],-1))
        if t+1<width:
            cache.valid_length=max(len(p)+t for i,p in enumerate(prompts) if active[t,i])
            z=_decode_step(model,cache,feeds[t].unsqueeze(1),'bf16',active_masks[t])
    all_values=torch.stack(columns).cpu().numpy();result=[]
    audit=dict(n=0,matches=0,anchor_n=0,anchor_max_abs=0.)
    for i,(r,ls) in enumerate(zip(rows,labels)):
        positions=[l['position'] for l in ls]
        vv=all_values[positions,i].copy();result.append(vv)
        if not len(ls):continue
        natural=np.asarray([r['trace'][p] for p in positions])
        matches=vv[:,6].astype(np.int64)==natural
        audit['n']+=len(ls);audit['matches']+=int(matches.sum())
        assert matches.all(),(am.entry['id'],r['query'],np.asarray(positions)[~matches][:5].tolist())
        anchor={s['position']:s for s in r['sites']}
        for j,p in enumerate(positions):
            if p in anchor:
                delta=abs(float(vv[j,0])-anchor[p]['legal_mass'])
                audit['anchor_n']+=1;audit['anchor_max_abs']=max(audit['anchor_max_abs'],delta)
                assert delta<2e-5,(r['query'],p,delta)
    return result,audit


def run_one(path):
    data=read(path);assert data['complete'];m=data['identity']['model']
    dest=OUT/'results'/(m['id']+'.json.gz')
    if dest.exists() and read(dest)['complete']:return
    am=load_model(m);assert am.checkpoint['sha256']==data['identity']['checkpoint']['sha256']
    assert am.store.fingerprint==data['identity']['fingerprint']
    rows=data['rows'];batch=data['identity']['batch'];assert batch==128
    identity=dict(model=m,checkpoint=am.checkpoint,source_sha256=sha_file(path),schema='prefix_distribution_v1')
    cached=read(dest) if dest.exists() else None
    if cached:assert cached['identity']==identity
    aggregate={};audits=[];excluded=defaultdict(int);done=0;started=time.time()
    # Histograms are small and cheap; restart this one model if interrupted.
    compiled=CompiledInference(am.model).eval()
    for start in range(0,len(rows),batch):
        rr=rows[start:start+batch];ll=[]
        for r in rr:
            g=graph(am,r['query']);labels,exc=prefix_labels(r,g,am.tok);ll.append(labels)
            for k,v in exc.items():excluded[k]+=v
            # Independent semantic-oracle spot checks on correct positions.
            if labels and r['query']%16==0:
                for lab in [labels[0],labels[len(labels)//2],labels[-1]]:
                    assert set(lab['allowed'])==set(legal_tokens(r['trace'][:lab['position']],g,am.tok))
        vv,audit=replay_batch(am,compiled,rr,[am.example(r['query'],'test').prompt for r in rr],ll)
        audits.append(audit)
        for r,ls,values in zip(rr,ll,vv):
            scopes=defaultdict(list)
            for j,lab in enumerate(ls):
                for scope in ['all','field:'+lab['field'],'role:'+lab['role']]:
                    scopes['all',scope].append(j)
                    scopes['correct' if lab['correct'] else 'error',scope].append(j)
            for (condition,scope),ix in scopes.items():
                v=values[ix]
                add_hist(aggregate,f"{r['label']}|{condition}|{scope}",v[:,:6],v[:,7],v[:,8])
        done+=len(rr);print('DISTRIBUTION',m['id'],done,len(rows),'positions',sum(x['n'] for x in audits),'seconds',round(time.time()-started),flush=True)
        del vv,ll;gc.collect()
    serial={}
    for key,item in aggregate.items():
        for mm in item['metrics'].values():
            mm['hist']=mm['hist'].tolist();mm['query_hist']=mm['query_hist'].tolist()
        serial[key]=item
    write(dest,dict(identity=identity,complete=True,aggregate=serial,audits=audits,excluded=dict(excluded),elapsed=time.time()-started))
    del am,compiled;gc.collect();torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');a=p.parse_args()
    os.chdir(ROOT)
    if a.self_test:
        from cot_navigation.protocols.tokenizer import Tokenizer
        tok=Tokenizer(8,enable_stop=True,enable_mistake=True)
        aa,bb,cc=[tok.node_id(i) for i in range(3)];bar=tok.id('|');semi=tok.id(';')
        g=({aa:[bb,cc],bb:[],cc:[]},aa,cc)
        body=[aa,bar,aa,bar,bb,cc,bar,tok.id('<PUSH>'),bb,semi]
        lab,_=prefix_labels(dict(query=0,trace=body,first=None,sites=[]),g,tok)
        for x in lab:assert set(x['allowed'])==set(legal_tokens(body[:x['position']],g,tok))
        bad=[aa,bar,aa,bar,bar]
        lab,_=prefix_labels(dict(query=0,trace=bad,first=dict(token=5),sites=[]),g,tok)
        assert lab[-1]['allowed']==[bb,cc] and not lab[-1]['correct']
        cancel=[aa,bar,aa,bar,bb,cc,bar,tok.id('<MISTAKE>'),semi]+body
        lab,exc=prefix_labels(dict(query=0,trace=cancel,first=None,sites=[]),g,tok)
        assert exc['clean_MISTAKE_control']==1
        for x in lab:assert set(x['allowed'])==set(legal_tokens(cancel[:x['position']],g,tok))
        print('Prefix-machine tests passed');return
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.18)
    OUT.mkdir(parents=True,exist_ok=True)
    plan=dict(schema='prefix_distribution_v1',source=str(SOURCE.relative_to(ROOT)),
        source_plan_sha256=sha_file(SOURCE/'plan.json'),code_sha256=sha_file(Path(__file__)),
        probability_edges=PROB_EDGES.tolist(),margin_edges=MARGIN_EDGES.tolist(),
        population='all naturally generated CoT tokens up to and including first semantic error; before STOP and terminal answer',
        exclude='post-error histories, STOP, clean MISTAKE control, no legal DFS continuation',
        model_count=8,metrics=METRICS)
    if (OUT/'plan.json').exists():assert json.loads((OUT/'plan.json').read_text())==plan
    else:atomic_json(OUT/'plan.json',plan)
    files=sorted((SOURCE/'results').glob('*.json.gz'));assert len(files)==8
    for path in files:run_one(path)
    atomic_json(OUT/'status.json',dict(complete=True,models=8));print('COMPLETE DISTRIBUTIONS',flush=True)


if __name__=='__main__':main()
