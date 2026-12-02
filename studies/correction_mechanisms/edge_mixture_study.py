"""Paired edge-message mechanism study on frozen mixed-label natural traces.

No new navigation generation. Every receiver model sees the same selected
prefixes within depth/seed/task. Carrier location and probe updates use only
train/validation graphs; enriched test errors do not select them.
"""
import argparse
from collections import Counter,defaultdict
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES']='0';os.environ['WANDB_MODE']='disabled'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ.setdefault(k,'2')
import numpy as np
import torch
from cot_navigation.analysis.common import AnalysisModel
from cot_navigation.analysis.edge_mixture import Receiver,edge_positions,ridge,cross_entropy_probe,rotate_direction
from cot_navigation.config import load_config
from cot_navigation.data.dataset import ContextStore
from cot_navigation.experiments.artifacts import atomic_json,sha_file
from cot_navigation.protocols.render import context_prompt
from cot_navigation.protocols.tokenizer import Tokenizer

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'outputs/analysis/correction_behavior/paired_matched_mixed_b128_20261105'
OUT=ROOT/'outputs/analysis/correction_mechanisms/edge_mixture_matched_20261105'
KINDS=['candidate_out_of_graph','candidate_nonedge']
OFFSETS=[0,1,2,3]


def read(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return json.load(f)


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    with gzip.open(temp,'wt',encoding='utf-8',compresslevel=3) as f:json.dump(data,f,separators=(',',':'),allow_nan=False)
    temp.replace(path)


def prompt(store,q,tok):
    nodes=store.node_vocab_ids(q,tok)
    edges=list(zip(store.arrays['edge_src'][q].tolist(),store.arrays['edge_dst'][q].tolist()))
    return context_prompt(tok,nodes,edges,int(store.arrays['s_topo'][q]),int(store.arrays['t_topo'][q]))


def candidate_sites(row,store,tok,rng):
    """Stream legal-history candidate positions without per-token state copies."""
    q=row['query_id'];nodes=store.node_vocab_ids(q,tok)
    graph={nodes[i]:[nodes[j] for j in children] for i,children in enumerate(store.adj(q))}
    src=nodes[int(store.arrays['s_topo'][q])];stack=[src];visited={src}
    trace=row['trace'];first=row['audit']['first'];limit=first['token']-1 if first else len(trace)
    bar,semi=tok.id('|'),tok.id(';');normal={};seen=Counter();error=None
    records=[dict(r,complete=True) for r in row['audit']['events']]
    tail=records[-1]['end'] if records else 0
    if tail<len(trace) and row['audit']['trailing_partial']:
        # Observable errors can occur before the record's semicolon. Retain
        # that partial record instead of silently dropping its first error.
        records.append(dict(start=tail,end=len(trace),complete=False,cancel=False,action_legal=False))
    for rec in records:
        start,end=rec['start'],rec['end']
        if start>limit:break
        body_end=end-1 if rec['complete'] else end
        bars=[i for i in range(start,body_end) if trace[i]==bar]
        if len(bars)>=2:
            lo=bars[1]+1;hi=bars[2] if len(bars)>=3 else body_end-1
            cur=stack[-1];out=set(graph[cur]);eligible=out-visited;written=set()
            for t in range(lo,hi+1):
                if t>limit or t>=len(trace):break
                allowed=sorted(eligible-written) or [bar]
                site=dict(query=q,label=row['label'],token=t,natural_actual=trace[t],allowed=allowed,
                    current=cur,out_nodes=sorted(out),graph_nodes=nodes,depth=len(stack),visited=len(visited),
                    remaining=len(eligible-written),degree=len(out),phase='node' if eligible-written else 'stop')
                if first and t==limit and first['kind'] in KINDS:
                    assert trace[t] not in allowed;error=dict(site,kind='error',error_type=first['kind'])
                elif trace[t] in allowed:
                    phase=site['phase'];seen[phase]+=1
                    if rng.integers(seen[phase])==0:normal[phase]=dict(site,kind='normal',error_type=None)
                written.add(trace[t])
        if limit<end or not rec['complete']:break
        if rec['cancel']:continue
        if not rec['action_legal'] or len(bars)!=3:break
        action=trace[bars[2]+1:end-1]
        if action[0]==tok.id('<PUSH>'):stack.append(action[1]);visited.add(action[1])
        elif action[0]==tok.id('<POP>'):stack.pop()
        else:break
    if first and first['kind'] in KINDS:assert error is not None,(q,first)
    return error,list(normal.values())


def select_group(plan,depth,seed,task,out,error_quota,control_quota):
    path=out/'contexts'/f'l{depth}_s{seed}_{task}.json.gz'
    if path.exists():return read(path)['contexts']
    ti=plan['tasks'][task];store=ContextStore(ROOT/ti['root'])
    assert store.fingerprint==ti['fingerprint']
    models=sorted([m for m in plan['models'] if m['layers']==depth and m['seed']==seed],key=lambda m:m['error_rate'])
    tok=Tokenizer.from_config(load_config([Path(models[0]['run'])/'resolved_config.yaml']))
    rng=np.random.default_rng(20261105+depth*100+seed);errors=defaultdict(list);controls=defaultdict(list);sources={};rows_by={}
    for m in models:
        source=SOURCE/'results'/f"{m['id']}__{task}.json.gz";data=read(source);assert data['complete']
        sources[m['id']]=sha_file(source)
        rows_by[m['id']]={r['query_id']:r for r in data['rows']}
        for row in data['rows']:
            err,norm=candidate_sites(row,store,tok,rng)
            if err:errors[m['id'],err['label'],err['error_type']].append(dict(err,source=m['id']))
            for item in norm:controls[item['label'],item['phase']].append(dict(item,source=m['id']))
    chosen=[]
    for values in errors.values():
        ix=rng.permutation(len(values))[:error_quota];chosen.extend(values[int(i)] for i in ix)
    for values in controls.values():
        ix=rng.permutation(len(values))[:control_quota];chosen.extend(values[int(i)] for i in ix)
    contexts=[];seen=set()
    for s in chosen:
        row=rows_by[s['source']][s['query']];pp=prompt(store,s['query'],tok)
        assert len(pp)==row['prompt_len']
        prefix=pp+row['trace'][:s['token']]
        digest=hashlib.sha256(np.asarray(prefix,np.int32).tobytes()).hexdigest()
        if digest in seen:continue
        seen.add(digest);contexts.append(dict(s,prefix=prefix,prompt_len=len(pp),prefix_sha256=digest))
    write(path,dict(complete=True,depth=depth,seed=seed,task=task,sources=sources,contexts=contexts,
        population='enriched first nonedge/out-of-graph errors plus legal node/stop controls; not prevalence sample'))
    return contexts


def calibrate(am,plan,out):
    m=am.entry;path=out/'calibration'/f"{m['id']}.json";weights=path.with_suffix('.npz')
    if path.exists():return json.loads(path.read_text()),dict(np.load(weights))
    store=ContextStore(ROOT/plan['tasks']['main']['root']);tok=am.tok
    rng=np.random.default_rng(20261105);jobs=[]
    for split,number in [('train',64),('val',32)]:
        ids=store.indices(split)
        for label in [0,1]:
            values=[int(q) for q in ids if int(store.arrays['label'][q])==label]
            jobs.extend((split,int(q)) for q in rng.choice(values,number//2,replace=False))
    train_hash={int(store.arrays['struct_hash'][q]) for s,q in jobs if s=='train'}
    val_hash={int(store.arrays['struct_hash'][q]) for s,q in jobs if s=='val'}
    test_hash={int(store.arrays['struct_hash'][q]) for q in plan['tasks']['main']['queries']}
    assert not (train_hash&val_hash or train_hash&test_hash or val_hash&test_hash)
    features=defaultdict(list);labels=defaultdict(list);routes=defaultdict(list)
    for split,q in jobs:
        pp=prompt(store,q,tok);src=store.node_vocab_ids(q,tok)[int(store.arrays['s_topo'][q])]
        receiver=Receiver(am.model,pp+[src,tok.id('|'),src,tok.id('|')])
        for layer in range(am.model.n_layers):
            bank=receiver.messages(layer).cpu().numpy();aw,error=receiver.row(layer);assert error<.01,error
            aw=aw[0].cpu().numpy()
            for offset in OFFSETS:
                edge,pos,bound=edge_positions(pp,tok,offset)
                features[split,layer,offset].append(bank[pos]);labels[split,layer,offset].extend((edge[:,2]-tok.node_lo).tolist())
                if split=='val' and int((edge[:,1]==src).sum())>=2:
                    routes[layer,offset].append(float(aw[pos[edge[:,1]==src]].sum()))
        del receiver
    scan=[];ridge_weights={}
    for layer in range(am.model.n_layers):
        for offset in OFFSETS:
            x=np.concatenate(features['train',layer,offset]);y=np.asarray(labels['train',layer,offset])
            vx=np.concatenate(features['val',layer,offset]);vy=np.asarray(labels['val',layer,offset])
            assert len(np.unique(y))==tok.n_node_tokens
            w=ridge(x,y,classes=tok.n_node_tokens);ridge_weights[layer,offset]=w
            acc=float(((vx@w).argmax(-1)==vy).mean());mass=float(np.mean(routes[layer,offset])) if routes[layer,offset] else 0.
            scan.append(dict(layer=layer,offset=offset,accuracy=acc,outgoing_mass=mass,score=mass*acc,route_queries=len(routes[layer,offset])))
    # Ridge underfits some genuine carriers; validate the actual CE reader instead.
    # Search strictly on held-out validation graphs, in decreasing routing mass.
    ce_candidates=[];fits={};ce_weights={}
    for candidate in sorted(scan,key=lambda s:s['outgoing_mass'],reverse=True):
        layer,offset=candidate['layer'],candidate['offset']
        x=np.concatenate(features['train',layer,offset]);y=np.asarray(labels['train',layer,offset])
        vx=np.concatenate(features['val',layer,offset]);vy=np.asarray(labels['val',layer,offset])
        ce,fit=cross_entropy_probe(x,y,vx,vy,classes=tok.n_node_tokens)
        key=(layer,offset);fits[key]=fit;ce_weights[key]=ce
        candidate=dict(candidate,ce_accuracy=fit['validation_accuracy'])
        ce_candidates.append(candidate)
        if candidate['ce_accuracy']>=.95:
            chosen=candidate;break
    else:
        chosen=max(ce_candidates,key=lambda c:c['ce_accuracy']*c['outgoing_mass'])
    layer,offset=chosen['layer'],chosen['offset'];ce=ce_weights[layer,offset];fit=fits[layer,offset]
    result=dict(model=m['id'],checkpoint_sha256=am.checkpoint['sha256'],chosen=chosen,scan=scan,ce_fit=fit,
        ce_candidates=ce_candidates,selection_rule='maximum validation routing mass with CE identity accuracy >= .95; fallback mass*CE accuracy',
        train_queries=[q for s,q in jobs if s=='train'],validation_queries=[q for s,q in jobs if s=='val'],
        train_classes=int(len(np.unique(y))),test_used_for_selection=False)
    weights.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(weights,ce=ce,ridge=ridge_weights[layer,offset])
    atomic_json(path,result);return result,dict(ce=ce,ridge=ridge_weights[layer,offset])


def record(receiver,s,layer,offset,tok,coef,seed,check_full=False):
    edge,pos,boundary=edge_positions(s['prefix'][:s['prompt_len']],tok,offset)
    weights,reconstruction=receiver.row(layer);a=weights[0].cpu().numpy().astype(float)
    bank=receiver.messages(layer).cpu().numpy().astype(float)
    ix=np.flatnonzero(edge[:,1]==s['current']);keys=pos[ix]
    ms=bank[keys];nodes=(edge[ix,2]-tok.node_lo).astype(int).tolist()
    route=a[keys];mass=float(route.sum());w=route/mass if mass>1e-30 else route
    dim=bank.shape[1];group=route@ms if len(ix) else np.zeros(dim)
    pred=int(receiver.logits.argmax());allowed=s['allowed'];legal=pred in allowed
    actual_node=tok.node_lo<=pred<tok.node_lo+tok.n_node_tokens
    error_kind='legal' if legal else 'out_of_graph' if actual_node and pred not in s['graph_nodes'] else 'nonedge' if actual_node and pred not in s['out_nodes'] else 'ineligible_node' if actual_node else 'format_or_end'
    meta={k:s[k] for k in ['query','label','source','kind','error_type','phase','degree','remaining','depth','visited','token','prefix_sha256']}
    item=dict(meta,layer=layer,offset=offset,baseline_pred=pred,baseline_legal=legal,error_kind=error_kind,
        native_match=pred==s['natural_actual'],reconstruction_error=reconstruction,degree_carriers=len(ix),
        route_mass=mass,all_edge_mass=float(a[pos].sum()),route_boundary_mass=float(route[boundary[ix]].sum()) if len(ix) else 0.,
        applicable=bool(len(ix)>=2 and mass>1e-5),conditions={},probe={})
    variants={'sham':np.zeros(dim)}
    if len(ix) and mass>1e-30:
        entropy=-float(np.sum(w*np.log(np.maximum(w,1e-30))))
        item.update(edge_weights=w.tolist(),edge_nodes=nodes,entropy=entropy,effective_edges=float(np.exp(entropy)),top_edge_weight=float(w.max()))
        norm=np.linalg.norm(group);rng=np.random.default_rng(seed)
        for name,power in [('uniform',0),('power8',8),('hard',float('inf'))]:
            z=np.ones(len(ix))/len(ix) if power==0 else np.eye(len(ix))[int(w.argmax())] if not np.isfinite(power) else w**power/max(float((w**power).sum()),1e-30)
            new=mass*(z@ms);variants[name]=new-group
            if name in ['power8','hard']:
                variants[name+'_norm']=new*norm/max(np.linalg.norm(new),1e-30)-group
        variants['weight_permutation']=mass*(w[rng.permutation(len(ix))]@ms)-group
        for j in range(3):
            z=rng.normal(size=dim);variants[f'random_hard_norm_{j}']=z/max(np.linalg.norm(z),1e-30)*np.linalg.norm(variants['hard_norm'])
        for j in range(len(ix)):variants[f'single_{j}']=mass*ms[j]-group
        mu=w@ms
        if len(ix)>=2:
            unit=ms/np.maximum(np.linalg.norm(ms,axis=1,keepdims=True),1e-30)
            cosine=unit@unit.T
            singular=np.linalg.svd(np.sqrt(w)[:,None]*ms,compute_uv=False)
            spectrum=singular**2/max(float((singular**2).sum()),1e-30)
            item['message_cosine_mean']=float(cosine[np.triu_indices(len(ix),1)].mean())
            item['message_effective_rank']=float(np.exp(-np.sum(spectrum*np.log(np.maximum(spectrum,1e-30)))))
        for name,ww in coef.items():
            single=(ms@ww).argmax(-1);mix=mu@ww;winner=int(mix.argmax())
            item['probe'][name]=dict(single_correct=int((single==nodes).sum()),single_n=len(nodes),single_all_correct=bool(np.all(single==nodes)),
                mixture_pred=winner,mixture_nonoutgoing=winner not in nodes,mixture_outside_graph=(winner+tok.node_lo) not in s['graph_nodes'],
                mixture_matches_model=winner+tok.node_lo==pred,true_best_score=float(max(mix[nodes])))
        scores=mu@coef['ce'];false=[j for j in range(tok.n_node_tokens) if j not in nodes]
        target=(pred-tok.node_lo) if actual_node and pred not in s['out_nodes'] else (s['natural_actual']-tok.node_lo) if s['kind']=='error' and s['natural_actual'] not in s['out_nodes'] else int(max(false,key=lambda j:scores[j])) if false else None
        mode='suppress' if actual_node and pred not in s['out_nodes'] else 'inject' if legal else None
        if target is not None and mode:
            rotated=rotate_direction(mu,coef['ce'],nodes,target,-1 if mode=='suppress' else 1,seed=seed)
            if rotated:
                new,random,errors=rotated
                original_a=receiver.attn[layer][0,-1].cpu().numpy().astype(np.float32)
                applied=[]
                for vector in [new]+random:
                    payload=(mass*(vector-mu)).astype(np.float32)
                    actual_delta=(original_a+payload).astype(np.float32).astype(float)-original_a.astype(float)
                    applied.append(mu+actual_delta/mass)
                errors.update(applied_true_score_error=max(float(np.max(abs((v-mu)@coef['ce'][:,nodes]))) for v in applied),
                    applied_relative_norm_error=max(abs(float(np.linalg.norm(v)-np.linalg.norm(mu)))/max(np.linalg.norm(mu),1e-30) for v in applied))
                variants['direction_'+mode]=mass*(new-mu)
                for j,v in enumerate(random):variants[f'direction_random_{j}']=mass*(v-mu)
                item.update(direction_target=target+tok.node_lo,direction_mode=mode,direction_constraints=errors)
    # An oracle-free grouping control sharpens all graph-edge carriers.
    total=float(a[pos].sum())
    if total>1e-30:
        z=a[pos]/total;sharp=z**8/max(float((z**8).sum()),1e-30)
        variants['power8_all_edges']=total*(sharp@bank[pos]-z@bank[pos])
    names=list(variants);delta=np.stack([variants[n] for n in names]);logits=receiver.evaluate(layer,delta)
    sham=float(np.max(abs(logits[0]-receiver.logits.cpu().numpy())))
    assert sham<.01,(sham,s['query']);assert int(logits[0].argmax())==pred
    item['sham_error']=sham
    prob=torch.softmax(torch.tensor(logits),dim=-1).numpy()
    for i,name in enumerate(names):
        target=int(logits[i].argmax());item['conditions'][name]=dict(pred=target,legal=target in allowed,
            legal_mass=float(prob[i,allowed].sum()),delta_norm=float(np.linalg.norm(delta[i])),same_as_baseline=target==pred)
    if check_full and 'hard_norm' in variants:
        full=receiver.full_hook(layer,variants['hard_norm']);at=names.index('hard_norm')
        err=float(np.max(abs(full-logits[at])));assert err<.01,(err,s['query'])
        assert int(full.argmax())==int(logits[at].argmax());item['full_hook_error']=err
    if len(ix):
        single=[item['conditions'][f'single_{j}'] for j in range(len(ix))]
        item['model_single_identity_correct']=sum(x['pred']==nodes[j]+tok.node_lo for j,x in enumerate(single))
        item['model_single_all_identity_correct']=all(x['pred']==nodes[j]+tok.node_lo for j,x in enumerate(single))
        item['model_single_all_legal']=all(x['legal'] for x in single)
    return item


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--tasks',nargs='+',default=['main','deep','hard','n32','n64'])
    p.add_argument('--error-quota',type=int,default=4);p.add_argument('--control-quota',type=int,default=4)
    p.add_argument('--models',nargs='*');args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.2);torch.set_float32_matmul_precision('highest')
    plan=json.loads((SOURCE/'plan.json').read_text());assert json.loads((SOURCE/'summary.json').read_text())['complete']
    frozen=dict(source_sha256=sha_file(SOURCE/'plan.json'),tasks=args.tasks,error_quota=args.error_quota,control_quota=args.control_quota,
        carrier_offsets=OFFSETS,calibration='64 train +32 validation queries; graph disjoint from test',
        precision='fp32 SDPA prefill; own-native BF16 mismatch reported and excluded from primary native-error claims',
        code_sha256={str(x.relative_to(ROOT)):sha_file(x) for x in [Path(__file__),ROOT/'src/cot_navigation/analysis/edge_mixture.py']})
    if (out/'plan.json').exists():assert json.loads((out/'plan.json').read_text())==frozen
    else:atomic_json(out/'plan.json',frozen)
    models=sorted(plan['models'],key=lambda m:(m['layers'],m['seed'],m['error_rate']))
    if args.models:models=[m for m in models if m['id'] in args.models]
    completed=0;total=len(plan['models'])*len(args.tasks)
    for m in models:
        paths=[out/'results'/f"{m['id']}__{task}.json.gz" for task in args.tasks]
        if all(x.exists() and read(x)['complete'] for x in paths):completed+=len(paths);continue
        started=time.time();am=AnalysisModel(m,ROOT,device='cuda:0');am.model.float().eval().requires_grad_(False)
        assert am.checkpoint['sha256']==m['checkpoint_sha256'] and am.checkpoint['step']==400000
        assert am.model.n_heads==1 and am.cfg.model.swa_records==0
        calibration,coefficients=calibrate(am,plan,out)
        layer,offset=calibration['chosen']['layer'],calibration['chosen']['offset']
        print('CALIBRATED',m['id'],'layer',layer+1,'offset',offset,'CE val',calibration['ce_fit']['validation_accuracy'],flush=True)
        for task,path in zip(args.tasks,paths):
            contexts=select_group(plan,m['layers'],m['seed'],task,out,args.error_quota,args.control_quota)
            identity=dict(model=m,task=task,calibration=sha_file(out/'calibration'/f"{m['id']}.json"),plan=sha_file(out/'plan.json'))
            data=read(path) if path.exists() else dict(identity=identity,complete=False,rows=[])
            assert data['identity']==identity
            if data['complete']:completed+=1;continue
            for i in range(len(data['rows']),len(contexts)):
                s=contexts[i];receiver=Receiver(am.model,s['prefix'])
                item=record(receiver,s,layer,offset,am.tok,coefficients,seed=20261105+i,check_full=i in [0,len(contexts)//2])
                # Descriptive routing on every layer uses the same carrier offset.
                layers=[];edge,pos,_=edge_positions(s['prefix'][:s['prompt_len']],am.tok,offset);ix=edge[:,1]==s['current']
                for ell in range(am.model.n_layers):
                    aw,err=receiver.row(ell);v=aw[0].cpu().numpy()[pos];mass=float(v[ix].sum());z=v[ix]/max(mass,1e-30)
                    layers.append(dict(layer=ell,outgoing_mass=mass,other_edge_mass=float(v[~ix].sum()),
                        entropy=float(-(z*np.log(np.maximum(z,1e-30))).sum()),top_weight=float(z.max()) if len(z) else None,reconstruction_error=err))
                item.update(context=i,own_source=s['source']==m['id'],layers=layers)
                data['rows'].append(item);del receiver
                if (i+1)%8==0 or i+1==len(contexts):
                    write(path,data);atomic_json(out/'status.json',dict(phase='running',completed=completed,total=total,model=m['id'],task=task,contexts=i+1,context_total=len(contexts)))
                    print('MIXTURE',m['id'],task,i+1,'/',len(contexts),'elapsed',round(time.time()-started),flush=True)
            data['complete']=True;write(path,data);completed+=1
        assert sha_file(am.run/'checkpoints/latest.pt')==m['checkpoint_sha256']
        del am;gc.collect();torch.cuda.empty_cache()
    phase='complete' if not args.models else 'partial_execution_complete'
    atomic_json(out/'status.json',dict(phase=phase,completed=completed,total=total));print('FINISHED EDGE MIXTURE EXECUTION',completed,flush=True)


if __name__=='__main__':main()
