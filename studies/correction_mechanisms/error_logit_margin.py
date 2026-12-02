"""Natural first-error margins, matched four-seed receivers and shared prefixes.

No probe fitting or navigation-weight updates. Positive cached prefixes are
reused after checkpoint/fingerprint audits; missing negative prefixes use the
shared unedited generator and stop only after the first bad complete record.
"""
import argparse
from collections import defaultdict
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES']='0'
os.environ['WANDB_MODE']='disabled'
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TORCHINDUCTOR_COMPILE_THREADS']:
    os.environ.setdefault(key,'2')
ROOT=Path(__file__).resolve().parents[2]
import numpy as np
import torch
from cot_navigation.analysis.common import AnalysisModel
from cot_navigation.evaluation.rollout import generate
from cot_navigation.models.compiled_inference import CompiledInference
from cot_navigation.protocols.correction_replay import replay
from cot_navigation.experiments.artifacts import atomic_json,sha_file

OUT=ROOT/'outputs/analysis/error_logit_margin/legacy6_s0123_main_all_20261104'
MANIFEST=ROOT/'studies/correction_behavior/cohorts/legacy6_s0123_supplement_20261102.json'


def read(path):
    with gzip.open(path,'rt') as f:return json.load(f)


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    with gzip.open(temp,'wt',encoding='utf-8',compresslevel=3) as f:json.dump(data,f,separators=(',',':'))
    temp.replace(path)


def graph(am,q):
    ns=am.store.node_vocab_ids(q,am.tok)
    adj={ns[u]:[ns[v] for v in vs] for u,vs in enumerate(am.store.adj(q))}
    a=am.store.arrays
    return adj,ns[int(a['s_topo'][q])],ns[int(a['t_topo'][q])]


def load_model(m):
    am=AnalysisModel(dict(m,checkpoint_name='latest.pt',checkpoint_step=200000),ROOT)
    assert am.model.n_layers==6 and am.cfg.model.max_seq_len==4096
    assert am.cfg.protocol.name=='dfs_state'
    assert not (am.run/'DEPRECATED.json').exists()
    if m['training_arm']=='matched_clean':
        proof=json.loads((am.run/'reproduction_identity.json').read_text())
        assert proof['arm']=='matched_clean'
    return am


def collect(m,batch):
    dest=OUT/'prefixes'/(m['id']+'.json.gz')
    if dest.exists() and read(dest)['complete']:return
    am=load_model(m);started=time.time()
    eval_path=am.run/'eval/predictions_test_last.jsonl'
    official=[json.loads(s) for s in eval_path.read_text().splitlines()]
    qs=[r['query_id'] for r in official]
    assert len(qs)==len(set(qs))==512
    assert set(qs)<=set(am.store.indices('test').tolist())
    assert all(r['label']==int(am.store.arrays['label'][r['query_id']]) for r in official)
    assert sum(r['label'] for r in official)==256
    cache_path=ROOT/'studies/correction_reproduction/natural_history_probes/native'/f"{m['training_arm']}_s{m['seed']}_test.json.gz"
    cache=read(cache_path)
    assert cache['complete'] and cache['identity']['checkpoint']['sha256']==am.checkpoint['sha256']
    assert cache['identity']['source_fingerprint']==am.store.fingerprint
    old={r['query']:r for r in cache['rows']}
    identity=dict(model=m,checkpoint=am.checkpoint,fingerprint=am.store.fingerprint,
        queries=qs,cache_sha256=sha_file(cache_path),eval_sha256=sha_file(eval_path),
        stop='at end of first erroneous record; no generated token edited',batch=batch)
    data=read(dest) if dest.exists() else dict(identity=identity,complete=False,rows=[])
    assert data['identity']==identity
    done={r['query'] for r in data['rows']}
    for q in qs:
        if q not in done and q in old:
            row=old[q];assert int(am.store.arrays['label'][q])==1
            data['rows'].append(dict(query=q,label=1,trace=row['trace'],first=row['first'],source='frozen_natural_cache'))
            done.add(q)
    pending=[q for q in qs if q not in done]
    model=CompiledInference(am.model).eval() if pending else None
    for start in range(0,len(pending),batch):
        ids=pending[start:start+batch];gg=[graph(am,q) for q in ids]
        def stop(i,trace):
            adj,s,t=gg[i]
            return replay(trace,None,adj,s,t,am.tok)['first'] is not None
        outputs=generate(model,[am.example(q,'test').prompt for q in ids],'dfs_state',am.tok,'bf16',
            cot_margin=am.cfg.protocol.cot_margin,record_stop=stop)
        for q,g,(adj,s,t) in zip(ids,outputs,gg):
            trace=g['trace_tokens'];end=am.tok.stoi.get('<STOP>')
            if end in trace:trace=trace[:trace.index(end)]
            label=int(am.store.arrays['label'][q]);audit=replay(trace,None,adj,s,t,am.tok,label=label)
            data['rows'].append(dict(query=q,label=label,trace=trace,first=audit['first'],
                source='fresh_unedited',analysis_stopped=g['analysis_stopped'],generation_limit=g['generation_limit_reached']))
        write(dest,data)
        print('PREFIX',m['id'],len(data['rows']),512,'seconds',round(time.time()-started),flush=True)
    assert {r['query'] for r in data['rows']}==set(qs)
    data['rows'].sort(key=lambda r:qs.index(r['query']))
    data.update(complete=True,elapsed=time.time()-started)
    write(dest,data)
    del model,am;gc.collect();torch.cuda.empty_cache()


def legal_extension(prefix,token,g,tok):
    if token==tok.id('|'):
        begin=len(prefix)-1
        while begin>=0 and prefix[begin]!=tok.id(';'):begin-=1
        if prefix[begin+1:].count(tok.id('|'))>=3:return False
    return replay(prefix+[int(token)],None,*g,tok)['first'] is None


def legal_tokens(prefix,g,tok):
    # Exclude STOP (replay strips it), answers, PAD and MISTAKE. Otherwise
    # cancellation/termination could masquerade as a correct DFS alternative.
    ids=sorted(set(g[0])|{tok.id(s) for s in ['|',';','<PUSH>','<POP>','<FOUND>','<EXHAUST>']})
    return [t for t in ids if legal_extension(prefix,t,g,tok)]


def make_sites(am,donor):
    sites=[];excluded=defaultdict(int)
    for r in donor['rows']:
        first=r['first']
        if not first:continue
        p=first['token']-1;trace=r['trace'];gg=graph(am,r['query'])
        if p>=len(trace):excluded['unobserved_error_token']+=1;continue
        assert replay(trace[:p],None,*gg,am.tok)['first'] is None
        assert not legal_extension(trace[:p],trace[p],gg,am.tok)
        # Error plus nearby pre-error controls. Controls are not described as
        # position-matched independent queries; paired receiver scoring is primary.
        for off in [-16,-4,-1,0]:
            pos=p+off
            if pos<0:continue
            if off<0 and trace[pos]==am.tok.stoi.get('<MISTAKE>',-1):
                excluded['control_cancellation_token']+=1;continue
            legal=legal_tokens(trace[:pos],gg,am.tok)
            if not legal:excluded['no_legal_completion_'+str(off)]+=1;continue
            natural_legal=trace[pos] in legal
            assert natural_legal==(off<0),(r['query'],pos,first)
            sites.append(dict(query=r['query'],label=r['label'],position=pos,offset=off,
                error_kind=first['kind'],error_field=first['field'],record=first['record'],
                natural_token=int(trace[pos]),legal=legal,prefix=trace[:pos],
                prefix_hash=hashlib.sha256(np.asarray(trace[:pos],np.int32).tobytes()).hexdigest()))
    return sites,dict(excluded)


@torch.inference_mode()
def score(am,sites,batch):
    rows=[];order=sorted(range(len(sites)),key=lambda i:len(sites[i]['prefix']))
    for start in range(0,len(order),batch):
        ix=order[start:start+batch]
        seqs=[list(am.example(sites[i]['query'],'test').prompt)+sites[i]['prefix'] for i in ix]
        ids=torch.full((len(ix),max(map(len,seqs))),am.tok.pad,device=am.device,dtype=torch.long)
        for j,s in enumerate(seqs):ids[j,:len(s)]=torch.tensor(s,device=am.device)
        with torch.autocast('cuda',dtype=torch.bfloat16):ll=am.model(ids)
        zz=ll[torch.arange(len(ix),device=am.device),torch.tensor([len(s)-1 for s in seqs],device=am.device)].float()
        for i,z in zip(ix,zz):
            site=sites[i];legal=site['legal'];top=z.argmax().item();natural=site['natural_token']
            best=max(legal,key=lambda t:float(z[t]));prob=z.softmax(-1)
            rank=1+int((z>z[best]).sum());nrank=1+int((z>z[natural]).sum())
            topids=z.topk(min(10,len(z))).indices.tolist()
            rows.append({k:v for k,v in site.items() if k!='prefix'}|dict(
                best_legal=int(best),best_legal_rank=rank,natural_rank=nrank,
                legal_mass=float(prob[legal].sum()),best_legal_p=float(prob[best]),
                natural_p=float(prob[natural]),best_legal_logit=float(z[best]),natural_logit=float(z[natural]),
                margin_legal_minus_natural=float(z[best]-z[natural]),
                margin_legal_minus_top=float(z[best]-z[top]),argmax=int(top),argmax_legal=top in legal,
                mistake_p=float(prob[am.tok.id('<MISTAKE>')]) if '<MISTAKE>' in am.tok.stoi else 0.,
                top10=[dict(token=int(t),name=am.tok.name(t),p=float(prob[t]),logit=float(z[t]),legal=t in legal) for t in topids]))
        del ll,zz,ids
    return rows


def analyse(m,batch):
    dest=OUT/'results'/(m['id']+'.json.gz')
    if dest.exists() and read(dest)['complete']:return
    started=time.time();am=load_model(m);rows=[];sources={};excluded={}
    manifest=json.loads(MANIFEST.read_text())
    for donor in [e for e in manifest['models'] if e['seed']==m['seed']]:
        path=OUT/'prefixes'/(donor['id']+'.json.gz');d=read(path);assert d['complete']
        assert d['identity']['fingerprint']==am.store.fingerprint
        sites,exc=make_sites(am,d);sources[donor['id']]=sha_file(path);excluded[donor['id']]=exc
        scored=score(am,sites,batch)
        rows.extend(dict(r,donor=donor['id'],donor_group=donor['group'],receiver=m['id'],receiver_group=m['group'],seed=m['seed'],own=donor['id']==m['id']) for r in scored)
        print('SCORE',m['id'],'donor',donor['id'],'sites',len(scored),'seconds',round(time.time()-started),flush=True)
    write(dest,dict(complete=True,model=m,checkpoint=am.checkpoint,sources=sources,excluded=excluded,rows=rows,elapsed=time.time()-started))
    del am;gc.collect();torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=int,default=32);p.add_argument('--forward-batch',type=int,default=8)
    a=p.parse_args();os.chdir(ROOT);torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.18)
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(MANIFEST.read_text());assert len(manifest['models'])==8
    plan=dict(manifest_sha256=sha_file(MANIFEST),schema='natural_first_error_logit_v1',task='main',
        population='512 official test queries / model, 256 positive + 256 negative',
        first_error='shared token-resolved replay; prefixes before error are semantically clean',
        receiver_comparison='same-seed both receivers score each donor prefix',
        legal='graph-valid next DFS token, any accepted ordering; exclude MISTAKE and budget STOP',
        offsets=[-16,-4,-1,0],generation_batch=a.batch,forward_batch=a.forward_batch,
        code_sha256=sha_file(Path(__file__)))
    if (OUT/'plan.json').exists():assert json.loads((OUT/'plan.json').read_text())==plan
    else:atomic_json(OUT/'plan.json',plan)
    for m in manifest['models']:
        print('COLLECT',m['id'],flush=True);collect(m,a.batch)
    for m in manifest['models']:
        print('ANALYSE',m['id'],flush=True);analyse(m,a.forward_batch)
    atomic_json(OUT/'status.json',dict(complete=True,models=8))
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
