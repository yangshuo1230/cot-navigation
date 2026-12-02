"""Coherent full natural rollouts and exact cached-decode first-error logits.

Shared generator and replay, no model updates. Fixed batch cache retains row
identity; only short selected logit vectors are copied out after each batch.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES']='0';os.environ['WANDB_MODE']='disabled'
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TORCHINDUCTOR_COMPILE_THREADS']:
    os.environ.setdefault(key,'2')
import numpy as np
import torch
from error_logit_margin import ROOT,MANIFEST,load_model,graph,legal_tokens,read,write
from cot_navigation.models.compiled_inference import CompiledInference
from cot_navigation.evaluation.rollout import generate
from cot_navigation.protocols.correction_replay import replay
from cot_navigation.analysis.error_continuation import audit_continuation
from cot_navigation.experiments.artifacts import atomic_json,sha_file

OUT=ROOT/'outputs/analysis/error_logit_margin/legacy6_full_exact_b128_20261104'


class CapturedDecode(torch.nn.Module):
    """Observe logits without editing them or changing the generator's choices."""
    def __init__(self,model,lengths):
        super().__init__();self.inner=model;self.max_seq_len=model.max_seq_len
        self.lengths=lengths;self.columns=[]

    def new_cache(self,*args,**kwargs):return self.inner.new_cache(*args,**kwargs)

    def forward(self,tokens,positions=None,cache=None,cache_mode=None):
        z=self.inner(tokens,positions=positions,cache=cache,cache_mode=cache_mode)
        if cache_mode=='prefill':
            at=torch.tensor([n-1 for n in self.lengths],device=z.device)
            selected=z[torch.arange(len(self.lengths),device=z.device),at]
        else:selected=z[:,0,:]
        self.columns.append(selected.detach())
        return z


def scores(z,allowed,natural,tok):
    z=z.float().cpu();prob=z.softmax(-1);best=max(allowed,key=lambda t:float(z[t]))
    top=int(z.argmax());rank=1+int((z>z[best]).sum())
    return dict(legal_tokens=allowed,legal_count=len(allowed),natural=int(natural),argmax=top,
        exact_argmax_match=top==natural,best_legal=int(best),best_legal_rank=rank,
        legal_mass=float(prob[allowed].sum()),best_legal_p=float(prob[best]),natural_p=float(prob[natural]),
        gap=float(z[top]-z[best]),entropy=float(-(prob*prob.clamp_min(1e-30).log()).sum()),
        mistake_p=float(prob[tok.id('<MISTAKE>')]) if '<MISTAKE>' in tok.stoi else 0.,
        top10=[dict(id=int(t),token=tok.name(t),p=float(prob[t]),logit=float(z[t]),legal=t in allowed)
               for t in z.topk(10).indices.tolist()])


def run_model(m,batch):
    dest=OUT/'results'/(m['id']+'.json.gz')
    if dest.exists() and read(dest)['complete']:return
    started=time.time();am=load_model(m)
    old_path=am.run/'eval/predictions_test_last.jsonl'
    official=[json.loads(s) for s in old_path.read_text().splitlines()]
    queries=[r['query_id'] for r in official]
    assert len(set(queries))==len(queries)==512
    assert sum(r['label'] for r in official)==256
    assert set(queries)<=set(am.store.indices('test').tolist())
    labels=[int(am.store.arrays['label'][q]) for q in queries]
    assert labels==[r['label'] for r in official]
    identity=dict(model=m,checkpoint=am.checkpoint,fingerprint=am.store.fingerprint,
        queries=queries,labels=labels,batch=batch,precision='bf16',compact_finished=False,
        generation='shared full greedy rollout, unedited; exact decode logits captured',
        old_eval_sha256=sha_file(old_path))
    data=read(dest) if dest.exists() else dict(identity=identity,complete=False,rows=[])
    assert data['identity']==identity
    assert [r['query'] for r in data['rows']]==queries[:len(data['rows'])]
    model=CompiledInference(am.model).eval()
    for start in range(len(data['rows']),len(queries),batch):
        qs=queries[start:start+batch];prompts=[am.example(q,'test').prompt for q in qs]
        capture=CapturedDecode(model,[len(p) for p in prompts])
        with torch.inference_mode():
            generated=generate(capture,prompts,'dfs_state',am.tok,'bf16',
                cot_margin=am.cfg.protocol.cot_margin,compact_finished=False)
        for local,(q,g) in enumerate(zip(qs,generated)):
            gg=graph(am,q);label=int(am.store.arrays['label'][q]);trace=g['trace_tokens']
            audit=replay(trace,g['pred'],*gg,am.tok,label=label,interrupted=g['cot_interrupted'])
            detail=audit_continuation(trace,*gg,am.tok);rr=detail['records'];first=audit['first']
            sites=[];exclusions=[]
            if first:
                onset=first['token']-1
                for offset in [-16,-4,-1,0]:
                    pos=onset+offset
                    if pos<0:continue
                    if pos>=len(trace) or pos>=len(capture.columns):
                        exclusions.append(dict(offset=offset,reason='unobserved_position'));continue
                    if trace[pos]==am.tok.stoi.get('<STOP>'):
                        exclusions.append(dict(offset=offset,reason='artificial_stop'));continue
                    allowed=legal_tokens(trace[:pos],gg,am.tok)
                    if not allowed:
                        exclusions.append(dict(offset=offset,reason='no_legal_DFS_continuation'));continue
                    if offset<0 and trace[pos] not in allowed:
                        exclusions.append(dict(offset=offset,reason='legal_cancellation_control'));continue
                    s=scores(capture.columns[pos][local],allowed,trace[pos],am.tok)
                    # No full-prefix recomputation: this is the exact vector
                    # from which the shared generator selected this token.
                    assert s['exact_argmax_match'],(m['id'],q,pos,s['argmax'],trace[pos])
                    assert (trace[pos] in allowed)==(offset<0)
                    sites.append(dict(offset=offset,position=pos,**s))
            data['rows'].append(dict(query=q,label=label,pred=g['pred'],correct=g['pred']==label,
                trace=trace,trace_valid=audit['trace_valid'],literal_valid=audit['literal_valid'],
                terminal=audit['terminal'],execution_complete=audit['execution_complete'],
                interrupted=g['cot_interrupted'],generation_limit=g['generation_limit_reached'],
                first=first,true_marks=audit['true_marks'],false_marks=audit['false_marks'],
                repairs=audit['repairs'],failed_repairs=audit['failed_repairs'],
                raw_mistakes=audit['raw_mistake_tokens'],bad_records=sum(r['bad'] for r in rr),
                scored_records=len(rr),stopped_on_illegal_action=detail['stopped_on_illegal_action'],
                at_goal_scored=any(r['at_goal'] for r in rr),sites=sites,exclusions=exclusions,
                trace_sha256=__import__('hashlib').sha256(np.asarray(trace,np.int32).tobytes()).hexdigest()))
        write(dest,data);print('FULL',m['id'],len(data['rows']),512,'seconds',round(time.time()-started),flush=True)
        del capture,generated;gc.collect()
    assert sha_file(am.run/'checkpoints/latest.pt')==am.checkpoint['sha256']
    data.update(complete=True,elapsed=time.time()-started);write(dest,data)
    del model,am;gc.collect();torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=int,default=128);a=p.parse_args()
    os.chdir(ROOT);torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.18)
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(MANIFEST.read_text())
    plan=dict(schema='coherent_full_exact_logits_v1',manifest_sha256=sha_file(MANIFEST),
        code_sha256=sha_file(Path(__file__)),batch=a.batch,models=8,queries_per_model=512,
        labels='256 reachable + 256 unreachable',task='main',
        source_sha256={str(p.relative_to(ROOT)):sha_file(p) for p in [
            ROOT/'src/cot_navigation/evaluation/rollout.py',ROOT/'src/cot_navigation/protocols/correction_replay.py']})
    if (OUT/'plan.json').exists():assert json.loads((OUT/'plan.json').read_text())==plan
    else:atomic_json(OUT/'plan.json',plan)
    for m in manifest['models']:
        print('MODEL',m['id'],flush=True);run_model(m,a.batch)
    atomic_json(OUT/'status.json',dict(complete=True,models=8))
    print('COMPLETE FULL EXACT',flush=True)


if __name__=='__main__':main()
