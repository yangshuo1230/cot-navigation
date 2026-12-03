"""Natural behavior protocol v3: mixed labels, final checkpoints, reusable tokens.

Uses the common generator/replay, never the positive-only v1/v2 runner.
Atomic batch snapshots permit resuming without duplicating natural trajectories.
"""
import argparse
from collections import Counter
import gc
import gzip
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('CUDA_VISIBLE_DEVICES','0');os.environ['WANDB_MODE']='disabled'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TORCHINDUCTOR_COMPILE_THREADS']:os.environ.setdefault(k,'2')
CODE_ROOT=Path(__file__).resolve().parents[4]
ROOT=Path(os.environ.get('COT_ARTIFACT_ROOT',Path.cwd())).resolve()
import numpy as np
import torch
from cot_navigation.analysis.reachability.common import AnalysisModel
from cot_navigation.analysis.reachability.natural_event_audit import analyze,SCOPES
from cot_navigation.config import load_config
from cot_navigation.data.reachability.dataset import ContextStore
from cot_navigation.data.reachability.scale_prepared import ScalePreparedRows
from cot_navigation.evaluation.reachability.rollout import generate
from cot_navigation.tools.artifacts import artifact_path,atomic_json,sha_file
from cot_navigation.analysis.reachability.retained_checkpoint import checkpoint_for
from cot_navigation.models.compiled_inference import CompiledInference
from cot_navigation.protocols.tokenizer import Tokenizer

from cot_navigation.evaluation.reachability.mixed_classification import classify

TASKS=['n32','n64','main','deep','hard']
DEFAULT_COHORT=ROOT/'studies/correction_all_positions_grid/cohorts/dfs_paired_matched400k_s0123_20261104.json'
DEFAULT_OUT=ROOT/'outputs/analysis/correction_behavior/paired_matched_mixed_20261105'


def read(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return json.load(f)


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    with gzip.open(temp,'wt',encoding='utf-8',compresslevel=3) as f:json.dump(data,f,separators=(',',':'),allow_nan=False)
    temp.replace(path)


def prepare(cohort,out,batch,reference=None):
    receipt_path = reference or out/'plan.json'
    frozen = json.loads(receipt_path.read_bytes()) if reference or receipt_path.is_file() else {}
    receipts = {m['id']:m for m in frozen.get('models',[])}
    manifest=json.loads(cohort.read_text())
    model_ids=[m['id'] for m in manifest['models']]
    if not model_ids or len(model_ids)!=len(set(model_ids)):
        raise ValueError('cohort must contain a nonempty set of unique model IDs')
    models=[];tasks={}
    for m in sorted(manifest['models'],key=lambda m:(m['layers'],m['error_rate'],m['seed'])):
        folder=artifact_path(ROOT/m['run']);cfg=load_config([folder/'resolved_config.yaml'])
        assert cfg.train.max_steps==m['expected_final_step']==400000
        assert cfg.model.layers==m['layers'] and cfg.train.model_seed==m['seed']
        assert cfg.model.max_seq_len==8192 and cfg.protocol.name=='dfs_state'
        assert not (folder/'DEPRECATED.json').exists()
        checkpoint=checkpoint_for(folder,400000,receipts.get(m['id'],{}).get('checkpoint_sha256'),out/'verified-weights')
        models.append(dict(m,checkpoint_name='latest.pt',checkpoint_step=400000,
            checkpoint_sha256=sha_file(checkpoint),config_sha256=sha_file(folder/'resolved_config.yaml')))
        roots=dict(x.split('=',1) for x in cfg.evaluation.extra_sets);roots['main']=cfg.data.root
        for task in TASKS:
            tag='last' if task=='main' else 'last-'+task
            p=folder/'eval'/f'predictions_test_{tag}.jsonl'
            old=[json.loads(s) for s in p.read_text().splitlines()]
            meta=json.loads(p.with_name(f'free_test_{tag}.json').read_text())
            assert meta['training_step']==meta['checkpoint_step']==400000
            queries=[r['query_id'] for r in old];labels=[int(r['label']) for r in old]
            assert len(queries)==len(set(queries))==512 and sum(labels)==256
            root=roots[task];source=ContextStore(ROOT/root)
            assert set(queries)<=set(source.indices('test').tolist())
            assert source.arrays['label'][queries].tolist()==labels
            identity=dict(root=root,fingerprint=source.fingerprint,queries=queries,labels=labels)
            if task in tasks:assert tasks[task]==identity
            else:tasks[task]=identity
            del source
    sources=[Path(__file__),Path(__file__).with_name('common.py'),Path(__file__).with_name('retained_checkpoint.py'),CODE_ROOT/'src/cot_navigation/analysis/reachability/natural_event_audit.py',
        CODE_ROOT/'src/cot_navigation/analysis/reachability/error_continuation.py',CODE_ROOT/'src/cot_navigation/protocols/correction_replay.py',
        CODE_ROOT/'src/cot_navigation/evaluation/reachability/rollout.py',CODE_ROOT/'src/cot_navigation/models/compiled_inference.py']
    plan=dict(protocol='natural_behavior_v3_mixed',cohort=manifest['cohort'],models=models,tasks=tasks,
        generation=dict(batch=batch,precision='bf16',greedy=True,max_seq_len=8192,
            unedited=True,compact_finished=True,population='512 official test queries: 256 reachable + 256 unreachable',
            note='new natural trajectories; original final evaluation did not retain CoT tokens; batch may differ'),
        source_sha256={str(p.relative_to(CODE_ROOT)):sha_file(p) for p in sources})
    if reference and any(frozen.get(key)!=plan[key] for key in ('protocol','cohort','models','tasks','generation')):
        raise ValueError('cohort, weights, evaluation population or generation settings differ from the reference plan')
    out.mkdir(parents=True,exist_ok=True)
    if (out/'plan.json').exists():assert json.loads((out/'plan.json').read_text())==plan,'Frozen plan changed'
    else:atomic_json(out/'plan.json',plan)
    return plan


def summary_rows(rows):
    results={}
    for name,label in [('all',None),('reachable',1),('unreachable',0)]:
        rr=[r for r in rows if label is None or r['label']==label]
        c=Counter(n=len(rr));scopes={s:Counter() for s in SCOPES};types={s:Counter() for s in SCOPES}
        first_types=Counter();hist={k:Counter() for k in ['token','record','search_step','relative_trace']}
        for r in rr:
            a=r['audit'];c.update(trace_tokens=len(r['trace']),trace_valid=int(a['trace_valid']),
                literal_valid=int(a['literal_valid']),raw_marks=a['raw_marks'],unverifiable_marks=a['unverifiable_marks'],
                queries_with_marks=int(a['raw_marks']>0),first_error_queries=int(a['first'] is not None),
                first_detected=int(a['first_detected']),first_repaired=int(a['first_repaired']),
                whole_repaired=int(a['whole_repaired']),whole_repaired_answer_correct=int(a['whole_repaired_answer_correct'] and r['correct']),
                repair_blocks=a['repair_blocks'],unmarked_local_recoveries=a['unmarked_local_recoveries'],
                illegal_action_censored=int(a['stopped_on_illegal_action']),partial_records=int(a['trailing_partial']),
                suffix_tokens=a['unscored_suffix_tokens'],interrupted=int(r['cot_interrupted']),forced_stop=int(r['forced_stop']))
            if a['first'] is not None:
                f=a['first'];first_types[f['kind']]+=1
                for k in ['token','record','search_step']:hist[k][str(f[k])]+=1
                hist['relative_trace'][str(min(19,int(20*f['token']/max(1,len(r['trace'])))))]+=1
            for s in SCOPES:scopes[s].update(a['scopes'][s]);types[s].update(a['types'][s])
        c['first_unmarked']=c['first_error_queries']-c['first_detected']
        results[name]=dict(counts=dict(c),scopes={s:dict(v) for s,v in scopes.items()},
            types={s:dict(v) for s,v in types.items()},first_types=dict(first_types),
            first_position={k:dict(v) for k,v in hist.items()},answer=classify(rr))
    return results


def result_identity(plan, model, task):
    return dict(model=model,task=task,task_identity=plan['tasks'][task],generation=plan['generation'],sources=plan['source_sha256'])


def verify_rows(result, identity):
    if result['identity'] != identity:
        raise ValueError(f"cached result identity differs: {identity['model']['id']}, {identity['task']}")
    rows = result['rows']
    expected = identity['task_identity']
    if (len(rows)>len(expected['queries']) or (result['complete'] and len(rows)!=len(expected['queries']))
            or [r['query_id'] for r in rows] != expected['queries'][:len(rows)]
            or [r['label'] for r in rows] != expected['labels'][:len(rows)]):
        raise ValueError("cached result query order, labels or completion count differs")
    return rows


def run(plan,out):
    batch=plan['generation']['batch'];done=0;total=len(plan['models'])*len(TASKS)
    summary_path=out/'summary.json';summary=json.loads(summary_path.read_text()) if summary_path.exists() else dict(complete=False,results=[])
    def record(m,task,rows):
        item=dict(model=m,task=task,summaries=summary_rows(rows))
        summary['results']=[x for x in summary['results'] if not (x['model']['id']==m['id'] and x['task']==task)]+[item]
    for m in plan['models']:
        am=model=None
        for task in TASKS:
            path=out/'results'/f"{m['id']}__{task}.json.gz"
            ti=plan['tasks'][task];identity=result_identity(plan,m,task)
            data=read(path) if path.exists() else dict(identity=identity,complete=False,rows=[])
            verify_rows(data,identity)
            if data['complete']:
                record(m,task,data['rows'])
                done+=1
                continue
            if am is None:
                torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.18)
                torch.backends.cuda.matmul.allow_tf32=True;torch.set_float32_matmul_precision('high')
                checkpoint=checkpoint_for(artifact_path(ROOT/m['run']),400000,m['checkpoint_sha256'],out/'verified-weights')
                am=AnalysisModel(m,ROOT,device='cuda:0',checkpoint=checkpoint)
                assert am.checkpoint['sha256']==m['checkpoint_sha256'] and am.checkpoint['step']==400000
                model=CompiledInference(am.model).eval()
            store=ContextStore(ROOT/ti['root']);assert store.fingerprint==ti['fingerprint']
            reference=am.cfg
            if task=='hard':
                reference=load_config([ROOT/'outputs/hard_dag_v1/launches/hard_dag_v1_s0/context/curriculum/dfs_state/resolved_config.yaml'])
            reference_tok=Tokenizer.from_config(reference)
            assert am.tok.itos[:len(reference_tok)]==reference_tok.itos
            prepared=ScalePreparedRows(store,reference,reference_tok)
            assert [r['query_id'] for r in data['rows']]==ti['queries'][:len(data['rows'])]
            started=time.time()
            for start in range(len(data['rows']),512,batch):
                queries=ti['queries'][start:start+batch];refs=[prepared.row(q,0) for q in queries]
                with torch.inference_mode():
                    generated=generate(model,[r.tokens[:r.prompt_len] for r in refs],'dfs_state',am.tok,
                        precision='bf16',cot_margin=am.cfg.protocol.cot_margin)
                for q,ref,g in zip(queries,refs,generated):
                    nodes=store.node_vocab_ids(q,am.tok)
                    adj={nodes[u]:[nodes[v] for v in vs] for u,vs in enumerate(store.adj(q))}
                    src=nodes[int(store.arrays['s_topo'][q])];dst=nodes[int(store.arrays['t_topo'][q])]
                    y=int(store.arrays['label'][q]);trace=g['trace_tokens']
                    audit=analyze(trace,g['pred'],adj,src,dst,am.tok,label=y,prompt_len=ref.prompt_len,
                        max_seq_len=am.model.max_seq_len,interrupted=g['cot_interrupted'])
                    data['rows'].append(dict(query_id=q,label=y,pred=g['pred'],format_fail=g['format_fail'],
                        correct=bool(g['pred']==y and not g['format_fail']),distance=int(store.arrays['distance'][q]),
                        cot_interrupted=g['cot_interrupted'],forced_stop=g['forced_stop'],generation_limit=g['generation_limit_reached'],
                        prompt_len=ref.prompt_len,trace=trace,audit=audit))
                write(path,data)
                atomic_json(out/'status.json',dict(phase='running',completed=done,total=total,model=m['id'],task=task,queries=len(data['rows'])))
                print('NATURAL',m['id'],task,len(data['rows']),'/512','seconds',round(time.time()-started),flush=True)
            data['complete']=True;write(path,data);done+=1
            record(m,task,data['rows'])
            atomic_json(summary_path,summary)
            del data,prepared,store;gc.collect()
        if am is not None:
            assert sha_file(checkpoint)==m['checkpoint_sha256']
            del model,am;gc.collect();torch.cuda.empty_cache()
    if len(summary['results'])!=total:
        raise ValueError('unexpected cached summary entries')
    summary['complete']=True;atomic_json(summary_path,summary)
    atomic_json(out/'status.json',dict(phase='complete',completed=done,total=total))
    print('COMPLETE NATURAL BEHAVIOR',done,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cohort',type=Path,required=True)
    p.add_argument('--output',type=Path,default=DEFAULT_OUT);p.add_argument('--batch',type=int,default=32)
    p.add_argument('--reference-plan',type=Path,help='Frozen plan with original weight hashes and the full query population')
    p.add_argument('--prepare-only',action='store_true');args=p.parse_args();os.chdir(ROOT)
    args.output=artifact_path(args.output)
    plan=prepare(artifact_path(args.cohort),args.output,args.batch,artifact_path(args.reference_plan) if args.reference_plan else None)
    print('PLAN VERIFIED',len(plan['models']),'models, mixed 512 queries/task',flush=True)
    if not args.prepare_only:
        try:run(plan,args.output)
        except Exception as error:
            atomic_json(args.output/'failure.json',dict(type=type(error).__name__,message=str(error)));raise


if __name__=='__main__':main()
