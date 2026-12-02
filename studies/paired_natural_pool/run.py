"""Query-aligned full-coverage DFS error pool, with resumable natural mining.

All 50k training queries x four canonical variants x every candidate field.
Natural errors are model completions on the exact clean prefix. Variants
without a fitting natural error remain clean; artificial edits are forbidden.
No navigation model is trained by this entry point.
"""
import argparse
from collections import Counter
from contextlib import nullcontext
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TORCHINDUCTOR_COMPILE_THREADS']:
    os.environ.setdefault(k,'2')
os.environ['WANDB_MODE']='disabled'
NAME = 'paired_natural_full_20261104'
OUT = ROOT/'outputs/data_preparation'/NAME
POOL = ROOT/'data/natural_correction'/NAME
SOURCE = ROOT/'outputs/correction_all_positions_v2/launches/dfs_all_positions_equal400k_20261103/dfs_state/l6_p30/s0/resolved_config.yaml'
ORIGINAL_CONFIG = ROOT/'configs/generated/paired_natural_full_20261104/dfs_state.yaml'


def write_json(path,data):
    from cot_navigation.data.shards import atomic_json
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(path,data)


def write_gzip(path,data,*,assist=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(f'.{os.getpid()}.tmp' if assist else '.tmp')
    with gzip.open(temp,'wt',encoding='utf-8',compresslevel=3) as f:
        json.dump(data,f,separators=(',',':'))
    if not assist:
        temp.replace(path)
        return
    try:
        # A helper must never overwrite a chunk committed by the main worker.
        os.link(temp,path)
    except FileExistsError:
        pass
    finally:
        temp.unlink()


def audit_pair(clean,wrong,events,tok):
    """Remove inserted records and require byte-for-byte original trajectory."""
    from cot_navigation.data.natural_mistakes import describe_error
    if not events:
        assert wrong is clean
        return
    recovered=[];cursor=0
    graph_nodes={t for t in clean.tokens[:clean.prompt_len] if tok.node_lo<=t<tok.node_lo+tok.n_node_tokens}
    for e in wrong.meta['natural_events']:
        recovered.extend(wrong.tokens[cursor:e['bad_start']]);cursor=e['repair_start']
        if wrong.tokens[e['repair_start']:e['repair_end']]!=clean.tokens[e['original_start']:e['original_end']]:
            raise ValueError('paired repair is not identical to canonical record')
    recovered.extend(wrong.tokens[cursor:])
    assert recovered==clean.tokens and clean.label==wrong.label and clean.prompt_len==wrong.prompt_len
    assert wrong.tokens[wrong.answer_index]==tok.label_id(clean.label)
    # Natural events have already been checked during mining; verify all stored edits independently.
    for e in events:
        assert describe_error(clean.tokens[e['lo']:e['hi']],e['predicted'],[],graph_nodes) is not None


def assist_chunks(work,target,total):
    """Claim chunks from the end while the original worker advances from the front."""
    from cot_navigation.data.shards import is_complete
    from cot_navigation.experiments.scheduler import file_lock

    claims=work/'assist_claims'
    for chunk in reversed(range(total)):
        try:
            state=json.loads((work/'status.json').read_text())
        except FileNotFoundError:
            return
        if (is_complete(target) or state.get('phase')!='mining'
                or chunk<state['chunks']+8):
            return
        part=work/'parts'/f'{chunk:05d}.json.gz'
        if part.exists():
            continue
        try:
            with file_lock(claims/f'{chunk:05d}.lock',blocking=False):
                if not part.exists():
                    yield chunk
        except RuntimeError as exc:
            if not str(exc).startswith('another launcher owns '):
                raise


def worker(config,scale_id,donor_run=None,*,assist=False):
    import numpy as np
    import torch
    from cot_navigation.config import load_config
    from cot_navigation.data.dataset import ContextStore
    from cot_navigation.data.scale_prepared import ScalePreparedRows
    from cot_navigation.data.mistakes import records,audit_reference
    from cot_navigation.data.natural_mistakes import describe_error
    from cot_navigation.data.paired_natural import identity,pool_path,insert_events
    from cot_navigation.data.mine_natural_candidates import complete_fields
    from cot_navigation.data.shards import atomic_savez,file_sha256,mark_complete,is_complete
    from cot_navigation.experiments.scheduler import file_lock
    from cot_navigation.models.transformer import build_model
    from cot_navigation.models.compiled_inference import CompiledInference
    from cot_navigation.protocols.tokenizer import Tokenizer
    from cot_navigation.training.checkpoint import load_checkpoint
    torch.set_num_threads(2)
    cfg=load_config([config]);source=ContextStore(cfg.train.scale_roots[scale_id])
    tok=Tokenizer.from_config(cfg);prepared=ScalePreparedRows(source,cfg,tok)
    spec=identity(source,cfg,tok);target=pool_path(source,cfg,tok)
    work=OUT/f'n{source.arrays["n_nodes"][0]}' if 'n_nodes' in source.arrays else OUT/f'scale{scale_id}'
    work.mkdir(parents=True,exist_ok=True)
    with (nullcontext() if assist else file_lock(work/'.lock',blocking=False)):
        if is_complete(target):
            assert json.loads(target.with_suffix('.json').read_text())['identity']==spec
            if not assist:
                write_json(work/'status.json',dict(complete=True,pool=str(target),reused=True))
            return
        old=donor_run or ROOT/'outputs/scale_v1/launches/scale_v1_s0/context/curriculum'/cfg.protocol.name
        donor_cfg=load_config([old/'resolved_config.yaml']);donor_tok=Tokenizer.from_config(donor_cfg)
        assert tok.itos[:len(donor_tok)]==donor_tok.itos
        checkpoints=[old/'checkpoints'/name for name in ['best.pt','latest.pt']]
        blobs=[load_checkpoint(p,map_location='cpu') for p in checkpoints]
        donors=[dict(checkpoint=str(p),sha256=file_sha256(p),step=b['step']) for p,b in zip(checkpoints,blobs)]
        model=build_model(donor_cfg.model,len(donor_tok),pad_id=donor_tok.pad).cuda().eval()
        inference=CompiledInference(model).eval()
        ids=source.indices('train');chunk_size=128;total=(len(ids)+chunk_size-1)//chunk_size
        started=time.perf_counter();new_fields=0;finished=0;new_chunks=0
        # Packing context does not affect donor prompts. Reuse already mined
        # chunks if only the repair budget is increased.
        mining_identity={k:v for k,v in spec.items() if k!='packing_max_seq_len'}
        header=dict(identity=mining_identity,donors=donors,chunk_size=chunk_size)
        chunk_ids=assist_chunks(work,target,total) if assist else range(total)
        for chunk_id in chunk_ids:
            start=chunk_id*chunk_size
            chunk_file=work/'parts'/f'{chunk_id:05d}.json.gz'
            if chunk_file.exists():
                with gzip.open(chunk_file,'rt') as f:previous=json.load(f)
                assert previous['header']==header
                finished+=len(previous['rows']);continue
            rows=[];contexts=[];counts=Counter();malformed=[]
            for index in ids[start:start+chunk_size]:
                index=int(index)
                for variant in range(prepared.variants(index)):
                    row=prepared.row(index,variant);recs=records(row,tok)
                    audit_reference(row,recs,tok,fifo=False)
                    key=len(rows);rows.append(dict(index=index,variant=variant,events=[]))
                    donor=(cfg.protocol.mistake_seed+index*104729+variant*1009)%2
                    for rec in recs:
                        lo,hi=rec['spans']['cands']
                        contexts.append(dict(key=key,donor=donor,prefix=row.tokens[:lo],correct=rec['cands'],visited=rec['visited'],
                            event=dict(start=rec['start'],end=rec['end'],lo=lo,hi=hi,action=rec['action_start'])))
            with torch.inference_mode():
                for donor in [0,1]:
                    model.load_state_dict(blobs[donor]['model'])
                    todo=sorted([c for c in contexts if c['donor']==donor],key=lambda c:len(c['prefix']))
                    for begin in range(0,len(todo),32):
                        batch=todo[begin:begin+32]
                        preds=complete_fields(inference,[c['prefix'] for c in batch],donor_tok,cap=model.max_seq_len)
                        for case,(pred,reason) in zip(batch,preds):
                            counts['fields']+=1;counts[reason]+=1
                            if reason!='closed':
                                malformed.append(dict(key=case['key'],event=case['event'],predicted=pred,reason=reason));continue
                            nodes={t for t in case['prefix'] if tok.node_lo<=t<tok.node_lo+tok.n_node_tokens}
                            features=describe_error(case['correct'],pred,case['visited'],nodes)
                            if features is not None:
                                rows[case['key']]['events'].append(dict(**case['event'],predicted=pred,features=features))
                                counts['natural_events']+=1
            for row in rows:row['events'].sort(key=lambda e:e['start'])
            if not assist or not is_complete(target):
                write_gzip(chunk_file,dict(header=header,rows=rows,counts=dict(counts),malformed=malformed),
                           assist=assist)
            finished+=len(rows);new_fields+=counts['fields'];new_chunks+=1
            elapsed=time.perf_counter()-started
            state=dict(complete=False,phase='mining',chunks=chunk_id+1,total_chunks=total,
                       variants_mined=finished,fields_per_second=new_fields/max(elapsed,1),
                       elapsed_seconds=elapsed,rough_remaining_seconds=(total-chunk_id-1)*elapsed/new_chunks)
            if not assist:
                write_json(work/'status.json',state)
            else:
                state=dict(chunk=chunk_id,fields=counts['fields'],elapsed_seconds=elapsed)
            print(json.dumps(state),flush=True)
        if assist:
            return
        # Consolidate sparse plans; retain raw natural observations and fallback provenance.
        write_json(work/'status.json',dict(complete=False,phase='packing_and_full_pair_audit',chunks=total,total_chunks=total))
        plans=[];predictions=[];pred_offsets=[0];row_events={};stats=Counter();query_natural=set();query_seen=set()
        count=len(prepared.arrays['fields']);covered=np.zeros(count,dtype=np.bool_);origin=np.zeros(count,dtype=np.uint8)
        raw_path=target.with_suffix('.raw.jsonl.gz');raw_path.parent.mkdir(parents=True,exist_ok=True)
        temp=raw_path.with_suffix('.tmp')
        with gzip.open(temp,'wt',encoding='utf-8',compresslevel=3) as raw:
            raw.write(json.dumps(dict(header=header))+'\n')
            for part in sorted((work/'parts').glob('*.json.gz')):
                with gzip.open(part,'rt') as f:piece=json.load(f)
                stats.update(piece['counts'])
                for entry in piece['rows']:
                    index,variant=entry['index'],entry['variant'];clean=prepared.row(index,variant)
                    row_id=int(prepared.arrays['query_offsets'][index])+variant
                    assert not covered[row_id];covered[row_id]=True;query_seen.add(index)
                    natural=entry['events'];stats['train_variants']+=1
                    if natural:query_natural.add(index);stats['variants_with_natural_errors']+=1
                    else:stats['variants_without_natural_errors']+=1
                    wrong=insert_events(clean,natural,tok,cfg)
                    if not wrong.meta.get('natural_events'):
                        chosen=[];stats['clean_variants']+=1
                        if natural:stats['natural_present_but_no_full_repair_fits']+=1
                    else:
                        accepted={e['original_start'] for e in wrong.meta['natural_events']}
                        chosen=[e for e in natural if e['start'] in accepted]
                        origin[row_id]=1;stats['natural_variants']+=1
                        stats['natural_events_not_fitting']+=len(natural)-len(chosen)
                    audit_pair(clean,wrong,chosen,tok)
                    assert len(wrong.tokens)<=cfg.model.max_seq_len
                    row_events[row_id]=chosen
                    stats['packed_events']+=len(chosen)
                    stats['added_tokens']+=len(wrong.tokens)-len(clean.tokens)
                    stats['max_packed_tokens']=max(stats['max_packed_tokens'],len(wrong.tokens))
                    stats['packed_over_4096']+=int(len(wrong.tokens)>4096)
                    raw.write(json.dumps(dict(**entry,origin=int(origin[row_id]),packed=chosen),separators=(',',':'))+'\n')
                if piece['malformed']:raw.write(json.dumps(dict(malformed=piece['malformed']))+'\n')
        temp.replace(raw_path)
        offsets=[0]
        for row_id in range(count):
            for e in row_events.get(row_id,[]):
                plans.append([e[k] for k in ['start','end','lo','hi','action']])
                predictions.extend(e['predicted']);pred_offsets.append(len(predictions))
            offsets.append(len(plans))
        assert int(covered.sum())==sum(prepared.variants(int(i)) for i in ids)
        assert query_seen==set(map(int,ids)) and len(ids)==50000
        for split in ['val','test']:
            for i in source.indices(split):
                a,b=prepared.arrays['query_offsets'][int(i):int(i)+2]
                assert not covered[int(a):int(b)].any()
        stats['train_queries']=len(query_seen);stats['queries_without_any_natural_error']=len(query_seen-query_natural)
        atomic_savez(target,plans=np.asarray(plans,dtype=np.int32).reshape(-1,5),
            predictions=np.asarray(predictions,dtype=np.int32),prediction_offsets=np.asarray(pred_offsets,dtype=np.int64),
            event_offsets=np.asarray(offsets,dtype=np.int64),covered=covered,origin=origin)
        report=dict(identity=spec,donors=donors,statistics=dict(stats),
            no_natural_error_fraction=stats['variants_without_natural_errors']/stats['train_variants'],
            artificial_fraction=0.,
            raw_file=str(raw_path),raw_sha256=file_sha256(raw_path),
            audit='all train query/variants covered; held-out excluded; every insertion removed recovers full clean tokens exactly',
            seconds=time.perf_counter()-started)
        write_json(target.with_suffix('.json'),report);mark_complete(target,file_sha256(target))
        write_json(work/'status.json',dict(complete=True,pool=str(target),**report))
        # Parts are recovery files only; the consolidated raw file preserves their observations.
        for part in (work/'parts').glob('*.json.gz'):part.unlink()
        print('COMPLETE',json.dumps(report),flush=True)


def main():
    global NAME, OUT, POOL
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--background',action='store_true');p.add_argument('--execute',action='store_true')
    p.add_argument('--worker',type=int);p.add_argument('--config',type=Path)
    p.add_argument('--name',default=NAME);p.add_argument('--donor-run',type=Path)
    p.add_argument('--assist',action='store_true')
    a=p.parse_args();os.chdir(ROOT)
    if not a.name or Path(a.name).name != a.name or a.name in {'.','..'}:
        p.error('--name must be a single directory name')
    if a.donor_run is not None and a.name == NAME:
        p.error('an alternate donor requires a new pool name')
    NAME=a.name;OUT=ROOT/'outputs/data_preparation'/NAME;POOL=ROOT/'data/natural_correction'/NAME
    options=['--name',NAME]
    if a.donor_run is not None:
        a.donor_run=a.donor_run.resolve()
        options+=['--donor-run',str(a.donor_run)]
    if a.worker is not None:
        try:worker(a.config,a.worker,a.donor_run,assist=a.assist)
        except Exception as exc:
            tag=f'assist{os.getpid()}_' if a.assist else ''
            write_json(OUT/f'failure_{tag}scale{a.worker}.json',dict(error=str(exc)));raise
        return
    import yaml
    cfg=yaml.safe_load((SOURCE if SOURCE.is_file() else ORIGINAL_CONFIG).read_text())
    cfg['protocol'].update(mistake_source='natural_paired',mistake_cache_root=str(POOL),mistake_seed=0,
                           paired_clean_max_seq_len=4096)
    cfg['model']['max_seq_len']=8192
    config=ROOT/'configs/generated'/NAME/'dfs_state.yaml';config.parent.mkdir(parents=True,exist_ok=True)
    text=yaml.safe_dump(cfg,sort_keys=False)
    config.write_text(text)
    from cot_navigation.config import load_config
    load_config([config])
    write_json(OUT/'plan.json',dict(protocol='dfs_state',queries_per_scale=50000,variants_per_query=4,
        scales=cfg['train']['scale_roots'],fields='every candidate field; no position cap',
        artificial='forbidden; variants without fitting natural errors remain clean',
        training_sampling='same sampled query and variant; no cross-query replacement',pool=str(POOL),
        donor_run=str(a.donor_run) if a.donor_run else None))
    if a.background:
        with (OUT/'run.log').open('a') as log:
            child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--execute',*options],cwd=ROOT,
                env={**os.environ,'PYTHONUNBUFFERED':'1'},stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write_json(OUT/'process.json',dict(pid=child.pid));print('BACKGROUND PID',child.pid);return
    if not a.execute:print('PREPARED; use --background to generate; no training launched');return
    from cot_navigation.runtime.launch import idle_gpus
    from cot_navigation.experiments.scheduler import file_lock
    with file_lock(OUT/'.lock',blocking=False):
        gpus=[g['index'] for g in idle_gpus() if g['idle']]
        if len(gpus)<6:raise RuntimeError('Need six idle GPUs for parallel data mining; no busy GPU will be shared')
        children=[];logs=[]
        for i,gpu in enumerate(gpus[:6]):
            log=(OUT/f'scale{i}.log').open('a');logs.append(log)
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker',str(i),'--config',str(config),*options],
                cwd=ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'PYTHONUNBUFFERED':'1'},
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            children.append(proc)
        write_json(OUT/'processes.json',[dict(scale=i,gpu=gpus[i],pid=p.pid) for i,p in enumerate(children)])
        codes=[p.wait() for p in children]
        for log in logs:log.close()
        write_json(OUT/'status.json',dict(complete=not any(codes),exit_codes=codes,training_launched=False))
        if any(codes):raise RuntimeError(f'Data workers failed: {codes}; see scale logs')


if __name__=='__main__':main()
