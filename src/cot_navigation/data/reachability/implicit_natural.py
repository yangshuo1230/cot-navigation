"""Offline natural-error filtering; training only splices indexed candidate spans.

An eligible edit preserves the first PUSH choice, has a later return to the
same node, and leaves all omitted nodes available on that return. Only one
record per current node is edited; later records and every action stay clean.
"""
import copy
from collections import Counter
from dataclasses import replace

import numpy as np

from cot_navigation.data.reachability.mistakes import records,audit_reference
from cot_navigation.data.reachability.paired_natural import PairedNaturalPool,identity,pool_path
from cot_navigation.data.reachability.shards import atomic_json,atomic_savez,mark_complete,is_complete,load_json,file_sha256


def eligible_events(row,events,tok):
    recs=records(row,tok)
    by_start={r['start']:i for i,r in enumerate(recs)}
    next_visit={};future={}
    for i in range(len(recs)-1,-1,-1):
        cur=recs[i]['stack'][-1]
        if cur in future:next_visit[i]=future[cur]
        future[cur]=i
    selected=[];edited_nodes=set()
    for e in events:
        i=by_start[e['start']];rec=recs[i];cur=rec['stack'][-1]
        predicted=list(e['predicted'])
        if cur in edited_nodes or i not in next_visit:continue
        if len(rec['action'])!=2 or rec['action'][0]!=tok.id('<PUSH>'):continue
        choice=rec['action'][1]
        if not predicted or predicted[0]!=choice or predicted.count(choice)!=1:continue
        if any(not tok.node_lo<=v<tok.node_lo+tok.n_node_tokens for v in predicted):continue
        if len(predicted)==len(set(predicted)) and set(predicted)==set(rec['cands']):continue
        j=next_visit[i];later=recs[j]
        # Return must really follow POP, not just a repeated printing of a node.
        if j<=i+1 or recs[j-1]['action']!=[tok.id('<POP>')]:continue
        missing=set(rec['cands'])-set(predicted)
        if not missing<=set(later['cands']):continue
        selected.append({**e,'return_start':later['start']});edited_nodes.add(cur)
    return selected


def replace_candidates(row,events,tok,cfg):
    tokens=[];cursor=0;accepted=[];deltas=[]
    for e in events:
        lo,hi=int(e['lo']),int(e['hi']);pred=list(e['predicted'])
        if lo<cursor:raise ValueError('overlapping implicit candidate replacements')
        tokens.extend(row.tokens[cursor:lo]);start=len(tokens);tokens.extend(pred)
        accepted.append(dict(candidate_start=start,candidate_end=len(tokens),
            original_candidates=row.tokens[lo:hi],original_start=int(e['start']),
            original_end=int(e['end']),action_start=int(e['action']),
            return_original_start=int(e['return_start']),predicted=pred))
        deltas.append((hi,len(pred)-(hi-lo)));cursor=hi
    if not accepted:return row
    tokens.extend(row.tokens[cursor:])
    def shifted(pos):return pos+sum(delta for end,delta in deltas if end<=pos)
    for e in accepted:
        e['action_start']=shifted(e['action_start'])
        e['return_start']=shifted(e['return_original_start'])
    answer=shifted(row.answer_index)
    if len(tokens)>cfg.model.max_seq_len:raise ValueError('implicit trajectory exceeds context; never truncate repair')
    if tok.id('<MISTAKE>') in tokens:raise ValueError('implicit data must not contain MISTAKE')
    return replace(row,tokens=tokens,answer_index=answer,
        trace_indices=list(range(row.prompt_len,answer))+[answer+1],
        meta={**row.meta,'mistake':True,'mistake_field':'cands','paired_natural':True,
              'implicit_revisit':True,'natural_events':accepted})


def prepare_pool(source,prepared,cfg,tok,*,source_root):
    path=pool_path(source,cfg,tok)
    if is_complete(path) and load_json(path.with_suffix('.json'))['identity']==identity(source,cfg,tok):
        return path
    raw_cfg=copy.deepcopy(cfg);raw_cfg.protocol.paired_error_style='explicit'
    raw_cfg.protocol.mistake_cache_root=source_root
    raw=PairedNaturalPool(source,prepared,raw_cfg,tok);raw_path=pool_path(source,raw_cfg,tok)
    header=load_json(raw_path.with_suffix('.json'))
    n=len(raw.arrays['covered']);offsets=np.zeros(n+1,dtype=np.int64)
    origin=np.zeros(n,dtype=np.uint8);plans=[];predictions=[];pred_offsets=[0];returns=[]
    stats=Counter();examples=[]
    queries=np.searchsorted(prepared.arrays['query_offsets'],np.arange(n),side='right')-1
    for row_id in range(n):
        if raw.arrays['origin'][row_id]==1:
            index=int(queries[row_id]);variant=int(row_id-prepared.arrays['query_offsets'][index])
            row=prepared.row(index,variant)
            events=eligible_events(row,raw.events(index,variant),tok)
            stats['raw_natural_variants']+=1
            if events:
                recs=records(row,tok);audit_reference(row,recs,tok,fifo=False)
                changed=replace_candidates(row,events,tok,cfg)
                altered=records(changed,tok)
                assert len(altered)==len(recs)
                assert all(a['action']==b['action'] and a['stack']==b['stack'] and a['visited']==b['visited']
                           for a,b in zip(recs,altered))
                stats['eligible_variants']+=1;stats[f'label{row.label}_variants']+=1
                stats['events']+=len(events);stats['max_events']=max(stats['max_events'],len(events))
                stats['token_delta']+=len(changed.tokens)-len(row.tokens)
                if len(examples)<3:
                    examples.append(dict(query=index,variant=variant,label=row.label,events=events[:2]))
                origin[row_id]=1
                for e in events:
                    plans.append([e[k] for k in ['start','end','lo','hi','action']])
                    predictions.extend(e['predicted']);pred_offsets.append(len(predictions));returns.append(e['return_start'])
                    before=set(row.tokens[e['lo']:e['hi']]);after=set(e['predicted'])
                    stats['with_additions']+=int(bool(after-before));stats['with_omissions']+=int(bool(before-after))
                    stats['with_duplicates']+=int(len(after)<len(e['predicted']))
        offsets[row_id+1]=len(plans)
    if not stats['label0_variants'] or not stats['label1_variants']:
        raise ValueError(f'no implicit error coverage for both labels: {source.root} {stats}')
    checksum=atomic_savez(path,covered=raw.arrays['covered'],origin=origin,event_offsets=offsets,
        plans=np.asarray(plans,dtype=np.int32).reshape(-1,5),predictions=np.asarray(predictions,dtype=np.int32),
        prediction_offsets=np.asarray(pred_offsets,dtype=np.int64),return_starts=np.asarray(returns,dtype=np.int32))
    metadata=dict(identity=identity(source,cfg,tok),artificial_fraction=0,
        source_pool_path=str(raw_path),source_pool_sha256=file_sha256(raw_path),
        raw_file=header['raw_file'],raw_sha256=header['raw_sha256'],
        statistics={**dict(stats),'natural_variants':stats['eligible_variants'],'canonical_variants':n},
        examples=examples,audited_all_eligible=True)
    atomic_json(path.with_suffix('.json'),metadata);mark_complete(path,checksum)
    print('IMPLICIT POOL READY',source.root,dict(stats),flush=True)
    return path


def prepare_member(config,root,source_root):
    from cot_navigation.config import load_config
    from cot_navigation.protocols.tokenizer import Tokenizer
    from cot_navigation.data.reachability.dataset import ContextStore
    from cot_navigation.data.reachability.scale_prepared import ScalePreparedRows
    cfg=load_config([config]);tok=Tokenizer.from_config(cfg);source=ContextStore(root)
    return str(prepare_pool(source,ScalePreparedRows(source,cfg,tok),cfg,tok,source_root=source_root))


def audit_pool(pool,tok):
    """Independently check every retained variant, including shifted return spans."""
    eligible=np.flatnonzero(pool.arrays['origin']==1);query_ids=set();event_count=0
    for row_id in eligible:
        index=int(np.searchsorted(pool.prepared.arrays['query_offsets'],row_id,side='right')-1)
        variant=int(row_id-pool.prepared.arrays['query_offsets'][index]);query_ids.add(index)
        clean=pool.prepared.row(index,variant);original=records(clean,tok)
        audit_reference(clean,original,tok,fifo=False)
        got=pool.apply(clean,index,variant);changed=records(got,tok)
        assert len(original)==len(changed)
        assert got.label==clean.label and got.tokens[:got.prompt_len]==clean.tokens[:clean.prompt_len]
        assert got.tokens[got.answer_index:]==clean.tokens[clean.answer_index:]
        assert tok.id('<MISTAKE>') not in got.tokens
        before={r['start']:r for r in original};after={r['start']:r for r in changed};seen=set()
        for a,b in zip(original,changed):
            assert a['stack']==b['stack'] and a['visited']==b['visited'] and a['action']==b['action']
        for e in got.meta['natural_events']:
            rec=before[e['original_start']];cur=rec['stack'][-1]
            assert cur not in seen;seen.add(cur)
            assert rec['action']==[tok.id('<PUSH>'),e['predicted'][0]]
            assert set(rec['cands'])!=set(e['predicted']) or len(set(e['predicted']))<len(e['predicted'])
            returned=after[e['return_start']];gold_return=before[e['return_original_start']]
            assert returned['stack'][-1]==cur and returned['cands']==gold_return['cands']
            assert (set(rec['cands'])-set(e['predicted']))<=set(returned['cands'])
            assert got.tokens[e['action_start']:e['action_start']+2]==rec['action']
            event_count+=1
    return dict(eligible_variants=len(eligible),eligible_queries=len(query_ids),events=event_count,
                no_marker=True,all_actions_unchanged=True,all_next_revisits_clean=True)
