"""Independent CPU checks of labels, error payloads, splits and live sampler states."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))


def stable_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,default=lambda x:x.tolist()).encode()).hexdigest()


def main():
    import numpy as np
    import torch
    from cot_navigation.config import load_config
    from cot_navigation.data.dataset import ContextStore
    from cot_navigation.data.scale_prepared import ScalePreparedRows
    from cot_navigation.data.paired_natural import PairedNaturalPool,pool_path
    from cot_navigation.data.mistakes import records,audit_reference
    from cot_navigation.protocols.tokenizer import Tokenizer
    from cot_navigation.data.shards import file_sha256
    from cot_navigation.training.checkpoint import load_checkpoint
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(2)
    cfg=load_config([args.run_root/'dfs_state/l9_p30/s0/resolved_config.yaml'])
    tok=Tokenizer.from_config(cfg)
    receipt=json.loads(args.run_root.with_name(args.run_root.name+'.prepared.json').read_text())
    expected={x['path']:x['sha256'] for x in receipt['audit']['pools']}
    results=[]
    for source_root in cfg.train.scale_roots:
        source=ContextStore(source_root);a=source.arrays
        prepared=ScalePreparedRows(source,cfg,tok);pool=PairedNaturalPool(source,prepared,cfg,tok)
        path=pool_path(source,cfg,tok)
        assert file_sha256(path)==expected[str(path)]
        sets={split:set(a['struct_hash'][source.indices(split)].tolist()) for split in ['train','val','test']}
        assert not (sets['train']&sets['val'] or sets['train']&sets['test'] or sets['val']&sets['test'])
        # Independent graph search over the raw edge arrays, including held-out rows.
        for index in range(len(source)):
            src,dst=int(a['s_topo'][index]),int(a['t_topo'][index])
            adj=source.adj(index);seen={src};todo=[src]
            while todo:
                node=todo.pop()
                for child in adj[node]:
                    if child not in seen:seen.add(child);todo.append(child)
            assert (dst in seen)==bool(a['label'][index]),(source_root,index,'label')
        offsets=prepared.arrays['query_offsets'];nrows=len(prepared.arrays['fields'])
        query_for_row=np.repeat(np.arange(len(source)),np.diff(offsets))
        assert np.array_equal(prepared.arrays['fields'][:,2],a['label'][query_for_row])
        assert np.array_equal(pool.arrays['covered'],a['split_id'][query_for_row]==0)
        counts=np.diff(pool.arrays['event_offsets']);plans=pool.arrays['plans']
        event_rows=np.repeat(np.arange(nrows),counts)
        assert np.all(pool.arrays['origin'][event_rows]==1)
        assert np.all((counts>0)==(pool.arrays['origin']==1))
        base=prepared.arrays['offsets'][event_rows];fields=prepared.arrays['fields'][event_rows]
        start,end,lo,hi,action=plans.T
        assert np.all((start>=fields[:,0])&(end<=fields[:,1])&(start<=lo)&(lo<=hi)&(hi<action)&(action<end))
        tokens=prepared.arrays['tokens']
        assert np.all(tokens[base+hi]==tok.id('|'))
        assert np.all(tokens[base+action-1]==tok.id('|'))
        assert np.all(tokens[base+end-1]==tok.id(';'))
        same=event_rows[1:]==event_rows[:-1]
        assert np.all(start[1:][same]>=end[:-1][same])
        predictions=pool.arrays['predictions'];po=pool.arrays['prediction_offsets']
        assert np.all((predictions>=tok.node_lo)&(predictions<tok.node_lo+tok.n_node_tokens))
        for e in range(len(plans)):
            correct=tokens[int(base[e]+lo[e]):int(base[e]+hi[e])].tolist()
            predicted=predictions[int(po[e]):int(po[e+1])].tolist()
            assert set(correct)!=set(predicted) or len(predicted)!=len(set(predicted)),(source_root,e,'not an error')
        # Replay independent symbolic transitions on sampled references, and
        # remove all inserted error records to recover the exact clean tokens.
        selected=np.random.default_rng(73).choice(source.indices('train'),256,replace=False)
        samples=0
        for query in selected:
            query=int(query)
            for variant in range(prepared.variants(query)):
                clean=prepared.row(query,variant)
                audit_reference(clean,records(clean,tok),tok,fifo=False)
                wrong=pool.apply(clean,query,variant)
                recovered=[];cursor=0
                for event in wrong.meta.get('natural_events',[]):
                    recovered.extend(wrong.tokens[cursor:event['bad_start']]);cursor=event['repair_start']
                    assert wrong.tokens[event['repair_start']:event['repair_end']]==clean.tokens[event['original_start']:event['original_end']]
                    assert wrong.tokens[event['candidate_start']:event['candidate_end']]==event['predicted']
                recovered.extend(wrong.tokens[cursor:])
                assert recovered==clean.tokens and wrong.label==clean.label
                assert len(wrong.tokens)<=8192
                samples+=1
        result=dict(root=source_root,raw_graph_queries_checked=len(source),label_errors=0,split_overlap=0,
            natural_events_checked=len(plans),invalid_event_payloads=0,paired_reference_replays=samples,
            artificial_events=0,pool_hash_matches_launch_receipt=True)
        results.append(result);print(json.dumps(result),flush=True)
        del source,prepared,pool
    # Inspect actual saved query/augmentation RNG states, not only configuration.
    states=[]
    for seed in range(4):
        b=load_checkpoint(args.run_root/f'dfs_state/l9_p30/s{seed}/checkpoints/latest.pt',map_location='cpu')
        assert b['step']==400000
        states.append(dict(seed=seed,step=b['step'],queries_seen=b['queries_seen'],tokens_seen=b['tokens_seen'],
            query_sampler_sha256=stable_hash(b['query_sampler']),augmentation_rng_sha256=stable_hash(b['augmentation_rngs']),
            full_error_token_loss=not b['arch']['mistake_mask_errors']))
    assert len({s['query_sampler_sha256'] for s in states})==1
    assert len({s['augmentation_rng_sha256'] for s in states})==1
    assert len({s['tokens_seen'] for s in states})==1
    cross_rate=[]
    for seed in [1,2,3]:
        b=load_checkpoint(args.run_root/f'dfs_state/l9_p60/s{seed}/checkpoints/latest.pt',map_location='cpu')
        if b['step']!=400000:continue
        assert stable_hash(b['query_sampler'])==states[seed]['query_sampler_sha256']
        assert stable_hash(b['augmentation_rngs'])==states[seed]['augmentation_rng_sha256']
        cross_rate.append(seed)
    args.out.mkdir(parents=True,exist_ok=True)
    report=dict(passed=True,checks=results,live_checkpoints=states,cross_rate_matched_seeds=cross_rate,
                launch_matched_exposure_audit=receipt['audit']['pools'])
    (args.out/'audit.json').write_text(json.dumps(report,indent=2))
    print('ALL CHECKS PASSED; seed2 has identical saved data sampler/augmentation states and token exposure.',flush=True)


if __name__=='__main__':main()
