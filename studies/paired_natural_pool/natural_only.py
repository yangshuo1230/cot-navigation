"""Remove artificial fallback from a completed paired pool, without donor inference."""
import gzip
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))


def main():
    import numpy as np
    from cot_navigation.config import load_config
    from cot_navigation.protocols.tokenizer import Tokenizer
    from cot_navigation.data.dataset import ContextStore
    from cot_navigation.data.scale_prepared import ScalePreparedRows
    from cot_navigation.data.paired_natural import identity,pool_path,PairedNaturalPool
    from cot_navigation.data.shards import atomic_savez,atomic_json,mark_complete,file_sha256,is_complete,load_npz
    cfg=load_config([ROOT/'configs/generated/paired_natural_full_20261104/dfs_state.yaml'])
    tok=Tokenizer.from_config(cfg);out=ROOT/'outputs/data_preparation/paired_natural_full_20261104'
    reports=[]
    for scale,source_root in enumerate(cfg.train.scale_roots):
        source=ContextStore(source_root);prepared=ScalePreparedRows(source,cfg,tok)
        target=pool_path(source,cfg,tok)
        if is_complete(target):
            reports.append(json.loads(target.with_suffix('.json').read_text()));continue
        candidates=[]
        for header in target.parent.glob('*.json'):
            spec=json.loads(header.read_text())
            if spec.get('identity',{}).get('source')==source.fingerprint and spec['identity'].get('version')==1:
                candidates.append((header,spec))
        assert len(candidates)==1,candidates
        old_header,report=candidates[0];old=old_header.with_suffix('.npz')
        arrays=load_npz(old);origin=arrays['origin'];counts=np.diff(arrays['event_offsets'])
        keep_rows=origin==1
        keep_events=np.repeat(keep_rows,counts)
        event_ids=np.flatnonzero(keep_events)
        pred_counts=np.diff(arrays['prediction_offsets'])
        keep_preds=np.repeat(keep_events,pred_counts)
        new=dict(plans=arrays['plans'][keep_events],predictions=arrays['predictions'][keep_preds],
            prediction_offsets=np.r_[0,np.cumsum(pred_counts[keep_events])].astype(np.int64),
            event_offsets=np.r_[0,np.cumsum(counts*keep_rows)].astype(np.int64),
            covered=arrays['covered'],origin=keep_rows.astype(np.uint8))
        assert len(new['plans'])==report['statistics']['natural_events']
        assert np.array_equal(new['plans'],arrays['plans'][event_ids])
        # Derive lengths from exact retained splices; do not retain artificial token overhead.
        p=new['plans'];sizes=p[:,4]-p[:,0]-(p[:,3]-p[:,2])+np.diff(new['prediction_offsets'])+2
        event_rows=np.repeat(np.arange(len(origin)),np.diff(new['event_offsets']))
        added=np.bincount(event_rows,weights=sizes,minlength=len(origin)).astype(np.int64)
        lengths=np.diff(prepared.arrays['offsets'])+added
        stats=dict(report['statistics'])
        stats.update(artificial_variants=0,removed_artificial_variants=int((origin==2).sum()),
            clean_variants=int((arrays['covered'] & ~keep_rows).sum()),
            packed_events=len(new['plans']),added_tokens=int(added.sum()),
            max_packed_tokens=int(lengths[arrays['covered']].max()),
            packed_over_4096=int(((lengths>4096)&arrays['covered']).sum()))
        raw_old=Path(report['raw_file']);raw_new=target.with_suffix('.raw.jsonl.gz')
        assert file_sha256(raw_old)==report['raw_sha256']
        temp=raw_new.with_suffix('.tmp');raw_events=0;raw_natural_rows=0
        with gzip.open(raw_old,'rt',encoding='utf-8') as src,gzip.open(temp,'wt',encoding='utf-8',compresslevel=3) as dst:
            for line in src:
                record=json.loads(line)
                if 'header' in record:
                    record['header']['identity']=identity(source,cfg,tok)
                elif 'index' in record:
                    if record['origin']==2:
                        assert not record['events']  # confirmed for all six complete pools
                        record['origin']=0;record['packed']=[]
                    assert record['origin'] in (0,1)
                    raw_events+=len(record['packed']);raw_natural_rows+=int(record['origin']==1)
                dst.write(json.dumps(record,separators=(',',':'))+'\n')
        assert raw_events==len(new['plans']) and raw_natural_rows==int(keep_rows.sum())
        temp.replace(raw_new)
        atomic_savez(target,**new)
        updated={**report,'identity':identity(source,cfg,tok),'statistics':stats,
            'artificial_fraction':0.,'raw_file':str(raw_new),'raw_sha256':file_sha256(raw_new),
            'conversion':'Artificial plans and raw payloads removed; original natural plans preserved exactly; empty variants remain clean',
            'pool':str(target)}
        atomic_json(target.with_suffix('.json'),updated);mark_complete(target,file_sha256(target))
        pool=PairedNaturalPool(source,prepared,cfg,tok)
        for row_id in np.random.default_rng(0).choice(np.flatnonzero(arrays['covered']),64,replace=False):
            query=int(np.searchsorted(prepared.arrays['query_offsets'],row_id,side='right')-1)
            variant=int(row_id-prepared.arrays['query_offsets'][query])
            clean=prepared.row(query,variant);wrong=pool.apply(clean,query,variant)
            assert wrong.meta['index']==query
            if not keep_rows[row_id]:assert wrong is clean and not wrong.meta.get('mistake')
            else:assert wrong.meta['error_origin']=='natural' and wrong.meta['natural_events']
        atomic_json(out/f'scale{scale}/status.json',dict(complete=True,**updated))
        # User explicitly requested deleting artificial data. Remove only the
        # four verified predecessor artifacts after the replacement is audited.
        for path in [old,old_header,raw_old,Path(str(old)+'.complete')]:
            assert path.parent.resolve()==target.parent.resolve() and path!=target
            path.unlink(missing_ok=True)
        reports.append(updated)
        atomic_json(out/'natural_only_results.json',reports)
        print('NATURAL_ONLY_READY',scale,int(keep_rows.sum()),len(new['plans']),flush=True)
        del arrays,new,pool,prepared,source
    atomic_json(out/'natural_only_results.json',reports)
    atomic_json(out/'summary.json',[r['statistics'] for r in reports])
    atomic_json(out/'status.json',dict(complete=True,natural_only=True,scales=len(reports),training_launched=False))
    plan=json.loads((out/'plan.json').read_text());plan['artificial']='forbidden; no natural error means unchanged clean trajectory'
    atomic_json(out/'plan.json',plan)


if __name__=='__main__':main()
