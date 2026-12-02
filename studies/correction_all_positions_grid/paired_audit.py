"""CPU audit of the real shared trainer's matched exposure and corruption rates."""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def audit_pools(cfg,tok,*,supervision_ablation=False):
    from cot_navigation.data.dataset import ContextStore
    from cot_navigation.data.scale_prepared import ScalePreparedRows
    from cot_navigation.data.paired_natural import PairedNaturalPool,pool_path
    from cot_navigation.data.shards import file_sha256
    from cot_navigation.training.trainer import Trainer
    results=[]
    for root in cfg.train.scale_roots:
        source=ContextStore(root);prepared=ScalePreparedRows(source,cfg,tok)
        pool=PairedNaturalPool(source,prepared,cfg,tok)
        path=pool_path(source,cfg,tok);header=json.loads(path.with_suffix('.json').read_text())
        implicit=cfg.protocol.paired_error_style=='implicit_revisit'
        assert header['identity']['version']==(3 if implicit else 2) and header['artificial_fraction']==0
        implicit_checks=None
        if implicit:
            from cot_navigation.data.implicit_natural import audit_pool
            assert file_sha256(Path(header['source_pool_path']))==header['source_pool_sha256']
            implicit_checks=audit_pool(pool,tok)
        assert not np.any(pool.arrays['origin']>1)
        assert int(pool.arrays['covered'].sum())==200000
        for split in ['val','test']:
            for i in source.indices(split):
                a,b=prepared.arrays['query_offsets'][int(i):int(i)+2]
                assert not pool.arrays['covered'][int(a):int(b)].any()
        raw=Path(header['raw_file']);assert file_sha256(raw)==header['raw_sha256']
        base_ids=np.random.default_rng(42).choice(source.indices('train'),1000,replace=True)
        canonical=None;coordinates=None;fractions={}
        modes=([(0.,0,False,'clean'),(.3,1,False,'single_full'),
                (.3,0,False,'all_full'),(.3,0,True,'all_masked')]
               if supervision_ablation else [(r,0,False,str(r)) for r in [0.,.3,.6]])
        if implicit:modes=[(0.,0,False,'clean'),(.3,0,False,'implicit')]
        full_tokens=None
        for rate,cap,masked,name in modes:
            config=copy.deepcopy(cfg);config.protocol.mistake_rate=rate
            config.protocol.paired_max_events=cap;config.protocol.mistake_mask_errors=masked
            pool.cfg=config
            t=SimpleNamespace(cfg=config,completed=0,prepared_tasks=prepared,correction_catalog=pool,
                store=source,augmentation_rngs={k:np.random.default_rng(v) for k,v in
                    [('trajectory',727),('mistake',739),('edges',701)]})
            def render(index,*,path_index=0):
                t.last_coordinate=(index,path_index)
                return prepared.row(index,path_index)
            t._render_task=render
            t._check_length=lambda row: len(row.tokens)<=cfg.model.max_seq_len or (_ for _ in ()).throw(ValueError('too long'))
            hashes=[];seen=[];token_hashes=[];n_wrong=n_pool=n_events=n_masked=0;max_events=0
            for index in base_ids:
                row=Trainer._training_task(t,int(index))
                n_wrong+=int(bool(row.meta.get('mistake')));n_pool+=int(row.meta['matched_pool'])
                events=row.meta.get('natural_events',[])
                n_events+=len(events);max_events=max(max_events,len(events))
                if cap:assert len(events)<=cap
                indices=set(row.trace_indices)
                for e in events:
                    span=set(range(e['candidate_start'],e['candidate_end']+1))
                    assert (not span.intersection(indices)) if masked else span<=indices
                    n_masked+=len(span) if masked else 0
                    if not implicit:
                        assert e['mistake_action'] in indices
                        assert set(range(e['repair_start'],e['repair_end']))<=indices
                recovered=[];cursor=0
                for e in row.meta.get('natural_events',[]):
                    if implicit:
                        recovered.extend(row.tokens[cursor:e['candidate_start']])
                        recovered.extend(e['original_candidates']);cursor=e['candidate_end']
                    else:
                        recovered.extend(row.tokens[cursor:e['bad_start']]);cursor=e['repair_start']
                recovered.extend(row.tokens[cursor:])
                if implicit:assert tok.id('<MISTAKE>') not in row.tokens
                hashes.append(hashlib.sha256(np.asarray(recovered,dtype=np.int32).tobytes()).hexdigest())
                seen.append(t.last_coordinate)
                token_hashes.append(hashlib.sha256(np.asarray(row.tokens,dtype=np.int32).tobytes()).hexdigest())
            assert n_pool==600 and n_wrong==round(rate*1000),(root,rate,n_wrong,n_pool)
            if canonical is None:canonical=hashes;coordinates=seen
            else:assert hashes==canonical and seen==coordinates,'matched-clean exposure differs'
            if name=='all_full':full_tokens=token_hashes
            if name=='all_masked':assert token_hashes==full_tokens,'masking changed training input'
            fractions[name]=dict(pool_queries=n_pool,actual_errors=n_wrong,samples=1000,
                inserted_events=n_events,max_events=max_events,masked_tokens=n_masked)
        results.append(dict(root=root,path=str(path),sha256=file_sha256(path),
            natural_variants=header['statistics']['natural_variants'],natural_events=len(pool.arrays['plans']),
            raw_sha256=header['raw_sha256'],matched_exposure_sha256=hashlib.sha256(json.dumps(coordinates).encode()).hexdigest(),
            actual_rates=fractions,**({'implicit_checks':implicit_checks} if implicit else {})))
        print('MATCHED AUDIT OK',root,flush=True)
        del pool,prepared,source
    return results
