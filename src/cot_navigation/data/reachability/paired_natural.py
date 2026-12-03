"""Natural candidate errors indexed by the exact clean (query, variant).

The compact pool stores splice plans, not duplicate clean trajectories. Runtime
lookup never samples another query and never performs graph search or disk IO.
Only observed natural errors are stored. Unmatched variants remain clean.
"""
from dataclasses import replace
import hashlib
from cot_navigation.tools.artifacts import artifact_path

import numpy as np

from cot_navigation.data.reachability.provenance import digest
from cot_navigation.data.reachability.scale_prepared import identity as clean_identity
from cot_navigation.data.reachability.shards import is_complete, load_json, load_npz

VERSION = 2


def identity(source, cfg, tok):
    spec = dict(version=VERSION, kind='natural_query_variant_aligned',
                source=source.fingerprint, canonical=clean_identity(source, cfg, tok),
                seed=cfg.protocol.mistake_seed, selection='all_train_queries_all_variants_all_candidate_fields',
                packing_max_seq_len=cfg.model.max_seq_len,
                packing='whole_clean_suffix_preserved_natural_only')
    if getattr(cfg.protocol,'paired_error_style','explicit') == 'implicit_revisit':
        spec.update(version=3,kind='natural_action_preserving_revisit',
                    selection='push_first_choice_preserved_next_revisit_recovers_all_missing_one_edit_per_node',
                    packing='replace_candidate_only_no_marker_no_duplicate_record')
    return spec


def pool_path(source, cfg, tok):
    return artifact_path(cfg.protocol.mistake_cache_root)/f'{cfg.protocol.name}_{digest(identity(source,cfg,tok))[:24]}.npz'


def insert_events(row, events, tok, cfg):
    """Insert wrong record + MISTAKE immediately before its untouched repair.

    Keep the entire original suffix, including its answer. Do not truncate the
    clean navigation task to accommodate errors. Full errors remain in raw data
    even when the context budget prevents their use in a packed training row.
    """
    tokens, accepted = [], []
    cursor, added = 0, 0
    for event in events:
        start, end, lo, hi, action = (int(event[k]) for k in ('start','end','lo','hi','action'))
        predicted = list(event['predicted'])
        bad = row.tokens[start:lo]+predicted+row.tokens[hi:action]+[tok.id('<MISTAKE>'),tok.id(';')]
        if len(row.tokens)+added+len(bad) > cfg.model.max_seq_len:
            continue
        if start < cursor:
            raise ValueError('overlapping paired correction records')
        tokens.extend(row.tokens[cursor:start])
        bad_start = len(tokens)
        tokens.extend(bad)
        repair_start = len(tokens)
        tokens.extend(row.tokens[start:end])
        accepted.append(dict(bad_start=bad_start, mistake_action=repair_start-2,
            repair_start=repair_start, repair_end=len(tokens), original_start=start, original_end=end,
            candidate_start=bad_start+lo-start, candidate_end=bad_start+lo-start+len(predicted),
            predicted=predicted))
        cursor = end
        added += len(bad)
    if not accepted:
        return row
    tokens.extend(row.tokens[cursor:])
    answer = row.answer_index+added
    trace_indices = list(range(row.prompt_len, answer))+[answer+1]
    if getattr(cfg.protocol, 'mistake_mask_errors', False):
        # Include the field-ending delimiter: an omission is expressed by an
        # early separator (even for an empty list). MISTAKE and repair remain supervised.
        excluded = {i for e in accepted for i in range(e['candidate_start'], e['candidate_end']+1)}
        trace_indices = [i for i in trace_indices if i not in excluded]
    return replace(row, tokens=tokens, answer_index=answer,
        trace_indices=trace_indices,
        meta={**row.meta, 'mistake':True, 'mistake_field':'cands',
              'natural_events':accepted, 'paired_natural':True})


class PairedNaturalPool:
    def __init__(self, source, prepared, cfg, tok):
        path = pool_path(source,cfg,tok)
        if not is_complete(path) or load_json(path.with_suffix('.json'))['identity'] != identity(source,cfg,tok):
            raise FileNotFoundError(f'missing audited query-aligned natural pool: {path}')
        self.arrays = load_npz(path)
        self.prepared, self.cfg, self.tok = prepared, cfg, tok
        # Canonical row IDs include held-out rows but only train IDs have events.
        assert len(self.arrays['event_offsets']) == len(prepared.arrays['fields'])+1
        if np.any(self.arrays['origin'] > 1):
            raise ValueError('artificial events are not allowed in the natural-only pool')
        eligible=np.flatnonzero(self.arrays['origin']==1)
        self.by_label={label:eligible[prepared.arrays['fields'][eligible,2]==label] for label in (0,1)}
        if any(len(ids)==0 for ids in self.by_label.values()):
            raise ValueError('matched exposure requires natural errors for both labels')

    def sample_coordinates(self,label,rng):
        ids=self.by_label[label]
        row_id=int(ids[int(rng.integers(len(ids)))])
        index=int(np.searchsorted(self.prepared.arrays['query_offsets'],row_id,side='right')-1)
        return index,row_id-int(self.prepared.arrays['query_offsets'][index])

    def events(self, index, variant):
        if not 0 <= variant < self.prepared.variants(index):
            raise IndexError('paired row variant outside canonical query')
        row_id = int(self.prepared.arrays['query_offsets'][index])+variant
        if not self.arrays['covered'][row_id]:
            raise ValueError('query/variant was not mined as training data')
        a,b = self.arrays['event_offsets'][row_id:row_id+2]
        result = []
        for e in range(int(a),int(b)):
            start,end,lo,hi,action = map(int,self.arrays['plans'][e])
            p,q = self.arrays['prediction_offsets'][e:e+2]
            result.append(dict(start=start,end=end,lo=lo,hi=hi,action=action,
                               predicted=self.arrays['predictions'][int(p):int(q)].tolist(),
                               **({'return_start':int(self.arrays['return_starts'][e])}
                                  if 'return_starts' in self.arrays else {})))
        return result

    def apply(self, row, index, variant, *, event_key=0):
        if int(row.meta['index']) != index:
            raise ValueError('paired pool query differs from clean row')
        events = self.events(index,variant)
        if not events:
            return row
        limit = getattr(self.cfg.protocol, 'paired_max_events', 0)
        if limit and len(events) > limit:
            # Stateless per-exposure selection preserves the shared sampling
            # RNG across arms and exactly resumes from completed*batch_size.
            # Sort back to trajectory order after choosing positions.
            seed = f'{self.cfg.protocol.mistake_seed}:{index}:{variant}:{event_key}'
            ranked = sorted(range(len(events)), key=lambda i: hashlib.blake2b(
                f'{seed}:{i}'.encode(), digest_size=8).digest())[:limit]
            events = [events[i] for i in sorted(ranked)]
        if getattr(self.cfg.protocol,'paired_error_style','explicit') == 'implicit_revisit':
            from cot_navigation.data.reachability.implicit_natural import replace_candidates
            result = replace_candidates(row,events,self.tok,self.cfg)
        else:
            result = insert_events(row,events,self.tok,self.cfg)
        result.meta = {**result.meta, 'error_origin':'natural'}
        return result

    def cases(self, *args, **kwargs):
        raise ValueError('paired pool is train-only; use independent held-out error diagnostics')


def matched_training_row(trainer,index,variant,row):
    """Exact rates with identical query/variant exposure in clean and error arms.

    Six slots of each ten exposures use an eligible natural-error trajectory;
    all arms draw the same coordinates. The 30% arm corrupts three slots and
    the 60% arm all six; 0% returns their canonical clean counterparts. Query
    labels and active scale are preserved. The ordinal is derived from completed
    updates on resume, and the independent mistake RNG is already checkpointed.
    """
    cfg=trainer.cfg
    position=getattr(trainer,'_paired_exposures',trainer.completed*cfg.train.effective_query_batch_size)
    trainer._paired_exposures=position+1
    role=position%10
    in_pool=role<round(cfg.protocol.paired_pool_fraction*10)
    if in_pool:
        catalog = trainer.correction_catalog
        if hasattr(catalog, 'for_exposure'):
            catalog, corrupt = catalog.for_exposure(role)
        else:
            corrupt = role < round(cfg.protocol.mistake_rate * 10)
        index,variant=catalog.sample_coordinates(row.label,trainer.augmentation_rngs['mistake'])
        row=trainer._render_task(index,path_index=variant)
        if corrupt:
            if getattr(cfg.protocol, 'paired_max_events', 0):
                row=catalog.apply(row,index,variant,event_key=position)
            else:
                row=catalog.apply(row,index,variant)
            if not row.meta.get('mistake'):
                raise ValueError('selected natural pool trajectory did not insert an error')
    return replace(row,meta={**row.meta,'matched_pool':in_pool})
