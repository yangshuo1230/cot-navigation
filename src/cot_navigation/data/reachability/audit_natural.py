"""Verify frozen all-position natural-error pools without mining or modifying them."""
import argparse
from collections import Counter
from dataclasses import replace
import gzip
import json
from pathlib import Path

from cot_navigation.config import load_config
from cot_navigation.data.reachability.dataset import ContextStore
from cot_navigation.data.reachability.natural_mistakes import NaturalCorrectionPool, build_episode, pool_path
from cot_navigation.data.reachability.scale_prepared import ScalePreparedRows
from cot_navigation.data.reachability.shards import file_sha256
from cot_navigation.protocols.tokenizer import Tokenizer


def read_observations(path, header):
    # The recorded absolute path belongs to the machine that mined the pool.
    raw = path.with_suffix('.raw.json.gz')
    stats = header['statistics']
    if file_sha256(raw) != stats['raw_error_sha256']:
        raise ValueError(f'raw observation SHA-256 mismatch: {raw}')
    with gzip.open(raw, 'rt') as stream:
        data = json.load(stream)
    settings = header['provenance']['settings']
    if (not data['complete'] or settings['states_per_query'] != 0
            or settings['selection'] != 'all_records_no_position_cap'
            or data['identity'] != header['identity'] or data['settings'] != settings
            or data['donors'] != header['provenance']['donors']):
        raise ValueError(f'inconsistent all-position observation provenance: {raw}')
    if (sum(len(q['events']) for q in data['query_errors']) != stats['raw_closed_error_events']
            or len(data['unclosed_or_malformed']) != stats['raw_nonclosed_events']):
        raise ValueError(f'raw observation count mismatch: {raw}')
    return data


def audit(source, cfg, donors):
    tok = Tokenizer.from_config(cfg)
    path = pool_path(source, cfg, tok)
    header = json.loads(path.with_suffix('.json').read_bytes())
    raw = read_observations(path, header)
    pool = NaturalCorrectionPool(source, cfg, tok)
    stats = header['statistics']
    if path.stat().st_size != header['bytes'] or stats['packed_events'] > stats['raw_closed_error_events']:
        raise ValueError(f'inconsistent packed pool size or event count: {path}')
    if donors is not None:
        expected = [file_sha256(donors / 'checkpoints' / name) for name in ('best.pt', 'latest.pt')]
        if expected != [d['sha256'] for d in raw['donors']]:
            raise ValueError(f'donor SHA-256 mismatch: {donors}')
    names = ('train', 'val', 'test')
    clean = ScalePreparedRows(source, cfg, tok)
    counts = Counter()
    seen = set()
    packed = 0
    for query in raw['query_errors']:
        split = int(query['split'])
        if not 0 <= split < len(names):
            raise ValueError(f'invalid observation split: {path}')
        start, stop = source.split_slices[names[split]]
        if not start <= query['index'] < stop:
            raise ValueError(f'observed query outside its graph split: {path}')
        index, variant = query['index'], query['variant']
        if (split, index) in seen:
            raise ValueError(f'duplicate raw query in split {split}: {index}')
        seen.add((split, index))
        expected = build_episode(clean.row(index, variant), query['events'], tok, cfg)
        if expected is None:
            continue
        if packed >= len(pool.arrays['split']) or pool.arrays['split'][packed] != split:
            raise ValueError(f'packed example missing or in wrong split: {path}, row {packed}')
        row = pool.row(packed)
        # write_pool omits only these three transient fields from serialized metadata.
        meta = {k:v for k,v in expected.meta.items() if k not in {'reference_steps', 'node_token', 'full_body'}}
        meta['natural_variant'] = variant
        if row != replace(expected, meta=meta):
            raise ValueError(f'packed episode differs from raw observations and clean trajectory: {path}, row {packed}')
        packed += 1
        events = row.meta['natural_events']
        name = names[split]
        counts[f'{name}_episodes'] += 1
        counts[f'{name}_events'] += len(events)
        counts[f'{name}_label{row.label}'] += 1
        counts[f'{name}_complex'] += int(row.meta['natural_complex'])
        counts[f'{name}_multi_event'] += int(len(events) > 1)
    if packed != len(pool.arrays['split']):
        raise ValueError(f'packed episodes without raw observations: {path}')
    if counts != Counter(stats['episodes']) or sum(counts[f'{s}_events'] for s in names) != stats['packed_events']:
        raise ValueError(f'packed episode counts differ from receipt: {path}')
    return dict(protocol=cfg.protocol.name, dataset=source.fingerprint, pool=path.name,
                sha256=file_sha256(path), raw_sha256=stats['raw_error_sha256'],
                episodes=dict(counts), packed_events=stats['packed_events'],
                donor_sha256=[d['sha256'] for d in raw['donors']], donor_files_verified=donors is not None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, action='append', required=True)
    parser.add_argument('--asset-root', type=Path, default=Path.cwd(),
                        help='Root for relative graph dataset paths in the frozen configs')
    parser.add_argument('--pool-root', type=Path, required=True)
    parser.add_argument('--donor-root', type=Path, help='Optional directory containing protocol/checkpoints/')
    args = parser.parse_args(argv)
    results = []
    for config in args.config:
        cfg = load_config([config])
        if cfg.protocol.mistake_source != 'natural':
            parser.error(f'expected a natural correction configuration: {config}')
        cfg = replace(cfg, protocol=replace(cfg.protocol, mistake_cache_root=str(args.pool_root.resolve())))
        donors = args.donor_root / cfg.protocol.name if args.donor_root else None
        for root in cfg.train.scale_roots:
            results.append(audit(ContextStore(args.asset_root / root), cfg, donors))
    print(json.dumps(results, indent=2))
