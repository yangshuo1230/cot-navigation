"""Read-only, identity-checked reuse of flat randomized trajectory archives."""
import json
from pathlib import Path
from cot_navigation.tools.artifacts import artifact_path

import numpy as np

from cot_navigation.data.reachability.prepared import PreparedRows
from cot_navigation.data.reachability.scale_prepared import ScalePreparedRows, identity
from cot_navigation.data.reachability.shards import load_npz


def load_flat_cache(source, cfg, tok):
    if cfg.train.prepared_cache_root and cfg.protocol.name.startswith('bfs_') and (artifact_path(cfg.train.prepared_cache_root) / 'bfs_bodies_v1').is_file():
        from cot_navigation.data.reachability.bfs_rows import BFSRows
        return BFSRows(source, cfg, tok)
    expected = identity(source, cfg, tok)
    candidates = []
    if cfg.train.prepared_cache_root:
        candidates.append(artifact_path(cfg.train.prepared_cache_root) / source.root.name / (cfg.protocol.name + '.json'))
    candidates.extend(sorted((source.root / 'prepared').glob(f'scale_{cfg.protocol.name}_*.json')))
    for metadata in candidates:
        if not metadata.is_file():
            continue
        saved = json.loads(metadata.read_text())
        saved = saved.get('identity', saved)
        if any(saved.get(k) != v for k, v in expected.items() if k != 'max_seq_len'):
            continue
        # A shorter cache may have discarded supervision. Require exact budget
        # or a larger cache with every complete row fitting the requested budget.
        if saved.get('max_seq_len', 0) < expected['max_seq_len']:
            continue
        archive = metadata.with_suffix('.npz')
        if not archive.is_file() or not Path(str(archive) + '.complete').is_file():
            continue
        arrays = load_npz(archive)
        if cfg.protocol.truncation_policy != 'legacy':
            for value in arrays['metadata']:
                if 'truncated' not in str(value):
                    continue
                meta=json.loads(str(value))
                if not meta.get('truncated'):continue
                if cfg.protocol.truncation_policy=='reject':
                    raise ValueError(f'truncated reference in reject cache: {archive}')
                if meta.get('answer_supervised') is not False or 'supervised_prefix_end' not in meta:
                    raise ValueError(f'prefix-only cache lacks supervision masks: {archive}')
        if int(np.diff(arrays['offsets']).max()) > cfg.model.max_seq_len - cfg.protocol.cot_margin:
            continue
        result = PreparedRows.__new__(PreparedRows)
        result.protocol = cfg.protocol.name
        result.arrays = arrays
        result.source_path = str(archive)
        return result
    return ScalePreparedRows(source, cfg, tok)
