"""Sample natural DFS positions and read embeddings plus pre-norm residuals.

``h[t]`` is the activation after token ``t`` has been read. The embedding is
the token embedding before the first block. Each residual is the block output
before ``final_norm``. The original next-token logits are
``lm_head(final_norm(h))`` from the same prefill; they are a reference, not a
DFS label.
"""
from __future__ import annotations

import numpy as np
import torch

from cot_navigation.analysis.reachability.dfs_probe.labels import FIELDS, OPS, STATE_FIELDS, STRATA, annotate
from cot_navigation.analysis.reachability.dfs_probe.sample import cap_positions, cap_separator_positions

PHASE = {'before': 0, 'inside': 1, 'after': 2}
SET_KEYS = ('stack', 'visited', 'succ', 'unsucc', 'candidates')


def blank_counts():
    return {
        'queries': 0, 'positions': 0, 'no_next': 0,
        'by_field': {name: 0 for name in FIELDS},
        'by_stratum': {name: 0 for name in STRATA},
        'true_defined': 0,
        'printed_stack_defined': 0, 'printed_stack_empty': 0, 'printed_stack_missing': 0,
        'printed_visited_missing': 0, 'printed_candidates_missing': 0,
        'true_unsucc_empty': 0, 'true_unsucc_defined': 0,
        'illegal_queries': 0, 'terminal_queries': 0, 'open_queries': 0,
        'field_error_queries': 0, 'clean_queries': 0, 'clean_terminal_queries': 0,
    }


def _add(counts, marks, censored, *, query_level):
    counts['queries'] += 1
    counts['positions'] += len(marks)
    field_error = False
    for mark in marks:
        if mark['next_token'] is None:
            counts['no_next'] += 1
        counts['by_field'][mark['field']] += 1
        counts['by_stratum'][mark['stratum']] += 1
        field_error = field_error or bool(mark['field_error'])
        if mark['true_defined']:
            counts['true_defined'] += 1
            if mark['true_unsucc'] is None:
                pass
            else:
                counts['true_unsucc_defined'] += 1
                if len(mark['true_unsucc']) == 0:
                    counts['true_unsucc_empty'] += 1
        stack = mark['printed_stack']
        if stack is None:
            counts['printed_stack_missing'] += 1
        else:
            counts['printed_stack_defined'] += 1
            if len(stack) == 0:
                counts['printed_stack_empty'] += 1
        if mark['printed_visited'] is None:
            counts['printed_visited_missing'] += 1
        if mark['printed_candidates'] is None:
            counts['printed_candidates_missing'] += 1
    if not query_level:
        return
    if censored == 'illegal':
        counts['illegal_queries'] += 1
    elif censored == 'terminal':
        counts['terminal_queries'] += 1
    else:
        counts['open_queries'] += 1
    if field_error:
        counts['field_error_queries'] += 1
    if censored != 'illegal' and not field_error:
        counts['clean_queries'] += 1
        if censored == 'terminal':
            counts['clean_terminal_queries'] += 1


def _case(kind, row, ann, tok, mark):
    tokens = row['tokens']
    prompt_len = int(row['prompt_len'])
    prefix = tok.decode(tokens[prompt_len:prompt_len + 200])
    if mark is None:
        window = prefix
        check = None
    else:
        start = max(prompt_len, int(mark['t']) - 60)
        stop = min(len(tokens), int(mark['t']) + 80)
        window = tok.decode(tokens[start:stop])
        check = {
            't': int(mark['t']),
            'field': mark['field'],
            'stratum': mark['stratum'],
            'token': tok.name(int(mark['token'])),
            'next': None if mark['next_token'] is None else tok.name(int(mark['next_token'])),
            'next_matches_following_token': mark['next_token'] is None or tokens[mark['t'] + 1] == mark['next_token'],
            'true_defined': bool(mark['true_defined']),
            'true_top': mark['true_top'],
            'printed_top': mark['printed_top'],
            'field_error': bool(mark['field_error']),
        }
    return {
        'kind': kind, 'index': int(row['index']), 'split': row['split'],
        'label': int(row['label']), 'distance': int(row['distance']),
        'pred': row['pred'], 'censored': ann['censored'], 'records': int(ann['records']),
        'prefix': prefix, 'window': window, 'check': check,
    }


def prepare(store, tok, trajectories, *, seed, cap_field, cap_shared, position_mode='fields'):
    """Label every trajectory, then keep the capped positions. No activations."""
    audit = {split: {'before_sampling': blank_counts(), 'sampled': blank_counts()}
             for split in ('train', 'val', 'test')}
    cases = {'clean': None, 'field_error': None, 'illegal': None}
    prepared = []
    ordered = sorted(trajectories, key=lambda row: ({'train': 0, 'val': 1, 'test': 2}[row['split']], int(row['index'])))
    for row in ordered:
        index = int(row['index'])
        tokens = [int(token) for token in row['tokens']]
        prompt_len = int(row['prompt_len'])
        if prompt_len > len(tokens):
            raise ValueError(f'prompt longer than sequence at {index}')
        source = int(store.arrays['s_topo'][index])
        target = int(store.arrays['t_topo'][index])
        if source != int(row['source']) or target != int(row['target']):
            raise ValueError(f'query endpoints changed at {index}')
        if int(store.arrays['label'][index]) != int(row['label']):
            raise ValueError(f'query label changed at {index}')
        node_tokens = store.node_vocab_ids(index, tok)
        ann = annotate(tokens, prompt_len, store.adj(index), source, target, tok, node_tokens)
        for mark in ann['positions']:
            if mark['next_token'] is not None and tokens[mark['t'] + 1] != mark['next_token']:
                raise ValueError(f'next-token offset drifted at {index}:{mark["t"]}')
            if mark['stratum'] not in STRATA:
                raise ValueError(f'unknown stratum {mark["stratum"]}')
        _add(audit[row['split']]['before_sampling'], ann['positions'], ann['censored'], query_level=True)
        if position_mode == 'separators':
            capped = cap_separator_positions(ann['positions'], seed=seed, query=index, cap_records=cap_field)
        elif position_mode == 'fields':
            capped = cap_positions(ann['positions'], seed=seed, query=index, cap_field=cap_field, cap_shared=cap_shared)
        else:
            raise ValueError(position_mode)
        shared = {mark['t'] for mark in capped['shared']}
        selected = []
        seen = set()
        for field in FIELDS:
            for mark in capped['by_field'].get(field, []):
                if mark['t'] in seen:
                    continue
                seen.add(mark['t'])
                item = vocabulary_labels(mark, node_tokens, tok.node_lo, tok.n_node_tokens)
                item['shared'] = mark['t'] in shared
                item['split'] = row['split']
                item['query'] = index
                item['graph'] = int(row['struct_hash'])
                item['reach'] = int(row['label'])
                item['distance'] = int(row['distance'])
                item['cot'] = int(mark['t']) - prompt_len
                item['prompt_len'] = prompt_len
                selected.append(item)
        _add(audit[row['split']]['sampled'], selected, ann['censored'], query_level=True)
        prepared.append({'tokens': tokens, 'selected': selected, 'index': index, 'split': row['split']})
        if row['split'] != 'test':
            continue
        illegal = ann['censored'] == 'illegal'
        field_error = any(mark['field_error'] for mark in ann['positions'])
        if cases['illegal'] is None and illegal:
            bad = next(mark for mark in ann['positions'] if mark['stratum'] == 'current_action_illegal')
            cases['illegal'] = _case('illegal', row, ann, tok, bad)
        elif cases['field_error'] is None and field_error and not illegal:
            bad = next(mark for mark in ann['positions'] if mark['field_error'])
            cases['field_error'] = _case('field_error', row, ann, tok, bad)
        elif cases['clean'] is None and not illegal and not field_error and ann['positions']:
            cases['clean'] = _case('clean', row, ann, tok, ann['positions'][0])
    return prepared, audit, cases


def vocabulary_labels(mark, node_tokens, node_lo, node_count):
    """Probe displayed node identities, never the hidden per-graph topo indices.

    Replay remains in local graph coordinates. Only the selected readout targets
    are mapped to a fixed vocabulary axis, shared across every graph/scale.
    Membership losses/metrics mask out nodes absent from the current graph.
    """
    item = dict(mark)
    mapping = [int(token) - node_lo for token in node_tokens]
    if len(set(mapping)) != len(mapping) or any(n < 0 or n >= node_count for n in mapping):
        raise ValueError('invalid node-vocabulary mapping')
    for source in ('true', 'printed'):
        for target in SET_KEYS:
            key = f'{source}_{target}'
            if key in item and item[key] is not None:
                item[key] = {mapping[n] for n in item[key]}
        for target in ('top', 'prev_arg'):
            key = f'{source}_{target}'
            if item[key] is not None and item[key] >= 0:
                item[key] = mapping[item[key]]
    if item['input_node'] >= 0:
        item['input_node'] = mapping[item['input_node']]
    mask = np.zeros(node_count, np.bool_)
    mask[mapping] = True
    item['node_mask'] = mask
    return item


def _fill_set(rows, key, n_nodes):
    ok = np.zeros(len(rows), np.bool_)
    grid = np.zeros((len(rows), n_nodes), np.bool_)
    for i, row in enumerate(rows):
        value = row[key]
        if value is None:
            continue
        ok[i] = True
        if not value:
            continue
        nodes = list(value)
        if min(nodes) < 0 or max(nodes) >= n_nodes:
            raise ValueError(f'{key} node outside 0..{n_nodes - 1}')
        grid[i, nodes] = True
    return ok, grid


def pack(rows, features, n_nodes):
    """Align labels with ``features`` of shape ``[N, 7, D]``."""
    if len(rows) != len(features):
        raise ValueError('each sampled position needs one activation row')
    if any(row['next_token'] is None for row in rows):
        raise ValueError('sampled a position with no next token')
    n = len(rows)
    if n == 0:
        raise ValueError('no sampled positions')
    x = np.stack(features).astype(np.float16, copy=False)
    if x.ndim != 3 or x.shape[0] != n or x.shape[1] != 7:
        raise ValueError(f'expected [N,7,D] activations, got {x.shape}')
    split_of = {'train': 0, 'val': 1, 'test': 2}
    table = {
        'x_dtype': np.array('float16'),
        'split': np.array([split_of[row['split']] for row in rows], np.int8),
        'query': np.array([row['query'] for row in rows], np.int32),
        'graph': np.array([row['graph'] for row in rows], np.uint64),
        'record': np.array([row['record'] for row in rows], np.int16),
        'field': np.array([FIELDS.index(row['field']) for row in rows], np.int8),
        'separator_site': np.array([row.get('separator_site', -1) for row in rows], np.int8),
        'shared': np.array([row['shared'] for row in rows], np.bool_),
        't': np.array([row['t'] for row in rows], np.int32),
        'cot': np.array([row['cot'] for row in rows], np.int32),
        'token': np.array([row['token'] for row in rows], np.int16),
        'next': np.array([row['next_token'] for row in rows], np.int16),
        'index_in_field': np.array([row['index_in_field'] for row in rows], np.int16),
        'stratum': np.array([STRATA.index(row['stratum']) for row in rows], np.int8),
        'field_error': np.array([row['field_error'] for row in rows], np.bool_),
        'input_node': np.array([row['input_node'] for row in rows], np.int16),
        'reach': np.array([row['reach'] for row in rows], np.int8),
        'distance': np.array([row['distance'] for row in rows], np.int16),
        'true_defined': np.array([row['true_defined'] for row in rows], np.bool_),
        'lm_correct': np.array([bool(row['lm_correct']) for row in rows], np.bool_),
        'phase': np.zeros((n, 4), np.int8),
        'closed_before': np.zeros((n, 4), np.bool_),
        'members_before': np.full((n, 4), -1, np.int8),
        'true_top': np.full(n, -2, np.int16),
        'printed_top': np.full(n, -2, np.int16),
        'true_prev_op': np.full(n, -1, np.int8),
        'printed_prev_op': np.full(n, -1, np.int8),
        'true_prev_arg': np.full(n, -2, np.int16),
        'printed_prev_arg': np.full(n, -2, np.int16),
    }
    # Legacy unit fixtures have no graph mask; production rows always do.
    table['node_mask'] = np.stack([row.get('node_mask', np.ones(n_nodes, np.bool_)) for row in rows])
    if table['node_mask'].shape != (n, n_nodes):
        raise ValueError('node mask and probe vocabulary disagree')
    for index, row in enumerate(rows):
        for slot, name in enumerate(STATE_FIELDS):
            table['phase'][index, slot] = PHASE[row['phase'][name]]
            table['closed_before'][index, slot] = bool(row['closed_before'][slot])
            flag = row['members_before'][slot]
            table['members_before'][index, slot] = -1 if flag is None else int(bool(flag))
        if row['true_defined']:
            table['true_top'][index] = row['true_top']
            table['true_prev_op'][index] = OPS.index(row['true_prev_op'])
            table['true_prev_arg'][index] = row['true_prev_arg']
        if row['printed_top'] is not None:
            table['printed_top'][index] = row['printed_top']
        if row['printed_prev_op'] is not None:
            table['printed_prev_op'][index] = OPS.index(row['printed_prev_op'])
            table['printed_prev_arg'][index] = row['printed_prev_arg']
    for source in ('true', 'printed'):
        for key in SET_KEYS:
            if source == 'true' and key == 'candidates':
                continue
            ok, grid = _fill_set(rows, f'{source}_{key}', n_nodes)
            if source == 'true':
                ok &= table['true_defined']
            table[f'{source}_{key}_ok'] = ok
            table[f'{source}_{key}'] = grid
            if (grid & ~table['node_mask']).any():
                raise ValueError(f'{source}_{key} contains a node absent from its graph')
    return x, table


@torch.inference_mode()
def capture_positions(model, sequences, positions, pad_id):
    """Return float16 ``[n, 7, D]`` rows and the prefill next-token argmax."""
    if not sequences:
        return [], []
    device = next(model.parameters()).device
    width = max(len(seq) for seq in sequences)
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long, device=device)
    for i, seq in enumerate(sequences):
        if seq:
            ids[i, :len(seq)] = torch.as_tensor(seq, dtype=torch.long, device=device)
    box, embed_box = {}, {}
    handle = model.embed.register_forward_hook(lambda _module, _inputs, out: embed_box.__setitem__('y', out))
    try:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits = model(ids, capture=box)
    finally:
        handle.remove()
    resid = box['resid']
    if len(resid) != model.n_layers:
        raise RuntimeError(f'captured {len(resid)} blocks, model has {model.n_layers}')
    embed = embed_box['y']
    features, predictions = [], []
    for batch, pos in enumerate(positions):
        if not pos:
            features.append(np.zeros((0, model.n_layers + 1, model.d_model), np.float16))
            predictions.append(np.zeros(0, np.int64))
            continue
        if max(pos) >= len(sequences[batch]):
            raise ValueError('activation position is outside the real sequence')
        index = torch.as_tensor(pos, dtype=torch.long, device=device)
        parts = [embed[batch].index_select(0, index)]
        parts.extend(layer[batch].index_select(0, index) for layer in resid)
        feat = torch.stack(parts, 1).detach().float().cpu().numpy().astype(np.float16)
        pred = logits[batch].index_select(0, index).argmax(-1).detach().cpu().numpy().astype(np.int64)
        features.append(feat)
        predictions.append(pred)
    return features, predictions


def extract_table(model, prepared, pad_id, n_nodes, batch_size):
    rows, features = [], []
    cursor = 0
    while cursor < len(prepared):
        batch = prepared[cursor:cursor + batch_size]
        try:
            feats, preds = capture_positions(
                model, [item['tokens'] for item in batch],
                [[mark['t'] for mark in item['selected']] for item in batch], pad_id)
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
            torch.cuda.empty_cache()
            mid = max(1, len(batch) // 2)
            prepared[cursor:cursor + len(batch)] = batch
            batch_size = mid
            continue
        for item, feat, pred in zip(batch, feats, preds):
            selected = item['selected']
            if len(selected) != len(pred):
                raise RuntimeError('activation rows and sampled positions diverged')
            for mark, guess in zip(selected, pred):
                mark['lm_correct'] = int(guess) == int(mark['next_token'])
            rows.extend(selected)
            if len(feat):
                features.extend(list(feat))
        cursor += len(batch)
        print(f'  extracted {cursor}/{len(prepared)} trajectories', flush=True)
    if not rows:
        return None, None
    x, table = pack(rows, features, n_nodes)
    finite = np.isfinite(x.astype(np.float32)).all()
    if not finite:
        raise RuntimeError('non-finite activations')
    return x, table


def save_table(directory, x, table, *, compressed=False):
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / 'x.npy', x)
    (np.savez_compressed if compressed else np.savez)(directory / 'meta.npz', **table)


def load_table(directory, *, activations=True):
    meta = np.load(directory / 'meta.npz')
    table = {key: meta[key] for key in meta.files}
    if not activations:
        return None, table
    return np.load(directory / 'x.npy'), table
