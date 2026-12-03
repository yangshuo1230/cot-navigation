"""Independent linear probes. Validation picks the step and the set threshold.

Test rows are scored after that choice is frozen. The primary set threshold
stays 0.5. A second threshold may be chosen on validation macro-F1; it never
replaces 0.5 and is never chosen on test.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from cot_navigation.analysis.reachability.dfs_probe.labels import FIELDS, STATE_FIELDS, STRATA
from cot_navigation.analysis.reachability.dfs_probe.metrics import (
    choose_threshold, classification_metrics, jsonable, set_metrics,
)
from cot_navigation.analysis.reachability.dfs_probe.sample import query_weights
from cot_navigation.analysis.reachability.probes import shuffled_labels
from cot_navigation.analysis.reachability.state_readout import LayerReadout, fit_readout

LAYER_NAMES = ['embed'] + [f'layer{i}' for i in range(1, 7)]
SET_TARGETS = ('stack', 'visited', 'succ', 'unsucc', 'candidates')
PRIMARY = 0.5


def iter_specs(site_names=None):
    if site_names is None:
        yield {'name': 'shared/next_token', 'source': 'shared', 'field': None,
               'target': 'next_token', 'kind': 'class', 'space': 'vocab'}
        yield {'name': 'shared/field', 'source': 'shared', 'field': None,
               'target': 'field', 'kind': 'class', 'space': 'field'}
    for source in ('true', 'printed'):
        targets = ['stack', 'top', 'visited', 'succ', 'unsucc', 'prev_op', 'prev_arg']
        if source == 'printed':
            targets.append('candidates')
        for site, field in enumerate(STATE_FIELDS if site_names is None else site_names):
            for target in targets:
                if target in SET_TARGETS:
                    kind, space = 'set', 'nodes'
                elif target in ('top', 'prev_arg'):
                    kind, space = 'class', 'nodes_plus'
                else:
                    kind, space = 'class', 'ops'
                spec = {'name': f'{source}/{field}/{target}', 'source': source,
                        'field': field if site_names is None else None,
                        'target': target, 'kind': kind, 'space': space}
                if site_names is not None:
                    spec['site'] = site
                yield spec


def outputs_of(spec, n_nodes, vocab):
    return {'vocab': vocab, 'field': len(FIELDS), 'nodes': n_nodes,
            'nodes_plus': n_nodes + 1, 'ops': 5}[spec['space']]


def transfer_ok(spec, n_nodes, source_nodes):
    if spec['space'] in {'vocab', 'field', 'ops'}:
        return True
    return int(n_nodes) == int(source_nodes)


def record_key(query, record):
    return (np.asarray(query, np.int64) << 20) | np.asarray(record, np.int64)


def defined_array(table, spec):
    source, target = spec['source'], spec['target']
    if source == 'shared':
        if target == 'next_token':
            return table['next'] >= 0
        return np.ones(len(table['field']), np.bool_)
    if target in SET_TARGETS:
        return table[f'{source}_{target}_ok']
    if target == 'top':
        return table[f'{source}_top'] >= -1
    if target == 'prev_op':
        return table[f'{source}_prev_op'] >= 0
    if target == 'prev_arg':
        return table[f'{source}_prev_arg'] >= -1
    raise KeyError(target)


def population(table, spec, split, where):
    """Row indices. ``inside`` is the training population; ``all`` keeps every defined phase."""
    base = table['split'] == int(split)
    if spec['source'] == 'shared':
        base = base & table['shared']
        if spec['target'] == 'next_token':
            base = base & defined_array(table, spec)
        return np.flatnonzero(base)
    base = base & defined_array(table, spec)
    if 'site' in spec:
        if where not in {'inside', 'all'}:
            raise ValueError('before/after are not separator-site populations')
        return np.flatnonzero(base & (table['separator_site'] == spec['site']))
    field = FIELDS.index(spec['field'])
    if where == 'inside':
        base = base & (table['field'] == field)
    elif where == 'before':
        base = base & (table['phase'][:, field] == 0)
    elif where == 'after':
        base = base & (table['phase'][:, field] == 2)
    elif where != 'all':
        raise ValueError(where)
    return np.flatnonzero(base)


def class_y(table, idx, spec, n_nodes):
    target, source = spec['target'], spec['source']
    if target == 'next_token':
        return table['next'][idx].astype(np.int64)
    if target == 'field':
        return table['field'][idx].astype(np.int64)
    if target == 'prev_op':
        return table[f'{source}_prev_op'][idx].astype(np.int64)
    raw = table[f'{source}_{target}'][idx].astype(np.int64)
    return np.where(raw < 0, n_nodes, raw)


def _missing():
    return {'status': 'missing', 'n': 0, 'accuracy': None, 'f1': None,
            'exact_set_accuracy': None, 'balanced_accuracy': None,
            'macro_query_accuracy': None, 'macro_query_f1': None}


def _compact_class(metrics, *, per_class, empty_class):
    if metrics.get('n', 0) == 0:
        return _missing()
    kept = ('n', 'accuracy', 'balanced_accuracy', 'majority_accuracy',
            'macro_query_accuracy', 'macro_record_accuracy', 'n_queries', 'n_records')
    out = {key: metrics[key] for key in kept}
    out['status'] = 'ok'
    if per_class and len(metrics.get('per_class', [])) <= 16:
        out['per_class'] = metrics['per_class']
    if empty_class is not None:
        for row in metrics.get('per_class', []):
            if row['class'] == empty_class:
                out['empty_or_none_class'] = row
    return out


def _compact_set(metrics):
    if metrics.get('n', 0) == 0:
        return _missing()
    query = metrics.get('macro_query') or {}
    record = metrics.get('macro_record') or {}
    out = {
        'status': 'ok', 'n': metrics['n'], 'n_cells': metrics['n'],
        'n_rows': int(metrics['empty_rows'] + metrics['nonempty_rows']),
        'tp': metrics['tp'], 'tn': metrics['tn'], 'fp': metrics['fp'], 'fn': metrics['fn'],
        'precision': metrics['precision'], 'recall': metrics['recall'], 'f1': metrics['f1'],
        'specificity': metrics['specificity'], 'balanced_accuracy': metrics['balanced_accuracy'],
        'accuracy': metrics['accuracy'], 'exact_set_accuracy': metrics['exact_set_accuracy'],
        'mean_set_size': metrics['mean_set_size'], 'empty_rows': metrics['empty_rows'],
        'nonempty_rows': metrics['nonempty_rows'],
        'empty_exact_accuracy': metrics['empty_exact_accuracy'],
        'nonempty_exact_accuracy': metrics['nonempty_exact_accuracy'],
        'support_positive': metrics['support_positive'], 'support_negative': metrics['support_negative'],
        'macro_query_f1': query.get('f1'),
        'macro_query_defined': query.get('f1_defined_groups'),
        'macro_query_undefined': query.get('f1_undefined_groups'),
        'macro_record_f1': record.get('f1'),
        'macro_record_defined': record.get('f1_defined_groups'),
    }
    nonempty = metrics.get('nonempty')
    if nonempty:
        out['nonempty_f1'] = nonempty.get('f1')
        out['nonempty_exact_accuracy'] = nonempty.get('exact_set_accuracy', out['nonempty_exact_accuracy'])
    return out


def score_rows(spec, table, idx, pred, n_nodes, *, detail):
    idx = np.asarray(idx, np.int64)
    if len(idx) == 0:
        return _missing()
    if len(pred) != len(idx):
        raise RuntimeError('predictions and rows have different lengths')
    query = table['query'][idx]
    record = record_key(query, table['record'][idx])
    if spec['kind'] == 'class':
        y = class_y(table, idx, spec, n_nodes)
        metrics = classification_metrics(y, np.asarray(pred), query, record)
        return _compact_class(metrics, per_class=detail and spec['space'] in {'field', 'ops'},
                              empty_class=n_nodes if spec['space'] == 'nodes_plus' else None)
    y = table[f"{spec['source']}_{spec['target']}"][idx]
    mask = table['node_mask'][idx].copy()
    metrics = set_metrics(y, np.asarray(pred, dtype=bool), mask, query, record, sizes=y.sum(1))
    return _compact_set(metrics)


def exclude_current(spec, table, idx, pred, n_nodes):
    if 'field_length' in table:
        # A field-level example has no single current input node. Its explicit
        # pooled-token control accounts for the observable printed contents.
        return None
    if spec['kind'] != 'set' or len(idx) == 0:
        return None
    y = table[f"{spec['source']}_{spec['target']}"][idx]
    mask = table['node_mask'][idx].copy()
    nodes = table['input_node'][idx]
    hit = np.flatnonzero((nodes >= 0) & (nodes < y.shape[1]))
    mask[hit, nodes[hit]] = False
    keep = mask.any(1)
    if not keep.any():
        return _missing()
    query = table['query'][idx][keep]
    metrics = set_metrics(y[keep], np.asarray(pred, dtype=bool)[keep], mask[keep], query,
                          record_key(query, table['record'][idx][keep]), sizes=y[keep].sum(1))
    out = _compact_set(metrics)
    out['rows_dropped_empty_mask'] = int((~keep).sum())
    return out


def _decide(logits, kind, threshold):
    if kind == 'class':
        return logits.argmax(-1)
    prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
    return prob >= threshold


def _types(tokens, info):
    tokens = np.asarray(tokens)
    names = np.full(len(tokens), 'other', dtype='<U16')
    names[(tokens >= info['node_lo']) & (tokens < info['node_hi'])] = 'node'
    for name, ids in (('operator', info['ops']), ('separator', info['seps']),
                      ('answer', info['answers']), ('stop', info['stop'])):
        names[np.isin(tokens, list(ids))] = name
    return names


def _group_accuracy(correct, groups, names):
    out = {}
    for code, name in enumerate(names):
        take = groups == code
        n = int(take.sum())
        out[name] = {'n': n, 'accuracy': None if n == 0 else float(np.asarray(correct)[take].mean())}
    return out


def metrics_from_z(spec, table, test_idx, z, thresholds, n_nodes, type_info, *, slim):
    kind = spec['kind']
    field = None if spec['field'] is None else FIELDS.index(spec['field'])
    names = LAYER_NAMES if z.shape[1] == len(LAYER_NAMES) else ['token_position']
    inside = np.ones(len(test_idx), np.bool_) if field is None else table['field'][test_idx] == field
    before = None if field is None else table['phase'][test_idx, field] == 0
    after = None if field is None else table['phase'][test_idx, field] == 2
    layers = []
    pred05 = []
    for layer, name in enumerate(names):
        decision = _decide(z[:, layer], kind, PRIMARY)
        pred05.append(decision)
        item = {
            'layer': name,
            'calibrated_threshold': None if thresholds[layer] is None else float(thresholds[layer]),
            'primary_0.5': score_rows(spec, table, test_idx[inside], decision[inside], n_nodes, detail=not slim),
            'before_0.5': None if before is None else score_rows(spec, table, test_idx[before], decision[before], n_nodes, detail=False),
            'after_0.5': None if after is None else score_rows(spec, table, test_idx[after], decision[after], n_nodes, detail=False),
        }
        if kind == 'set' and thresholds[layer] is not None:
            calibrated = _decide(z[:, layer], kind, thresholds[layer])
            item['primary_calibrated'] = score_rows(
                spec, table, test_idx[inside], calibrated[inside], n_nodes, detail=False)
        else:
            item['primary_calibrated'] = None
        if not slim and (field is not None or 'site' in spec):
            stratum = table['stratum'][test_idx]
            item['by_stratum_0.5'] = {
                STRATA[code]: score_rows(spec, table, test_idx[inside & (stratum == code)],
                                         decision[inside & (stratum == code)], n_nodes, detail=False)
                for code in range(len(STRATA))
            }
            reach = table['reach'][test_idx]
            item['by_label_0.5'] = {
                'reachable': score_rows(spec, table, test_idx[inside & (reach == 1)],
                                        decision[inside & (reach == 1)], n_nodes, detail=False),
                'unreachable': score_rows(spec, table, test_idx[inside & (reach == 0)],
                                          decision[inside & (reach == 0)], n_nodes, detail=False),
            }
            flag = table['field_error'][test_idx]
            item['field_error_0.5'] = score_rows(spec, table, test_idx[inside & flag], decision[inside & flag], n_nodes, detail=False)
            item['no_field_error_0.5'] = score_rows(spec, table, test_idx[inside & ~flag], decision[inside & ~flag], n_nodes, detail=False)
            item['exclude_current_0.5'] = exclude_current(spec, table, test_idx[inside], decision[inside], n_nodes)
            if field is not None:
                members = table['members_before'][test_idx, field]
                closed = table['closed_before'][test_idx, field]
                item['members_before_0.5'] = score_rows(spec, table, test_idx[members == 1], decision[members == 1], n_nodes, detail=False)
                item['members_not_before_inside_0.5'] = score_rows(
                    spec, table, test_idx[inside & (members == 0)], decision[inside & (members == 0)], n_nodes, detail=False)
                item['closed_before_0.5'] = score_rows(spec, table, test_idx[closed], decision[closed], n_nodes, detail=False)
        if not slim and spec['target'] == 'next_token':
            pred = decision[inside]
            rows = test_idx[inside]
            y = class_y(table, rows, spec, n_nodes)
            kind_name = _types(table['next'][rows], type_info)
            item['by_type_0.5'] = {
                name: {'n': int((kind_name == name).sum()),
                       'accuracy': None if not (kind_name == name).any() else float((pred[kind_name == name] == y[kind_name == name]).mean())}
                for name in ('node', 'operator', 'separator', 'answer', 'stop', 'other')
            }
            item['by_position_field_0.5'] = _group_accuracy(pred == y, table['field'][rows], FIELDS)
        layers.append(item)
    stacked = np.stack(pred05, 1)
    return layers, stacked


def _forward(fitted, x):
    chunks = []
    mean, scale = fitted['mean'], fitted['scale']
    with torch.no_grad():
        for start in range(0, len(x), 4096):
            batch = torch.as_tensor(np.ascontiguousarray(x[start:start + 4096]), device=mean.device, dtype=torch.float32)
            chunks.append(fitted['net']((batch - mean) / scale).float().cpu().numpy())
    return np.concatenate(chunks, 0)


def _dump_weights(path, fitted, outputs):
    path.parent.mkdir(parents=True, exist_ok=True)
    net = fitted['net']
    np.savez(path, w=net.w.detach().float().cpu().numpy(), b=net.b.detach().float().cpu().numpy(),
             mean=fitted['mean'].detach().float().cpu().numpy(), scale=fitted['scale'].detach().float().cpu().numpy(),
             steps=np.asarray(fitted['steps'], np.int32), val_loss=np.asarray(fitted['validation_loss'], np.float32),
             outputs=np.int32(outputs), layers=np.int32(net.w.shape[0]), dim=np.int32(net.w.shape[1]))


def load_fitted(path):
    with np.load(path) as saved:
        layers, dim, outputs = int(saved['layers']), int(saved['dim']), int(saved['outputs'])
        weight, bias = saved['w'].copy(), saved['b'].copy()
        mean, scale = saved['mean'].copy(), saved['scale'].copy()
    net = LayerReadout(layers, dim, outputs, 0).to('cuda:0')
    with torch.no_grad():
        net.w.copy_(torch.as_tensor(weight))
        net.b.copy_(torch.as_tensor(bias))
    net.eval().requires_grad_(False)
    return {'net': net, 'mean': torch.as_tensor(mean, device='cuda:0'),
            'scale': torch.as_tensor(scale, device='cuda:0')}


def _falling(history):
    if len(history) < 2:
        return []
    prev = np.asarray(history[-2]['val_loss'], dtype=float)
    last = np.asarray(history[-1]['val_loss'], dtype=float)
    return [bool(last[i] < prev[i] - 1e-4) for i in range(len(last))]


def _selected_losses(history, steps):
    index = {int(row['step']): row for row in history}
    train, val = [], []
    for layer, step in enumerate(steps):
        row = index.get(int(step))
        if row is None:
            train.append(None)
            val.append(None)
        else:
            train.append(row['train_loss'][layer])
            val.append(row['val_loss'][layer])
    return train, val


def _shuffle(y, mask, categorical, seed):
    if categorical:
        data = {'y': np.asarray(y).reshape(-1, 1).copy(), 'query': np.arange(len(y)),
                'mask': np.ones((len(y), 1), np.bool_)}
        return shuffled_labels(data, seed).reshape(-1)
    data = {'y': np.asarray(y).copy(), 'query': np.arange(len(y)), 'mask': np.asarray(mask)}
    return shuffled_labels(data, seed)


def token_x(table, idx, vocab):
    """Token one-hot plus fixed within-field and record-index features. Scales are not tuned."""
    if 'token_features' in table:
        return table['token_features'][idx, None].astype(np.float32)
    n = len(idx)
    features = np.zeros((n, 1, vocab + 2), np.float32)
    tokens = table['token'][idx].astype(np.int64)
    if len(tokens) and (int(tokens.min()) < 0 or int(tokens.max()) >= vocab):
        raise ValueError('token id outside the probe vocabulary')
    features[np.arange(n), 0, tokens] = 1.0
    features[:, 0, vocab] = table['index_in_field'][idx] / 32.0
    features[:, 0, vocab + 1] = table['record'][idx] / 32.0
    return features


def _fit_pack(train, val, *, outputs, categorical, steps, seed, batch_size, history_every, row_weight, val_row_weight):
    fitted = fit_readout(train, val, outputs=outputs, categorical=categorical, hidden=0, steps=steps,
                         seed=seed, row_weight=row_weight, val_row_weight=val_row_weight,
                         batch_size=batch_size, history_every=history_every,
                         early_validation_steps=(1, 5, 10, 20, 50))
    train_loss, val_loss = _selected_losses(fitted['history'], fitted['steps'])
    summary = {
        'steps': [int(step) for step in fitted['steps']],
        'validation_loss': [float(v) for v in fitted['validation_loss']],
        'train_loss_at_selected': train_loss,
        'val_loss_at_selected': val_loss,
        'val_loss_still_falling': _falling(fitted['history']),
        'selected_is_last_step': [int(step) == int(fitted['history'][-1]['step']) for step in fitted['steps']] if fitted['history'] else [],
        'history': fitted['history'],
        'early_validation_steps': [1, 5, 10, 20, 50],
    }
    return fitted, summary


def _thresholds(spec, table, val_idx, z, n_nodes, grid):
    if spec['kind'] != 'set':
        return [None] * z.shape[1], [None] * z.shape[1]
    y = table[f"{spec['source']}_{spec['target']}"][val_idx].astype(bool)
    mask = table['node_mask'][val_idx].copy()
    query = table['query'][val_idx]
    chosen, scores = [], []
    for layer in range(z.shape[1]):
        prob = 1.0 / (1.0 + np.exp(-np.clip(z[:, layer], -40, 40)))
        choice = choose_threshold(y, prob, mask, query, grid)
        chosen.append(choice['threshold'])
        scores.append(choice['macro_f1'])
    return chosen, scores


def _xy(spec, table, x, idx, n_nodes, vocab, *, features='residual'):
    if features == 'token':
        xx = token_x(table, idx, vocab)
    else:
        xx = np.ascontiguousarray(x[idx], dtype=np.float32)
    weight = query_weights(table['query'][idx])
    if spec['kind'] == 'class':
        y = class_y(table, idx, spec, n_nodes)
        if len(y) and (int(y.min()) < 0 or int(y.max()) >= outputs_of(spec, n_nodes, vocab)):
            raise ValueError(f'{spec["name"]} label outside the class space')
        return {'x': xx, 'y': y}, weight
    y = table[f"{spec['source']}_{spec['target']}"][idx].astype(np.float32)
    return {'x': xx, 'y': y, 'mask': table['node_mask'][idx].astype(np.float32)}, weight


def fit_task(spec, table, x, *, n_nodes, vocab, seed, steps, batch_size, history_every, grid, type_info,
             weight_path, pred_path):
    train_idx = population(table, spec, 0, 'inside')
    val_idx = population(table, spec, 1, 'inside')
    test_idx = population(table, spec, 2, 'all')
    test_inside = population(table, spec, 2, 'inside')
    header = {'name': spec['name'], 'kind': spec['kind'], 'space': spec['space'],
              'n_train': int(len(train_idx)), 'n_val': int(len(val_idx)),
              'n_test': int(len(test_inside)), 'n_test_defined': int(len(test_idx)),
              'fit_seed': int(seed), 'shuffle_permutation_seed': int(seed) + 17,
              'row_weight': 'inverse query frequency, rescaled to mean 1, on train and validation',
              'hidden': 0}
    if min(len(train_idx), len(val_idx), len(test_inside)) == 0:
        return {**header, 'status': 'missing', 'reason': 'empty_split'}
    outputs = outputs_of(spec, n_nodes, vocab)
    categorical = spec['kind'] == 'class'
    train, train_w = _xy(spec, table, x, train_idx, n_nodes, vocab)
    val, val_w = _xy(spec, table, x, val_idx, n_nodes, vocab)
    fitted, summary = _fit_pack(train, val, outputs=outputs, categorical=categorical, steps=steps, seed=seed,
                                batch_size=batch_size, history_every=history_every,
                                row_weight=train_w, val_row_weight=val_w)
    z_val = _forward(fitted, val['x'])
    chosen, scores = _thresholds(spec, table, val_idx, z_val, n_nodes, grid)
    z_test = _forward(fitted, np.ascontiguousarray(x[test_idx], dtype=np.float32))
    layers, pred = metrics_from_z(spec, table, test_idx, z_test, chosen, n_nodes, type_info, slim=False)
    for layer, score in zip(layers, scores):
        layer['val_macro_f1'] = score
    _dump_weights(weight_path, fitted, outputs)
    del fitted
    y_s = _shuffle(train['y'], train.get('mask'), categorical, seed + 17)
    shuffled = {'x': train['x'], 'y': y_s}
    if not categorical:
        shuffled['mask'] = train['mask']
    fitted_s, shuffle_summary = _fit_pack(shuffled, val, outputs=outputs, categorical=categorical, steps=steps,
                                          seed=seed, batch_size=batch_size, history_every=history_every,
                                          row_weight=train_w, val_row_weight=val_w)
    z_s = _forward(fitted_s, np.ascontiguousarray(x[test_idx], dtype=np.float32))
    shuffle_layers, _ = metrics_from_z(spec, table, test_idx, z_s, [PRIMARY if spec['kind'] == 'set' else None] * z_s.shape[1],
                                      n_nodes, type_info, slim=True)
    _dump_weights(weight_path.with_suffix('.shuffle.npz'), fitted_s, outputs)
    del fitted_s
    token_train, token_w = _xy(spec, table, x, train_idx, n_nodes, vocab, features='token')
    token_val, token_vw = _xy(spec, table, x, val_idx, n_nodes, vocab, features='token')
    fitted_t, token_summary = _fit_pack(token_train, token_val, outputs=outputs, categorical=categorical, steps=steps,
                                        seed=seed, batch_size=batch_size, history_every=history_every,
                                        row_weight=token_w, val_row_weight=token_vw)
    z_t = _forward(fitted_t, token_x(table, test_idx, vocab))
    token_layers, _ = metrics_from_z(spec, table, test_idx, z_t, [PRIMARY if spec['kind'] == 'set' else None] * z_t.shape[1],
                                    n_nodes, type_info, slim=True)
    _dump_weights(weight_path.with_suffix('.token.npz'), fitted_t, outputs)
    del fitted_t
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(pred_path, idx=test_idx.astype(np.int32),
             pred=pred.astype(np.uint8 if spec['kind'] == 'set' else np.int16))
    lm = None
    if spec['target'] == 'next_token':
        rows = test_inside
        correct = table['lm_correct'][rows]
        kind_name = _types(table['next'][rows], type_info)
        lm = {
            'n': int(len(rows)),
            'accuracy': None if len(rows) == 0 else float(correct.mean()),
            'by_type': {
                name: {'n': int((kind_name == name).sum()),
                       'accuracy': None if not (kind_name == name).any() else float(correct[kind_name == name].mean())}
                for name in ('node', 'operator', 'separator', 'answer', 'stop', 'other')
            },
            'by_position_field': _group_accuracy(correct, table['field'][rows], FIELDS),
            'by_stratum': _group_accuracy(correct, table['stratum'][rows], STRATA),
            'note': 'argmax of lm_head(final_norm(h)) on one bf16 prefill; not the cached decode that sampled the token, and not a DFS label',
        }
    return jsonable({
        **header, 'status': 'ok', 'outputs': outputs, **summary, 'layers': layers,
        'shuffle': {'layers': shuffle_layers, **shuffle_summary},
        'token_position': {'layers': token_layers, **token_summary,
                           'features': (str(table.get('token_feature_kind', 'field node-token counts, final node or empty boundary one-hot, length, empty flag'))
                                        if 'token_features' in table else 'token one-hot, index_in_field/32, record/32'),
                           'effective_lr_note': 'single control head; same configured optimizer and validation selection'},
        'lm_head_prefill': lm,
    })


def _done(path, pred_path):
    if not path.exists():
        return False
    payload = json.loads(path.read_text())
    if payload.get('status') != 'ok':
        return True
    return pred_path.exists()


def fit_tasks(table, x, *, n_nodes, vocab, seed, steps, batch_size, history_every, grid, type_info,
              task_dir, weight_dir, pred_dir, specs=None):
    task_dir.mkdir(parents=True, exist_ok=True)
    tasks = {}
    for spec in iter_specs() if specs is None else specs:
        safe = spec['name'].replace('/', '__')
        path = task_dir / f'{safe}.json'
        pred_path = pred_dir / f'{safe}.npz'
        if _done(path, pred_path):
            tasks[spec['name']] = json.loads(path.read_text())
            print(f'  reuse {spec["name"]}', flush=True)
            continue
        print(f'  fit {spec["name"]}', flush=True)
        result = fit_task(spec, table, x, n_nodes=n_nodes, vocab=vocab, seed=seed, steps=steps,
                          batch_size=batch_size, history_every=history_every, grid=grid, type_info=type_info,
                          weight_path=weight_dir / f'{safe}.npz', pred_path=pred_path)
        path.write_text(json.dumps(result, ensure_ascii=False) + '\n', encoding='utf-8')
        tasks[spec['name']] = result
        print(f'    {result["status"]} train={result["n_train"]} val={result["n_val"]} test={result["n_test"]}', flush=True)
    return tasks


def _load_pred(path):
    saved = np.load(path)
    return saved['idx'].astype(np.int64), saved['pred']


def _equal(table, rows, target):
    rows = np.asarray(rows, np.int64)
    if target in SET_TARGETS:
        return np.equal(table[f'true_{target}'][rows], table[f'printed_{target}'][rows]).all(1)
    if target == 'top':
        return table['true_top'][rows] == table['printed_top'][rows]
    if target == 'prev_op':
        return table['true_prev_op'][rows] == table['printed_prev_op'][rows]
    if target == 'prev_arg':
        return table['true_prev_arg'][rows] == table['printed_prev_arg'][rows]
    raise KeyError(target)


def comparisons(table, tasks, pred_dir, n_nodes, site_names=None):
    out = {}
    targets = ['stack', 'top', 'visited', 'succ', 'unsucc', 'prev_op', 'prev_arg']
    specs = list(iter_specs(site_names))
    for site, field in enumerate(STATE_FIELDS if site_names is None else site_names):
        for target in targets:
            name = f'{field}/{target}'
            true_name, printed_name = f'true/{field}/{target}', f'printed/{field}/{target}'
            true_task, printed_task = tasks.get(true_name), tasks.get(printed_name)
            if not true_task or not printed_task or true_task.get('status') != 'ok' or printed_task.get('status') != 'ok':
                out[name] = {'status': 'missing', 'reason': 'probe_missing'}
                continue
            idx_t, pred_t = _load_pred(pred_dir / f'{true_name.replace("/", "__")}.npz')
            idx_p, pred_p = _load_pred(pred_dir / f'{printed_name.replace("/", "__")}.npz')
            field_id = FIELDS.index(field) if site_names is None else site
            column = 'field' if site_names is None else 'separator_site'
            rows_t = idx_t[table[column][idx_t] == field_id]
            rows_p = idx_p[table[column][idx_p] == field_id]
            both = np.intersect1d(rows_t, rows_p, assume_unique=False)
            if len(both) == 0:
                out[name] = {'status': 'missing', 'reason': 'no_paired_rows', 'n_paired': 0}
                continue
            equal = _equal(table, both, target)
            spec_t = next(spec for spec in specs if spec['name'] == true_name)
            spec_p = next(spec for spec in specs if spec['name'] == printed_name)
            pos_t = {int(i): k for k, i in enumerate(idx_t.tolist())}
            pos_p = {int(i): k for k, i in enumerate(idx_p.tolist())}
            take_t = np.array([pos_t[int(i)] for i in both], np.int64)
            take_p = np.array([pos_p[int(i)] for i in both], np.int64)

            def _subset(spec, pred, rows_into_pred, mask):
                return score_rows(spec, table, both[mask], pred[rows_into_pred][mask], n_nodes, detail=False)

            layers = []
            for layer in range(pred_t.shape[1]):
                everyone = np.ones(len(both), np.bool_)
                layers.append({
                    'layer': LAYER_NAMES[layer],
                    'true_paired': _subset(spec_t, pred_t[:, layer], take_t, everyone),
                    'printed_paired': _subset(spec_p, pred_p[:, layer], take_p, everyone),
                    'true_agree': _subset(spec_t, pred_t[:, layer], take_t, equal),
                    'printed_agree': _subset(spec_p, pred_p[:, layer], take_p, equal),
                    'true_disagree': _subset(spec_t, pred_t[:, layer], take_t, ~equal),
                    'printed_disagree': _subset(spec_p, pred_p[:, layer], take_p, ~equal),
                })
            out[name] = jsonable({
                'status': 'ok', 'threshold': PRIMARY, 'n_paired': int(len(both)),
                'n_agree': int(equal.sum()), 'n_disagree': int((~equal).sum()),
                'agreement': float(equal.mean()), 'layers': layers,
            })
    return out


def _source_thresholds(task, width, kind):
    if kind != 'set' or not task or task.get('status') != 'ok':
        return [None] * width
    layers = task.get('layers') or []
    return [layers[i].get('calibrated_threshold') if i < len(layers) else None for i in range(width)]


def transfer_tasks(table, x, *, n_nodes, source_nodes, vocab, type_info, source_tasks, source_weights, specs=None):
    tasks = {}
    for spec in iter_specs() if specs is None else specs:
        safe = spec['name'].replace('/', '__')
        if not transfer_ok(spec, n_nodes, source_nodes):
            tasks[spec['name']] = {'status': 'missing', 'reason': 'class_space',
                                   'n_nodes': int(n_nodes), 'source_nodes': int(source_nodes)}
            continue
        path = Path(source_weights) / f'{safe}.npz'
        if not path.exists():
            tasks[spec['name']] = {'status': 'missing', 'reason': 'no_weights'}
            continue
        test_idx = population(table, spec, 2, 'all')
        test_inside = population(table, spec, 2, 'inside')
        if len(test_inside) == 0:
            tasks[spec['name']] = {'status': 'missing', 'reason': 'empty_split', 'n_test': 0,
                                   'n_test_defined': int(len(test_idx))}
            continue
        fitted = load_fitted(path)
        if int(fitted['net'].w.shape[1]) != x.shape[-1] or int(fitted['net'].w.shape[0]) != x.shape[1]:
            tasks[spec['name']] = {'status': 'missing', 'reason': 'shape',
                                   'weight_dim': int(fitted['net'].w.shape[1]), 'x_dim': int(x.shape[-1])}
            del fitted
            continue
        z = _forward(fitted, np.ascontiguousarray(x[test_idx], dtype=np.float32))
        del fitted
        thresholds = _source_thresholds(source_tasks.get(spec['name']), z.shape[1], spec['kind'])
        layers, _pred = metrics_from_z(spec, table, test_idx, z, thresholds, n_nodes, type_info, slim=False)
        controls = {}
        for suffix, features in (('shuffle', 'residual'), ('token', 'token')):
            control_path = Path(source_weights) / f'{safe}.{suffix}.npz'
            if not control_path.exists():
                controls[suffix] = {'status': 'missing', 'reason': 'no_weights'}
                continue
            control = load_fitted(control_path)
            if features == 'token':
                features_x = token_x(table, test_idx, vocab)
            else:
                features_x = np.ascontiguousarray(x[test_idx], dtype=np.float32)
            z_c = _forward(control, features_x)
            del control
            control_layers, _ = metrics_from_z(
                spec, table, test_idx, z_c, [PRIMARY if spec['kind'] == 'set' else None] * z_c.shape[1],
                n_nodes, type_info, slim=True)
            controls[suffix] = {'status': 'ok', 'layers': control_layers}
        tasks[spec['name']] = jsonable({
            'status': 'ok', 'kind': spec['kind'], 'transferred_from': 'n100',
            'threshold_source': 'n100 validation threshold, frozen; not reselected here',
            'n_test': int(len(test_inside)), 'n_test_defined': int(len(test_idx)),
            'layers': layers, 'shuffle': controls['shuffle'], 'token_position': controls['token'],
        })
        print(f'  transfer {spec["name"]} n={len(test_inside)}', flush=True)
    return tasks
