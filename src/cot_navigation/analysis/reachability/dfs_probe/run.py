"""Natural-trajectory linear probes for the scale-curriculum DFS model.

Run from the repository root:

    CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m cot_navigation.analysis.reachability.dfs_probe.run
"""
from __future__ import annotations

import os

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cot_navigation.analysis.reachability.common import AnalysisModel, write_json
from cot_navigation.analysis.reachability.dfs_probe.extract import extract_table, load_table, prepare, save_table
from cot_navigation.analysis.reachability.dfs_probe.metrics import answer_metrics, jsonable, subset_answer
from cot_navigation.analysis.reachability.dfs_probe.report import write_report
from cot_navigation.analysis.reachability.dfs_probe.sample import intersections, label_counts, prompt_row, select_indices
from cot_navigation.analysis.reachability.dfs_probe.train import comparisons, fit_tasks, transfer_tasks
from cot_navigation.data.reachability.dataset import ContextStore
from cot_navigation.evaluation.reachability.rollout import generate

ROOT = Path(os.environ.get('COT_ARTIFACT_ROOT', Path(__file__).resolve().parents[5])).resolve()
CODE = 'dfs_probe_v2_vocab'
EXPECTED_SHA = '5fa325dfcc0e42490379301999e74a7d676becf15e68c9cceedcc23a4aa56d0e'


def _digest(values):
    digest = hashlib.sha256()
    for item in sorted(int(value) for value in values):
        digest.update(int(item).to_bytes(8, 'little', signed=False))
    return digest.hexdigest()


def _tail_metrics(path):
    """The final eval line is huge. Keep the step-200000 training record instead."""
    if not path.exists():
        return None
    chosen = None
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if '"queries_seen"' not in line or '200000' not in line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if int(row.get('step', -1)) == 200000 and 'queries_seen' in row:
                chosen = row
    if chosen is None:
        return None
    keys = ('step', 'scale_stage', 'queries_seen', 'total_loss', 'trace_loss', 'answer_loss')
    return {key: chosen[key] for key in keys if key in chosen}


def _load_jsonl(path):
    if not path.exists():
        return []
    lines = path.read_text(encoding='utf-8').splitlines()
    rows, kept = [], []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
            kept.append(line)
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
            path.write_text('\n'.join(kept) + ('\n' if kept else ''), encoding='utf-8')
    return rows


def _append_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
        handle.flush()


def _open_store(am, root):
    if Path(root).resolve() == Path(am.store.root).resolve():
        return am.store, False
    return ContextStore(root), True


def _adj(adj):
    return [[int(node) for node in nodes] for nodes in adj]


def identify(am, cfg):
    checkpoint = (ROOT / cfg['run'] / 'checkpoints' / cfg['checkpoint_name']).resolve()
    if am.checkpoint['sha256'] != EXPECTED_SHA or am.checkpoint['sha256'] != cfg['checkpoint_sha256']:
        raise SystemExit(f'checkpoint sha is {am.checkpoint["sha256"]}, expected {EXPECTED_SHA}')
    if am.checkpoint['step'] != 200000:
        raise SystemExit(f'checkpoint step is {am.checkpoint["step"]}')
    if am.model.n_layers != 6 or am.model.d_model != 128 or len(am.tok) != 271:
        raise SystemExit('model depth, width, or vocabulary does not match the scale_v1 DFS checkpoint')
    if tuple(am.model.embed.weight.shape) != (271, 128):
        raise SystemExit(f'embedding shape is {tuple(am.model.embed.weight.shape)}')
    if '<MISTAKE>' in am.tok.stoi:
        raise SystemExit('this checkpoint must not include a MISTAKE token')
    if am.cfg.protocol.name != 'dfs_state' or am.cfg.data.knowledge != 'context_graph':
        raise SystemExit('protocol or knowledge source is not in-context dfs_state')
    if int(am.cfg.model.dropout) != 0 or am.model.training:
        raise SystemExit('the navigation model is not in dropout-free eval mode')
    for module in am.model.modules():
        if isinstance(module, nn.Dropout) and module.p != 0:
            raise SystemExit('a dropout module has nonzero probability')
    if list(am.cfg.train.scale_stage_ends) != [50000, 100000, 150000, 200000]:
        raise SystemExit('scale_stage_ends does not match the 200k scale curriculum')
    expected_roots = [
        'data/scale_v1/context_l4w4_n16_m24_train50000_s0',
        'data/scale_v1/context_l4w6_n24_m36_train50000_s0',
        'data/scale_v1/context_l4w8_n32_m48_train50000_s0',
        'data/scale_v1/context_l6w6_n36_m54_train50000_s0',
        'data/scale_v1/context_l8w8_n64_m96_train50000_s0',
        'data/scale_v1/context_l10w10_n100_m150_train50000_s0',
    ]
    expected_weights = [1, 0, 0, 0, 0, 0, 0.1, 0.1, 0.1, 0.7, 0, 0,
                        0.075, 0.075, 0.075, 0.075, 0.7, 0, 0.06, 0.06, 0.06, 0.06, 0.06, 0.7]
    roots = list(am.cfg.train.scale_roots)
    weights = [float(value) for value in am.cfg.train.scale_stage_weights]
    if roots != expected_roots or any(abs(got - want) > 1e-9 for got, want in zip(weights, expected_weights)) or len(weights) != len(expected_weights):
        raise SystemExit('scale roots or stage weights do not match the pinned curriculum')
    if list(am.cfg.train.curriculum_stage_steps) or am.cfg.train.query_hops != 'all':
        raise SystemExit('this run is a graph-scale curriculum, not a query-hop curriculum')
    if int(am.cfg.train.max_steps) != 200000 or int(am.cfg.protocol.cot_margin) != 8:
        raise SystemExit('max_steps or cot_margin does not match the pinned run')
    tail = _tail_metrics(ROOT / cfg['run'] / 'metrics.jsonl')
    return {
        'code': CODE,
        'checkpoint': str(checkpoint),
        'checkpoint_name': cfg['checkpoint_name'],
        'sha256': am.checkpoint['sha256'],
        'step': am.checkpoint['step'],
        'best_score_field_in_checkpoint': am.checkpoint['best_score'],
        'layers': am.model.n_layers,
        'd_model': am.model.d_model,
        'vocab': len(am.tok),
        'dropout': 0,
        'protocol': am.cfg.protocol.name,
        'knowledge': am.cfg.data.knowledge,
        'cot_margin': int(am.cfg.protocol.cot_margin),
        'max_seq_len': int(am.model.max_seq_len),
        'max_steps': int(am.cfg.train.max_steps),
        'query_hops': am.cfg.train.query_hops,
        'curriculum_stage_steps': list(am.cfg.train.curriculum_stage_steps),
        'scale_stage_ends': list(am.cfg.train.scale_stage_ends),
        'scale_roots': list(am.cfg.train.scale_roots),
        'scale_stage_weights': list(am.cfg.train.scale_stage_weights),
        'training_log_tail': tail,
        'not_used': ['best.pt', 'latest.pt', 'hard_dag', 'fixed graph', 'context/l10 without scale stages'],
        'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
    }


def check_prompts(am):
    checked = []
    indices = [int(index) for index in am.store.indices('val')[:2]]
    for index in indices:
        row = prompt_row(am.store, am.tok, index, 'val')
        example = am.example(index, 'val')
        prompt = list(example.row.tokens[:example.row.prompt_len])
        if prompt != list(row['prompt']) or _adj(example.adj) != _adj(row['adj']):
            raise SystemExit(f'prompt or adjacency disagrees with AnalysisModel.example at val index {index}')
        if int(example.source) != row['source'] or int(example.target) != row['target']:
            raise SystemExit(f'query endpoints disagree at val index {index}')
        checked.append({'index': index, 'prompt_len': len(prompt)})
    return {'match': True, 'checked': checked}


def audit_splits(am, settings):
    report, unions = {}, {}
    for setting in settings:
        root = ROOT / setting['root']
        store, owned = _open_store(am, root)
        try:
            n_nodes = int(store.arrays['node_token'].shape[1])
            if n_nodes != int(setting['nodes']):
                raise SystemExit(f'{setting["name"]} has {n_nodes} nodes, config says {setting["nodes"]}')
            per_split, index_sets = {}, {}
            entry = {'root': setting['root'], 'n_nodes': n_nodes, 'splits': {}}
            for split in ('train', 'val', 'test'):
                idx = store.indices(split)
                hashes = [int(value) for value in store.arrays['struct_hash'][idx].tolist()]
                per_split[split] = set(hashes)
                index_sets[split] = set(int(value) for value in idx.tolist())
                entry['splits'][split] = {
                    'n': int(len(idx)), 'struct_hash_digest': _digest(hashes),
                    'labels': label_counts(store.arrays['label'][idx]),
                }
            hash_hits = intersections(per_split)
            index_hits = intersections(index_sets)
            entry['hash_intersections'] = hash_hits
            entry['index_intersections'] = index_hits
            if hash_hits or index_hits:
                report[setting['name']] = entry
                write_json(Path('/tmp') / 'dfs_probe_split_conflict.json', jsonable(report))
                raise SystemExit(f'{setting["name"]} has overlapping graph hashes or query indices')
            unions[setting['name']] = set.union(*per_split.values())
            report[setting['name']] = entry
        finally:
            if owned:
                del store
                gc.collect()
    cross = intersections(unions)
    if cross:
        raise SystemExit(f'struct_hash collision across datasets: {cross}')
    return {'settings': report, 'cross_dataset_struct_hash_intersections': cross}


def _choose(store, role, seed, train_queries, max_val, max_test):
    chosen = {}
    splits = ('test',) if role == 'external' else ('train', 'val', 'test')
    counts = {'train': train_queries, 'val': max_val, 'test': max_test}
    for offset, split in enumerate(splits):
        idx = store.indices(split)
        chosen[split] = select_indices(idx, store.arrays['label'][idx], store.arrays['distance'][idx],
                                       counts[split], seed + offset)
    return chosen


def _answers(rows):
    grouped = {split: [] for split in ('train', 'val', 'test')}
    for row in rows:
        grouped[row['split']].append(row)
    out = {}
    for split, group in grouped.items():
        if not group:
            continue
        labels = [int(row['label']) for row in group]
        preds = [None if row['pred'] is None else int(row['pred']) for row in group]
        out[split] = {
            'all': answer_metrics(labels, preds),
            'reachable': subset_answer(labels, preds, [label == 1 for label in labels]),
            'unreachable': subset_answer(labels, preds, [label == 0 for label in labels]),
            'cot_interrupted': int(sum(bool(row.get('cot_interrupted')) for row in group)),
            'forced_stop': int(sum(bool(row.get('forced_stop')) for row in group)),
            'generation_limit_reached': int(sum(bool(row.get('generation_limit_reached')) for row in group)),
            'format_fail': int(sum(bool(row.get('format_fail')) for row in group)),
            'n': len(group),
        }
    return out


def _generate(model, tok, store, chosen, path, meta_path, batch, cot_margin, sha, generation_kwargs=None):
    meta = {'code': CODE, 'checkpoint_sha256': sha, 'indices': {split: [int(i) for i in ids] for split, ids in chosen.items()},
            'precision': 'bf16', 'greedy': True, 'cot_margin': cot_margin,
            'action_override': False, 'record_stop': False, 'edge_shuffle': False, 'teacher_forcing': False}
    if generation_kwargs:
        meta['generation_kwargs'] = generation_kwargs
    if meta_path.exists():
        previous = json.loads(meta_path.read_text())
        if previous.get('indices') != meta['indices'] or previous.get('checkpoint_sha256') != sha:
            raise SystemExit(f'existing trajectories at {path} were built for a different sample or checkpoint')
        if previous.get('generation_kwargs', {}) != meta.get('generation_kwargs', {}):
            raise SystemExit(f'generation options changed at {path}')
    have = {(row['split'], int(row['index'])): row for row in _load_jsonl(path)}
    needed = [(split, int(index)) for split, ids in chosen.items() for index in ids]
    missing = [item for item in needed if item not in have]
    print(f'  trajectories {len(needed) - len(missing)}/{len(needed)} ready', flush=True)
    cursor = 0
    while cursor < len(missing):
        chunk_keys = missing[cursor:cursor + batch]
        prompts, infos = [], []
        for split, index in chunk_keys:
            row = prompt_row(store, tok, index, split)
            prompts.append(row['prompt'])
            infos.append(row)
        try:
            generated = generate(model, prompts, 'dfs_state', tok, precision='bf16', cot_margin=cot_margin,
                                 **(generation_kwargs or {}))
        except torch.cuda.OutOfMemoryError:
            if len(prompts) == 1:
                raise
            torch.cuda.empty_cache()
            batch = max(1, len(prompts) // 2)
            print(f'  generation batch reduced to {batch}', flush=True)
            continue
        written = []
        for info, gen in zip(infos, generated):
            if int(gen['prompt_len']) != len(info['prompt']) or list(gen['tokens'][:gen['prompt_len']]) != list(info['prompt']):
                raise SystemExit(f'generated prompt does not match the canonical prompt at {info["split"]} {info["index"]}')
            written.append({
                'index': info['index'], 'split': info['split'], 'label': info['label'],
                'distance': info['distance'], 'struct_hash': info['struct_hash'], 'sample_id': info['sample_id'],
                'source': info['source'], 'target': info['target'], 'prompt_len': int(gen['prompt_len']),
                'tokens': [int(token) for token in gen['tokens']],
                'answer_token': None if gen['answer_token'] is None else int(gen['answer_token']),
                'pred': None if gen['pred'] is None else int(gen['pred']),
                'format_fail': bool(gen['format_fail']),
                'generation_limit_reached': bool(gen['generation_limit_reached']),
                'cot_interrupted': bool(gen['cot_interrupted']),
                'forced_stop': bool(gen['forced_stop']),
            })
        _append_jsonl(path, written)
        cursor += len(chunk_keys)
        print(f'  generated {cursor}/{len(missing)} missing trajectories', flush=True)
    stored = {(row['split'], int(row['index'])): row for row in _load_jsonl(path)}
    missing_after = [item for item in needed if item not in stored]
    if missing_after:
        raise SystemExit(f'{path} is still missing {len(missing_after)} trajectories')
    meta['complete'] = True
    write_json(meta_path, meta)
    return [stored[item] for item in needed]


def _signature(sha, chosen, caps):
    return {'code': CODE, 'checkpoint_sha256': sha, 'caps': caps,
            'indices_digest': _digest(index for ids in chosen.values() for index in ids)}


def _type_info(tok):
    return {
        'node_lo': tok.node_lo, 'node_hi': tok.node_lo + tok.n_node_tokens, 'vocab': len(tok),
        'ops': [tok.id(f'<{name}>') for name in ('PUSH', 'POP', 'FOUND', 'EXHAUST')],
        'seps': [tok.id('|'), tok.id(';')], 'answers': [tok.yes, tok.no], 'stop': [tok.id('<STOP>')],
    }


def _header(setting, role, n_nodes, answers, probe):
    return {
        'setting': setting, 'role': role, 'n_nodes': n_nodes, 'code': CODE,
        'node_coordinate': 'displayed token id minus node_lo; fixed node vocabulary; current-graph membership mask',
        'threshold_primary': 0.5,
        'threshold_rule': 'validation macro-F1 on inside-field rows; ties prefer the threshold nearer 0.5, then the smaller one',
        'micro': 'pool every masked node-membership decision, then compute one ratio',
        'macro': 'unweighted mean of per-query ratios; a query whose ratio is undefined is counted and omitted, not replaced by zero',
        'activation': 'embed is the token embedding before block 1; layer k is block k output before final_norm; the probe target at position t is token t+1',
        'probe': probe, 'answers': answers,
    }


def run_setting(am, cfg, setting, args):
    name, role = setting['name'], setting['role']
    out = Path(args.output)
    metrics_path = out / 'metrics' / f'{name}.json'
    feature_dir = out / 'features' / name
    if metrics_path.exists() and args.stage in {'all', 'probe', 'generate'}:
        if json.loads(metrics_path.read_text()).get('code') != CODE:
            raise SystemExit(f'{metrics_path} belongs to a different probe schema; use a new output directory')
        x_path = feature_dir / 'x.npy'
        if x_path.exists() and args.stage != 'generate':
            x_path.unlink()
        if args.stage != 'generate':
            print(f'{name}: metrics exist', flush=True)
            return
    store, owned = _open_store(am, ROOT / setting['root'])
    try:
        chosen = _choose(store, role, cfg['seed'], args.train_queries, args.max_val, args.max_test)
        overlapped = intersections({split: set(ids) for split, ids in chosen.items()})
        if overlapped:
            raise SystemExit(f'{name} selected indices overlap: {overlapped}')
        write_json(out / 'selected' / f'{name}.json', {
            'indices': {split: [int(i) for i in ids] for split, ids in chosen.items()},
            'labels': {split: label_counts(store.arrays['label'][ids]) for split, ids in chosen.items()},
        })
        traj_path = out / 'trajectories' / f'{name}.jsonl'
        rows = _generate(am.model, am.tok, store, chosen, traj_path, traj_path.with_suffix('.meta.json'),
                         args.gen_batch, int(am.cfg.protocol.cot_margin), am.checkpoint['sha256'])
        answers = _answers(rows)
        caps = {'cap_field': cfg['sample']['cap_field'], 'cap_shared': cfg['sample']['cap_shared'], 'seed': cfg['seed']}
        signature = _signature(am.checkpoint['sha256'], chosen, caps)
        feature_info = feature_dir / 'feature.json'
        ready = feature_dir.joinpath('x.npy').exists() and feature_dir.joinpath('meta.npz').exists() and feature_info.exists() and json.loads(feature_info.read_text()) == signature
        audit_path = out / 'audit' / f'{name}.json'
        audit_ok = audit_path.exists() and json.loads(audit_path.read_text()).get('signature') == signature
        if not ready or not audit_ok:
            prepared, audit, cases = prepare(store, am.tok, rows, seed=cfg['seed'], cap_field=caps['cap_field'], cap_shared=caps['cap_shared'])
            write_json(audit_path, {'signature': signature, 'counts': audit})
            write_json(out / 'cases' / f'{name}.json', jsonable(cases))
            if not ready:
                x, table = extract_table(am.model, prepared, am.tok.pad, am.tok.n_node_tokens, args.extract_batch)
                if x is None:
                    raise SystemExit(f'{name} produced no sampled positions')
                save_table(feature_dir, x, table)
                write_json(feature_info, signature)
                del x, table
            del prepared
            gc.collect()
    finally:
        if owned:
            del store
            gc.collect()
    if args.stage == 'generate':
        return
    x, table = load_table(feature_dir)
    probe = cfg['probe']
    grid = [round(i / 20, 2) for i in range(1, 20)]
    info = _type_info(am.tok)
    if role == 'ordinary':
        tasks = fit_tasks(table, x, n_nodes=am.tok.n_node_tokens, vocab=len(am.tok), seed=cfg['seed'],
                          steps=probe['steps'], batch_size=probe['batch_size'], history_every=probe['history_every'],
                          grid=grid, type_info=info, task_dir=out / 'tasks' / name,
                          weight_dir=out / 'weights' / name, pred_dir=out / 'preds' / name)
        paired = comparisons(table, tasks, out / 'preds' / name, am.tok.n_node_tokens)
        payload = {**_header(name, role, int(setting['nodes']), answers, probe), 'tasks': tasks, 'comparisons': paired}
    else:
        source = json.loads((out / 'metrics' / 'n100.json').read_text())
        tasks = transfer_tasks(table, x, n_nodes=am.tok.n_node_tokens, source_nodes=int(source['node_outputs']),
                               vocab=len(am.tok), type_info=info, source_tasks=source['tasks'],
                               source_weights=out / 'weights' / 'n100')
        payload = {**_header(name, role, int(setting['nodes']), answers, probe), 'tasks': tasks,
                   'comparisons': {}, 'transfer': 'frozen n100 probes; no fit on this dataset'}
    payload['node_outputs'] = am.tok.n_node_tokens
    write_json(metrics_path, jsonable(payload))
    del x, table
    gc.collect()
    feature_x = feature_dir / 'x.npy'
    if feature_x.exists():
        feature_x.unlink()
    pred_dir = out / 'preds' / name
    if pred_dir.exists():
        for child in pred_dir.glob('*.npz'):
            child.unlink()
    print(f'{name}: metrics written', flush=True)


def main():
    parser = argparse.ArgumentParser()
    default_out = ROOT / 'studies' / 'incontext_dfs_probe_20261104_v2'
    parser.add_argument('--config', type=Path, default=default_out / 'config.json')
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--names', nargs='*', default=None)
    parser.add_argument('--train-queries', type=int, default=None)
    parser.add_argument('--max-val', type=int, default=None)
    parser.add_argument('--max-test', type=int, default=None)
    parser.add_argument('--probe-steps', type=int, default=None)
    parser.add_argument('--history-every', type=int, default=None)
    parser.add_argument('--gen-batch', type=int, default=None)
    parser.add_argument('--extract-batch', type=int, default=None)
    parser.add_argument('--stage', choices=['all', 'audit', 'generate', 'probe', 'report'], default='all')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg.get('code') != CODE:
        raise SystemExit(f'config must explicitly use {CODE}; old results must not be overwritten')
    args.output = args.output or Path(cfg.get('output') or default_out)
    if not args.output.is_absolute():
        args.output = ROOT / args.output
    args.train_queries = cfg['sample']['train_queries'] if args.train_queries is None else args.train_queries
    args.gen_batch = args.gen_batch or cfg['generation']['batch_size']
    args.extract_batch = args.extract_batch or cfg['generation']['extract_batch']
    if args.probe_steps is not None:
        cfg['probe']['steps'] = args.probe_steps
    if args.history_every is not None:
        cfg['probe']['history_every'] = args.history_every
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == 'report':
        write_report(args.output)
        return
    # Tiny models and many short probe updates suffer from large CPU pools.
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise SystemExit('the probe run needs CUDA device 0')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision('high')
    am = AnalysisModel({'run': cfg['run'], 'checkpoint_name': cfg['checkpoint_name'],
                        'checkpoint_step': cfg['checkpoint_step']}, ROOT, device='cuda:0')
    identity = identify(am, cfg)
    identity['prompt_check'] = check_prompts(am)
    write_json(args.output / 'identity.json', jsonable(identity))
    print('identity and prompt check passed', flush=True)
    splits = audit_splits(am, cfg['settings'])
    write_json(args.output / 'splits.json', jsonable(splits))
    print('split audit passed', flush=True)
    if args.stage == 'audit':
        return
    selected = cfg['settings'] if not args.names else [item for item in cfg['settings'] if item['name'] in set(args.names)]
    if args.names and len(selected) != len(set(args.names)):
        raise SystemExit(f'unknown setting in {args.names}')
    for setting in selected:
        print(f'=== {setting["name"]} ===', flush=True)
        run_setting(am, cfg, setting, args)
    if args.stage == 'all':
        write_report(args.output)


if __name__ == '__main__':
    main()
