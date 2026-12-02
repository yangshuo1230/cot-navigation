"""Run from the root of cot-navigation-unified on the experiment host."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT = Path.cwd()
OUT = ROOT / 'outputs/analysis/dfs_report_figures_20261108'
ANALYSIS = ROOT / 'outputs/analysis'
PAIRED = ROOT / 'outputs/correction_paired_natural/launches'
LEGACY = ROOT / 'outputs/correction_reproduction_v1/launches/dfs_correction_repro_20261028'
LOSS_PARENT = PAIRED / 'dfs_paired_loss3stage_210k_s013_20261106'
TASKS = ('n32', 'n64', 'main', 'deep', 'hard')
COHORTS = {
    'base200k': [(LEGACY, 200000, 'legacy_explicit200k_s0123_comparison', 12)],
    'explicit400k': [
        (PAIRED / 'dfs_paired_matched400k_s0123_20261104', 400000, 'paired_matched_final_20261105', 24),
        (PAIRED / 'dfs_paired_matched_l12l4_400k_s0123_20261105', 400000, 'paired_matched_l4l12_final_s0123_20261106', 24)],
    'implicit400k': [(PAIRED / 'dfs_implicit_revisit400k_s0123_20261107', 400000, 'implicit_revisit400k_20261108', 24)],
    'ablation280k': [(PAIRED / 'dfs_paired_loss4stage_continue280k_s013_20261106', 280000, 'paired_loss4stage_continue280k_20261107', 36)],
}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False))
    temp.replace(path)


def plan():
    out = []
    reference_queries = {}
    for cohort, batches in COHORTS.items():
        for root, step, report, count in batches:
            runs = sorted(p.parent for p in root.glob('dfs_state/*/s*/resolved_config.yaml'))
            assert len(runs) == count, (root, len(runs), count)
            official = read(ANALYSIS / report / 'results.json')
            assert not official['missing']
            for run in runs:
                setting, seed = run.parent.name, int(run.name[1:])
                layer = 6 if cohort == 'base200k' else int(setting.split('_')[0][1:])
                for task in TASKS:
                    tag = 'last' if task == 'main' else 'last-' + task
                    meta = read(run / 'eval' / f'free_test_{tag}.json')
                    assert meta['checkpoint_step'] == step
                    p = run / 'eval' / f'predictions_test_{tag}.jsonl'
                    pred = [json.loads(s) for s in p.read_text().splitlines()]
                    ids = [(r['query_id'], r['label']) for r in pred]
                    assert len(set(ids)) == len({q for q, _ in ids}) == 512 and sum(y for _, y in ids) == 256, p
                    assert reference_queries.setdefault(task, ids) == ids, (p, 'query mismatch')
                    records = [r for r in official['results'] if r['depth'] == layer and r['seed'] == seed and r['task'] == task
                               and r.get('setting', f"l{layer}_p{r['rate']}") == setting]
                    assert len(records) == 1, (p, records)
                    summary = records[0]
                    c = Counter()
                    for row in pred:
                        y, v = row['label'], row['pred']
                        if row['format_fail'] or v not in (0, 1):
                            c['invalid_positive' if y else 'invalid_negative'] += 1
                        else:
                            c[('tp' if v else 'fn') if y else ('fp' if v else 'tn')] += 1
                    assert all(c[k] == summary[k] for k in ('tp', 'tn', 'fp', 'fn', 'invalid_positive', 'invalid_negative')), p
                    assert abs(meta['semantic']['trace_valid_rate'] - summary['legal']) < 1e-8
                    ckpt = run / 'checkpoints' / f'step_{step:08d}.pt'
                    assert ckpt.is_file() and ckpt.stat().st_size > 0, ckpt
                    out.append(dict(cohort=cohort, setting=setting, seed=seed, task=task, step=step,
                                    run=str(run.relative_to(ROOT)), report=report, tag=tag, metrics=summary))
    return out


def history(items):
    out = []
    for key in sorted({(i['cohort'], i['setting'], i['seed'], i['run'], i['step']) for i in items}):
        cohort, setting, seed, run, final = key
        run = ROOT / run
        roots = [(run, final)]
        if cohort == 'ablation280k':
            roots.insert(0, (LOSS_PARENT / 'dfs_state' / setting / f's{seed}', 210000))
        points = {}
        for folder, limit in roots:
            for p in sorted((folder / 'eval').glob('free_*.json')):
                if not re.fullmatch(r'free_\d+\.json', p.name):
                    continue
                a = read(p)
                step = a['step']
                if step > limit:
                    continue
                legal = a.get('semantic', {}).get('trace_valid_rate')
                points[step] = dict(step=step, accuracy=a['overall']['answer_accuracy'], legal=legal,
                                    n=a['overall']['n'], source=str(p.relative_to(ROOT)))
        assert points, run
        out.append(dict(cohort=cohort, setting=setting, seed=seed, points=[points[k] for k in sorted(points)]))
    return out


def old_audit():
    p = ANALYSIS / 'correction_behavior/paired_matched_mixed_b128_20261105/summary.json'
    data = read(p)
    assert data['complete'] and len(data['results']) == 120
    return {('explicit400k', r['model']['group'], r['model']['seed'], r['task']): r['summaries']['all'] for r in data['results']}


def identity(item):
    return tuple(item[k] for k in ('cohort', 'setting', 'seed', 'task'))


def audit_path(item):
    return OUT / 'audits' / ('__'.join(map(str, identity(item))) + '.json')


def export():
    items = read(OUT / 'plan.json')
    existing = old_audit()
    for i in items:
        p = audit_path(i)
        i['audit'] = read(p) if p.exists() else existing.get(identity(i))
    output = dict(terminal=items, history=history(items), first_error_ready=sum(i['audit'] is not None for i in items))
    write(OUT / 'plot_data.json', output)
    print(json.dumps(dict(terminal=len(items), history=len(output['history']), first_error_ready=output['first_error_ready'])))


def work(index, workers, batch):
    import gc
    import os
    os.environ['WANDB_MODE'] = 'disabled'
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '2')
    import torch
    from cot_navigation.analysis.common import AnalysisModel
    from cot_navigation.analysis.natural_event_audit import analyze
    from cot_navigation.config import load_config
    from cot_navigation.data.dataset import ContextStore
    from cot_navigation.data.scale_prepared import ScalePreparedRows
    from cot_navigation.evaluation.rollout import generate
    from cot_navigation.models.compiled_inference import CompiledInference
    from cot_navigation.protocols.tokenizer import Tokenizer

    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.20)
    torch.backends.cuda.matmul.allow_tf32 = True
    items = read(OUT / 'plan.json')
    existing = old_audit()
    missing = [i for i in items if identity(i) not in existing]
    paths = sorted({i['run'] for i in missing})
    for run in paths[index::workers]:
        block = [i for i in missing if i['run'] == run and not audit_path(i).exists()]
        if not block:
            continue
        step = block[0]['step']
        am = AnalysisModel(dict(run=run, checkpoint_name=f'step_{step:08d}.pt', checkpoint_step=step), ROOT)
        model = CompiledInference(am.model).eval()
        roots = dict(s.split('=', 1) for s in am.cfg.evaluation.extra_sets)
        roots['main'] = am.cfg.data.root
        for item in block:
            task = item['task']
            p = ROOT / run / 'eval' / f"predictions_test_{item['tag']}.jsonl"
            preds = [json.loads(line) for line in p.read_text().splitlines()]
            store = ContextStore(ROOT / roots[task])
            cfg = am.cfg
            if task == 'hard':
                cfg = load_config([ROOT/'outputs/hard_dag_v1/launches/hard_dag_v1_s0/context/curriculum/dfs_state/resolved_config.yaml'])
            tok = Tokenizer.from_config(cfg)
            assert am.tok.itos[:len(tok)] == tok.itos, run
            prepared = ScalePreparedRows(store, cfg, tok)
            types, pos = Counter(), Counter()
            matches = 0
            for start in range(0, len(preds), batch):
                subset = preds[start:start + batch]
                refs = [prepared.row(r['query_id'], 0) for r in subset]
                with torch.inference_mode():
                    generated = generate(model, [r.tokens[:r.prompt_len] for r in refs], 'dfs_state', am.tok,
                                         precision='bf16', cot_margin=am.cfg.protocol.cot_margin)
                for row, ref, g in zip(subset, refs, generated, strict=True):
                    q, y = row['query_id'], row['label']
                    assert int(store.arrays['label'][q]) == y
                    nodes = store.node_vocab_ids(q, am.tok)
                    adj = {nodes[u]: [nodes[v] for v in vs] for u, vs in enumerate(store.adj(q))}
                    a = analyze(g['trace_tokens'], g['pred'], adj, nodes[int(store.arrays['s_topo'][q])],
                                nodes[int(store.arrays['t_topo'][q])], am.tok, label=y, prompt_len=ref.prompt_len,
                                max_seq_len=am.model.max_seq_len, interrupted=g['cot_interrupted'])
                    if a['first'] is not None:
                        types[a['first']['kind']] += 1
                        pos[str(a['first']['token'])] += 1
                    matches += int((g['pred'], g['format_fail']) == (row['pred'], row['format_fail']))
                print('progress', run, task, min(start + batch, len(preds)), flush=True)
            assert sum(types.values()) == sum(pos.values()) <= len(preds)
            write(audit_path(item), dict(counts=dict(n=len(preds), first_error_queries=sum(types.values())),
                 first_types=dict(types), first_position=dict(token=dict(pos)), prediction_matches=matches,
                 generation_batch=batch, checkpoint=am.checkpoint, source='fresh bf16 greedy rollout'))
            print('complete', run, task, flush=True)
            del prepared, store
        del model, am
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=('plan', 'export', 'work'))
    p.add_argument('--index', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--batch', type=int, default=128)
    args = p.parse_args()
    if args.action == 'plan':
        write(OUT / 'plan.json', plan())
        export()
    elif args.action == 'export':
        export()
    else:
        work(args.index, args.workers, args.batch)
