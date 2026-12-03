"""Evaluate one preserved training milestone against a frozen context-graph panel plan."""
import argparse
from contextlib import contextmanager
import hashlib
import fcntl
import json
import os
import re
import tempfile
from pathlib import Path
from cot_navigation.tools.artifacts import artifact_path

from cot_navigation.config import load_config
from cot_navigation.data.reachability.shards import atomic_json, file_sha256
from cot_navigation.data.reachability.provenance import digest
from cot_navigation.sft.trainer import Trainer
from cot_navigation.tools.envcheck import _source_fingerprint


@contextmanager
def tuning_cache(profile):
    if profile is None:
        yield None
        return
    raw = profile.read_bytes()
    files = json.loads(raw)
    allowed = r'(?:[a-z0-9]{2}/[0-9a-f]{64}\.best_config|cache/[0-9a-f]{64})'
    if (not isinstance(files, dict) or not files
            or any(not re.fullmatch(allowed, name) or not isinstance(value, dict)
                   for name, value in files.items())):
        raise ValueError('Expected frozen Inductor tuning records')
    with tempfile.TemporaryDirectory(prefix='cot-milestone-') as scratch:
        root = Path(scratch)
        for name, value in files.items():
            path = root/'inductor'/name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(json.dumps(value))
        paths = {'TORCHINDUCTOR_CACHE_DIR': str(root/'inductor'), 'TRITON_CACHE_DIR': str(root/'triton')}
        previous = {key: os.environ.get(key) for key in paths}
        os.environ.update(paths)
        try:
            yield hashlib.sha256(raw).hexdigest()
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def reusable(receipt, identity, report, predictions):
    if not receipt.is_file() or not report.is_file() or not predictions.is_file():
        return False
    try:
        saved = json.loads(receipt.read_text())
        return (saved['identity'] == identity and artifact_path(saved['report']).resolve() == report.resolve()
                and saved['report_sha256'] == file_sha256(report)
                and saved['predictions_sha256'] == file_sha256(predictions))
    except (ValueError, KeyError, TypeError):
        return False


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue-root', type=Path, required=True)
    parser.add_argument('--job', required=True)
    parser.add_argument('--step', required=True, type=int)
    parser.add_argument('--out', required=True, type=Path, help='Per-job, per-milestone output directory')
    parser.add_argument('--panel', help='One panel from the plan; default is every eligible panel')
    parser.add_argument('--tuning-profile', type=Path, help='Frozen Inductor tuning decisions from the reference GPU run (JSON)')
    args = parser.parse_args(argv)
    args.out = artifact_path(args.out)
    args.queue_root = artifact_path(args.queue_root)
    if args.tuning_profile is not None:
        args.tuning_profile = artifact_path(args.tuning_profile)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'.milestone.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tuning_cache(args.tuning_profile) as tuning_sha:
            return evaluate(args, tuning_sha)


def evaluate(args, tuning_sha):
    manifest = json.loads((args.queue_root/'manifest.json').read_text())
    plan = json.loads((args.queue_root/'evaluation_plan.json').read_text())
    job, = [j for j in manifest['jobs'] if j['name'] == args.job]
    if args.step not in plan['base_global_steps']:
        raise ValueError('Milestone outside the frozen schedule')
    panels = [p for p in plan['panels'] if p['kind'] == 'basic' or args.step in plan['structure_global_steps']]
    family = args.job.split('/', 1)[0]
    # Match production's first compiled panel and the subsequent evaluation order.
    def panel_order(panel):
        if panel['name'] == f'{family}_n64':
            rank = 0
        elif panel['name'] == f'{family}_n100':
            rank = 1
        else:
            rank = 2 if panel['kind'] == 'basic' else 3
        return rank, panel.get('family', ''), panel.get('n', 0)
    panels.sort(key=panel_order)
    if args.panel:
        panels = [p for p in panels if p['name'] == args.panel]
    if not panels:
        raise ValueError('No matching frozen panel')
    checkpoint = artifact_path(job['output'])/'checkpoints'/f'milestone_{args.step:08d}.pt'
    checkpoint_sha = file_sha256(checkpoint)
    cfg = load_config([job['config']])
    cfg.output_dir = str(args.out.resolve())
    cfg.tracking.mode = 'disabled'
    cfg.model.compile = cfg.train.compile_loss = cfg.train.compile_model_loss = False
    if (cfg.model.max_seq_len != plan['context'] or cfg.evaluation.test_samples != plan['test_samples']
            or not cfg.evaluation.save_trace_tokens or not cfg.train.semantic_evaluation):
        raise ValueError('Evaluation configuration differs from frozen plan')
    trainer = None
    source = _source_fingerprint(Path(__file__).resolve().parents[4])
    try:
        for panel in panels:
            name = panel['name']
            folder = args.out.resolve()
            data = json.loads((artifact_path(panel['root'])/'manifest.json').read_text())
            if data['splits']['test']['count'] != plan['test_samples']:
                raise ValueError(f'Test population differs for {name}')
            receipt = folder/f'receipt_{name}.json'
            report = folder/'eval'/f'free_test_milestone-{name}.json'
            predictions = report.with_name(f'predictions_test_milestone-{name}.jsonl')
            identity = dict(checkpoint=checkpoint_sha, dataset_manifest=digest(data), evaluator=source,
                            job=args.job, step=args.step, panel=name, context=plan['context'],
                            max_new_tokens=cfg.evaluation.max_new_tokens, sample_count=plan['test_samples'],
                            seed=cfg.evaluation.seed, protocol=cfg.protocol.name,
                            config_sha256=file_sha256(artifact_path(job['config'])), tuning_profile_sha256=tuning_sha)
            if reusable(receipt, identity, report, predictions):
                print('REUSE', name)
                continue
            if trainer is None:
                trainer = Trainer(cfg, evaluation_checkpoint=str(checkpoint))
                trainer.raw.eval()
                if trainer.completed != args.step:
                    raise ValueError('Checkpoint step differs from milestone')
            trainer._evaluate_extra('milestone', args.step, name + '=' + panel['root'])
            counts = json.loads(report.read_text())['overall']
            if (counts['n'], counts['positive_support'], counts['negative_support']) != (
                    plan['test_samples'], plan['positive'], plan['negative']):
                raise ValueError(f'Class support differs for {name}')
            atomic_json(receipt, dict(identity=identity, report=str(report), report_sha256=file_sha256(report),
                                      predictions_sha256=file_sha256(predictions), budget_limited=True))
            print('EVALUATED', name)
    finally:
        if trainer is not None:
            trainer.tracker.finish()
    return 0
