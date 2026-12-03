"""Compare two CPU updates on frozen self-correction study inputs and full-size batches."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def run_arm(args):
    import torch
    from compare_training import digest
    from cot_navigation.config import load_config
    if args.worker == 'native':
        from cot_navigation.sft.trainer import Trainer
    else:
        from cot_navigation.training.trainer import Trainer
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config, = args.config
    cfg = load_config([config], [
        'runtime.device=cpu', 'train.precision=fp32', 'model.compile=false',
        'train.compile_loss=false', 'train.compile_model_loss=false', 'train.deterministic=true',
        'train.log_interval=1', 'train.persist_outputs=false', 'evaluation.compile_generation=false',
        'tracking.mode=disabled'])
    rows, losses = [], []
    corrected = 0

    class Replay(Trainer):
        def _training_task(self, index):
            nonlocal corrected
            row = super()._training_task(index)
            corrected += int(row.meta.get('mistake', False))
            rows.append(digest(asdict(row)))
            return row

        def _update(self, collect_metrics=True):
            metrics = super()._update(collect_metrics)
            losses.append(metrics['total_loss'])
            return metrics

    trainer = Replay(cfg)
    initial = digest(trainer.raw.state_dict())
    trainer.fit(stop_at=2)
    result = dict(samples=len(rows), corrected=corrected, batch_sha256=digest(rows), losses=losses,
                  step=trainer.completed, model=digest(trainer.raw.state_dict()),
                  optimizer=digest(trainer.opt.state_dict()), torch_rng=digest(torch.get_rng_state()))
    if not corrected or result['model'] == initial or trainer.completed != 2:
        raise ValueError(f'expected two real correction updates: {config}')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--legacy', type=Path, required=True)
    p.add_argument('--assets', type=Path, required=True, help='Workspace containing the frozen data tree')
    p.add_argument('--config', type=Path, required=True, action='append')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--worker', choices=['native', 'legacy'], help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        args.out.write_text(json.dumps(run_arm(args), indent=2))
        return
    here = Path(__file__).resolve()
    legacy, assets = args.legacy.resolve(), args.assets.resolve()
    result = {}
    with TemporaryDirectory() as tmp:
        for cfg in args.config:
            if cfg.name in result:
                p.error(f'configuration names must be unique: {cfg.name}')
            values = []
            for mode, root in [('native', here.parents[1]), ('legacy', legacy)]:
                output = Path(tmp) / f'{mode}.json'
                env = dict(os.environ, PYTHONPATH=str(root/'src'), CUDA_VISIBLE_DEVICES='',
                           PYTHONDONTWRITEBYTECODE='1', COT_ARTIFACT_ROOT=str(assets), WANDB_MODE='disabled',
                           OMP_THREAD_LIMIT='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
                subprocess.run([sys.executable, str(here), '--worker', mode, '--legacy', str(legacy),
                                '--assets', str(assets), '--config', str(cfg.resolve()), '--out', str(output)],
                               cwd=assets, env=env, check=True)
                values.append(json.loads(output.read_bytes()))
            if values[0] != values[1]:
                raise ValueError(f'self-correction replay differs: {cfg}')
            result[cfg.name] = values[0]
    args.out.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
