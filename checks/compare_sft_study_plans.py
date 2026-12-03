"""Compare complete SFT study plans from frozen parent configurations in a scratch directory."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


CASES = {'dual-attention': 'train_dual_attention', 'curriculum-loss-swa': 'train_curriculum_loss_swa',
         'self-correction': 'train_self_correction'}
PARENTS = [
    f'outputs/hard_dag_v1/launches/hard_dag_v1_s0/context/curriculum/{p}/resolved_config.yaml'
    for p in ('dfs_state', 'bfs_state')
] + [f'outputs/scale_v1/launches/scale_v1_s0/context/curriculum/{p}/resolved_config.yaml'
     for p in ('dfs_state', 'bfs_state')]


def generate(args):
    root = args.scratch
    os.chdir(root)
    flags = ['--dry-run', '--run-name', 'comparison', '--gpus', '0', '--tracking', 'disabled']
    # Only the planner runs. A fixed inventory makes this check usable on CPU hosts.
    def inventory():
        return [dict(index=0, idle=True, memory_free_mb=0)]
    if args.worker == 'native':
        from cot_navigation.cli import main
        from cot_navigation.tools import study_scheduler
        study_scheduler.idle_gpus = inventory
        for command in CASES:
            assert main(['sft', command, *flags]) == 0
    else:
        from cot_navigation.runtime import workspace
        workspace.ROOT = root
        for script in CASES.values():
            spec = importlib.util.spec_from_file_location(script, args.legacy/'scripts'/f'{script}.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.ROOT = module.engine.ROOT = root
            module.engine.idle_gpus = inventory
            module.OLD = root/'outputs/scale_v1/launches/scale_v1_s0'
            if script == 'train_self_correction':
                module.OLD = module.OLD/'context/curriculum'
            assert module.main(flags) == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--worker', choices=('native', 'legacy'), help=argparse.SUPPRESS)
    parser.add_argument('--scratch', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.legacy = args.legacy.resolve()
    if args.worker:
        generate(args)
        return
    here = Path(__file__).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in [*PARENTS, 'configs/study_paths.json', 'configs/train/throughput.yaml']:
            dest = root/name
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile((args.inputs if name in PARENTS else args.legacy)/name, dest)
        inventories = []
        for worker, source in [('native', here.parents[1]), ('legacy', args.legacy)]:
            env = dict(os.environ, PYTHONPATH=str(source/'src'), COT_ARTIFACT_ROOT=str(root),
                       CUDA_VISIBLE_DEVICES='', WANDB_MODE='disabled', PYTHONDONTWRITEBYTECODE='1')
            subprocess.run([sys.executable, str(here), '--legacy', str(args.legacy), '--inputs', str(args.inputs),
                            '--out', str(args.out), '--worker', worker, '--scratch', str(root)], env=env, check=True)
            folder = root/'configs/generated'
            inventories.append({str(f.relative_to(folder)): hashlib.sha256(f.read_bytes()).hexdigest()
                                for f in folder.rglob('*') if f.is_file()})
            folder.rename(folder.with_name(worker))
        if inventories[0] != inventories[1] or sum(k.endswith('.yaml') for k in inventories[0]) != 21:
            raise ValueError('study plans, generated manifest or job count differ')
        args.out.write_text(json.dumps(dict(configurations=21, sha256=inventories[0]), indent=2) + '\n')


if __name__ == '__main__':
    main()
