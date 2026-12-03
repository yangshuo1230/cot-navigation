"""Run two public standard SFT updates with BF16, fused AdamW and compiled model/loss."""
import argparse
import json
import os
from pathlib import Path
import runpy

import torch
from compare_training import state

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['legacy','legacy_repeat','legacy_resume','candidate','resume'])
    parser.add_argument('scratch',type=Path)
    parser.add_argument('result',type=Path)
    args=parser.parse_args()
    from cot_navigation.cli import main as cli
    import cot_navigation
    source=Path(cot_navigation.__file__).resolve().parents[1]
    assert str(source)==os.environ['PYTHONPATH']
    torch.set_num_threads(1)
    if os.environ.get('PARITY_DETERMINISTIC')=='1':
        torch.use_deterministic_algorithms(True)
    base=args.scratch.resolve()
    cfg=runpy.run_path(str(source.parent/'tests/test_train.py'))['_write_cfg'](base/'cfg',base/'unused',2,base/'data')
    out=base/args.mode
    switches=['runtime.device=cuda','runtime.fused_adamw=auto','train.precision=bf16','model.compile=true','model.attn_impl=sdpa',
              'train.compile_loss=true','train.save_interval=1','protocol.name=dfs_nodes']
    opts=['--config',str(cfg)]+[x for s in switches for x in ('--set',s)]
    assert cli(['data','prepare',*opts,'--protocols','dfs_nodes'])==0
    stage=['train'] if args.mode.startswith('legacy') else ['sft','standard']
    resume=['--resume',str(base/'legacy/checkpoints/step_00000001.pt')] if args.mode.endswith('resume') else []
    destination=['--set',f'output_dir={out}'] if args.mode.startswith('legacy') else ['--out',str(out)]
    assert cli([*stage,*opts,*destination,*resume])==0
    env=json.loads((out/'env.json').read_text())
    assert env['training_performance']['compile_loss'] and env['cuda']['device_count']==1
    losses=[json.loads(s)['total_loss'] for s in (out/'metrics.jsonl').read_text().splitlines() if 'total_loss' in s]
    assert len(losses)==(1 if resume else 2)
    args.result.write_text(json.dumps(dict(states=state(out/'checkpoints/latest.pt'),losses=losses,optimizer=env['optimizer'],
                                         performance=env['training_performance']),indent=2)+'\n')
if __name__=='__main__':
    main()
