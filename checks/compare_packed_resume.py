"""Run both public packed trainers against frozen N80 banks; compare cross-resume."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from compare_training import digest

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('legacy', type=Path)
    parser.add_argument('result', type=Path)
    args = parser.parse_args()
    old = args.legacy.resolve()
    new = Path(__file__).resolve().parents[1]
    env = dict(os.environ, OMP_THREAD_LIMIT='1', CUDA_VISIBLE_DEVICES='', WANDB_MODE='disabled', PYTHONDONTWRITEBYTECODE='1')
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for backend, study, protocol in [('v6','fixed_navigation_protocols_v6','direct'), ('v7','fixed_navigation_hard_v7','path')]:
            resource = old/'studies'/study
            world = resource/'worlds' if backend == 'v7' else old/'studies/fixed_navigation_v5'
            base = ['--world','n80_g0','--protocol',protocol,'--execute','--tracking','disabled','--gpu','-1','--device','cpu','--eager']
            def run(candidate, name, step, *opts, error=None):
                entry = [str(new/'nav.py'),'sft','packed','--backend',backend] if candidate else [str(resource/'train_protocol.py')]
                out = root/(backend+name)
                proc = subprocess.run([sys.executable,*entry,*base,'--output',str(out),'--stop-after',str(step),*opts],
                                      env=dict(env,PYTHONPATH=str((new if candidate else old)/'src')),cwd=root,capture_output=True,text=True)
                if error:
                    assert proc.returncode and error in proc.stderr, proc.stderr
                    return
                if proc.returncode: raise RuntimeError(proc.stderr)
                return torch.load(out/'latest.pt',map_location='cpu',weights_only=False)
            full = run(False,'full',2)
            one = run(False,'bridge',1)
            run(True,'bridge',2,'--resume',error='unknown source hash')
            cross = run(True,'bridge',2,'--resume','--migrate-checkpoint')
            assert full.keys() == cross.keys()
            hashes = {k:digest(v) for k,v in cross.items() if k!='job'}
            expected = {k:digest(v) for k,v in full.items() if k!='job'}
            assert hashes == expected, {k:(expected[k], hashes[k]) for k in hashes if hashes[k]!=expected[k]}
            assert cross['step']==2 and digest(one['model'])!=hashes['model']
            assert full['job']['source_hash'] != cross['job']['source_hash']
            assert {k:v for k,v in cross['job'].items() if k!='source_hash'} == {k:v for k,v in full['job'].items() if k!='source_hash'}
            report[backend] = dict(protocol=protocol,world=full['job']['world'],bank_hash=full['job']['bank_hash'],
                                   old_hash=full['job']['source_hash'],new_hash=cross['job']['source_hash'],
                                   implicit_migration_rejected=True,step2_hashes=hashes)
    args.result.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    main()
