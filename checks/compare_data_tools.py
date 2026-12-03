"""Exercise bidirectional prepared-data handoff, interrupted writes, smoke and dry-run launch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('legacy',type=Path);p.add_argument('result',type=Path)
    a=p.parse_args()
    old=a.legacy.resolve();new=Path(__file__).resolve().parents[1]
    from compare_training import digest
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        create=runpy.run_path(str(new/'tests/test_train.py'))['_write_cfg']
        def cli(candidate, group, args, error=None, **env):
            args=list(map(str,args))
            if candidate:
                cmd=[sys.executable,str(new/'nav.py'),group,*args]
            else:
                cmd=[sys.executable,'-m','cot_navigation.cli',*([group] if group=='data' else []),*args]
            e=dict(os.environ,PYTHONPATH=str((new if candidate else old)/'src'),CUDA_VISIBLE_DEVICES='',WANDB_MODE='disabled')
            proc=subprocess.run(cmd,cwd=work,env={**e,**env},text=True,capture_output=True)
            if error:
                assert proc.returncode and error in proc.stdout+proc.stderr,proc.stderr
            elif proc.returncode: raise RuntimeError(proc.stderr)
            if proc.returncode and error not in proc.stdout:return
            start=proc.stdout.rfind('\n{')
            return json.loads(proc.stdout[start+1:])
        report={}
        def hashes(data):
            return {str(p.relative_to(data)):hashlib.sha256(p.read_bytes()).hexdigest() for p in data.rglob('*.npz')}
        for first,name in [(False,'old_to_new'),(True,'new_to_old')]:
            data=work/name
            cfg=create(work/(name+'_cfg'),work/'unused',1,data)
            opts=['prepare','--config',cfg,'--protocols','path','dfs_nodes_backtrack','bfs_nodes_expand']
            assert not cli(first,'data',opts)['reused']
            original=hashes(data)
            assert cli(not first,'data',opts)['reused']
            raw=next((data/'train').glob('*.npz'))
            cache=next((data/'prepared').glob('*.npz'))
            Path(str(raw)+'.complete').unlink()
            raw.write_bytes(b'incomplete')
            cache.write_bytes(b'incomplete')
            assert not cli(not first,'data',opts)['reused']
            assert hashes(data)==original and cli(first,'data',opts)['reused']
            cli(not first,'data',[*opts,'--set','data.data_seed=18'],error='generation configuration mismatch')
            assert hashes(data)==original
            report[name]=dict(npz=original,ready_after_repair=True,changed_seed_rejected=True)
        assert report['old_to_new']==report['new_to_old']
        fake=work/'bin';fake.mkdir();smi=fake/'nvidia-smi'
        smi.write_text('#!/bin/sh\ncase "$*" in\n*query-compute-apps*) echo "GPU-b, 1000, 3000";;\n*) echo "1, 0, 80000, 0, GPU-a"; echo "3, 3000, 77000, 90, GPU-b";;\nesac\n')
        smi.chmod(0o755)
        previews=[]
        for candidate in (False,True):
            args=['launch','--command','python fixture.py','--output-root',work/'launch']
            env=dict(PATH=str(fake)+os.pathsep+os.environ['PATH'])
            idle=cli(candidate,'tools',args,**env)
            busy=cli(candidate,'tools',[*args,'--gpus','3'],error='Refusing to share',**env)
            assert idle['assignments'][0]['gpu']==1 and not idle['started']
            assert busy['exit_code']==2 and not busy['started'] and not (work/'launch').exists()
            idle['assignments'][0].pop('log');idle['assignments'][0].pop('pid_file')
            previews.append([idle,busy])
        assert previews[0]==previews[1]
        report['launch_preview']=previews[0]
        smokes=[cli(candidate,'tools',['smoke','--config',old/'configs/experiments/smoke_context.yaml','--steps','1',
                                       '--set','runtime.device=cpu','--set','train.precision=fp32']) for candidate in (False,True)]
        assert smokes[0]==smokes[1] and smokes[1]['temporary_data_cleaned'] and not smokes[1]['checkpoints_saved']
        report['smoke']=dict(runs=sorted(smokes[1]['runs']),hash=digest(smokes[1]))
        a.result.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    main()
