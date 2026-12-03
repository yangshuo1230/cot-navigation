from pathlib import Path
import os,subprocess,json
root=Path('__COT_PRIVATE_TEXT_00000__');out=root/'research/scale_trace_audit_20261019'
procs=[]
for worker,gpu in enumerate(range(1,8)):
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),WANDB_MODE='disabled',OMP_NUM_THREADS='2',PYTHONPATH=str(root/'src'))
 log=(out/f'worker_{worker}.log').open('a')
 p=subprocess.Popen([str(root/'.venv/bin/python'),str(out/'audit.py'),'--worker',str(worker)],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
 log.close();procs.append(dict(worker=worker,gpu=gpu,pid=p.pid))
(out/'launch.json').write_text(json.dumps(procs,indent=2));print(json.dumps(procs))
