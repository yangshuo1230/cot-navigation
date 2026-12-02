import json,os,subprocess
from pathlib import Path
root=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified')
out=root/'outputs/dfs_clean_capacity400k_20261110'
scratch=root/'outputs/performance/unified_20261122'
scratch.mkdir(parents=True,exist_ok=True)
records=[]
for gpu in range(4):
    tmp=scratch/f'tmp_gpu{gpu}';tmp.mkdir(exist_ok=True)
    env={**os.environ,'PYTHONPATH':str(root/'src'),'CUDA_VISIBLE_DEVICES':str(gpu),
        'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2',
        'TORCHINDUCTOR_COMPILE_THREADS':'2','PYTHONUNBUFFERED':'1','TMPDIR':str(tmp),
        'TORCHINDUCTOR_CACHE_DIR':str(scratch/f'inductor_gpu{gpu}'),
        'TRITON_CACHE_DIR':str(scratch/f'triton_gpu{gpu}')}
    log=scratch/f'case{gpu}.log';report=scratch/f'case{gpu}.json'
    with log.open('a') as f:
        proc=subprocess.Popen([str(root/'.venv/bin/python'),str(root/'studies/unified_training/benchmark_unified.py'),
            '--report',str(report),'--case',str(gpu)],cwd=root,env=env,stdin=subprocess.DEVNULL,
            stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    records.append(dict(case=gpu,gpu=gpu,pid=proc.pid,log=str(log),report=str(report)))
(scratch/'processes.json').write_text(json.dumps(records,indent=2))
print(json.dumps(records))
