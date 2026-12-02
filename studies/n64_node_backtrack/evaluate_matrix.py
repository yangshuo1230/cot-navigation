"""Evaluate independent checkpoints concurrently on otherwise available GPUs."""
import argparse
import collections
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/dfs_node_backtrack_20261127'
OUT = BASE / 'independent_test'
sys.path[:0] = [str(ROOT / 'studies/n64_clean'), str(ROOT / 'src')]
import eval_queue
from parallel_panels import capacity


def read(path):
    return json.loads(path.read_bytes())


def inventory():
    def query(fields):
        return subprocess.check_output(['nvidia-smi', '--query-' + fields,
            '--format=csv,noheader,nounits'], text=True).strip().splitlines()
    contexts = collections.Counter(query('compute-apps=gpu_uuid'))
    result = []
    for line in query('gpu=index,uuid,memory.used,memory.free,utilization.gpu'):
        idx, uuid, used, free, util = map(str.strip, line.split(','))
        result.append((int(idx), contexts[uuid], int(used), int(free), int(util)))
    return result


def worker(job, step, panel):
    import torch
    import evaluate
    torch.use_deterministic_algorithms(True)
    evaluate.OUT = OUT
    sys.argv = ['evaluate', '--job', job, '--step', str(step), '--gpu', '0']
    if panel:
        sys.argv += ['--panel', panel]
    evaluate.main()


def launch(job, step, gpu, log_path, lock, cache, panel=None, dest=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUBLAS_WORKSPACE_CONFIG=':4096:8',
        OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
        NUMPY_MADVISE_HUGEPAGE='0', TORCHINDUCTOR_COMPILE_THREADS='1',
        TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'), TRITON_CACHE_DIR=str(cache/'triton'))
    args = [sys.executable, '-u', __file__, '--worker', job, '--step', str(step)]
    if panel:
        args += ['--panel', panel]
    if dest:
        env['COT_PANEL_DEST'] = str(dest)
    with log_path.open('ab') as log:
        return subprocess.Popen(args, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))


def benchmark(gpu, lock, cache):
    """Warm once, then time identical serial and concurrent full panels."""
    folder = OUT/'concurrency_check'
    folder.mkdir(exist_ok=True)
    job = 'hard/dfs_nodes_backtrack/L5/s0/medium'
    panel = 'hard_n64'
    hashes = []
    elapsed = []
    for phase, count in [('warm', 1), ('serial', 1), ('parallel', 2)]:
        paths = [folder/f'{phase}_{i}_{time.time_ns()}' for i in range(count)]
        t = time.monotonic()
        procs = [launch(job, 300000, gpu, folder/(p.name+'.log'), lock, cache, panel, p) for p in paths]
        codes = [p.wait() for p in procs]
        if any(codes):
            raise RuntimeError(f'benchmark {phase}: {codes}')
        elapsed.append(time.monotonic()-t)
        for p in paths:
            r = read(p/f'receipt_{panel}.json')
            trace = p/f'traces/free_test_milestone-{panel}.txt'
            hashes.append((r['predictions_sha256'], hashlib.sha256(trace.read_bytes()).hexdigest()))
    result = dict(job=job, panel=panel, matched=len(set(hashes)) == 1, hashes=hashes,
        serial_seconds=elapsed[1], parallel_seconds=elapsed[2], speedup=2*elapsed[1]/elapsed[2])
    eval_queue.save(folder/'result.json', result)
    if not result['matched']:
        raise RuntimeError('concurrency replay differs')


def run(host):
    manifest = read(OUT/'manifest.json')
    plan = read(OUT/'evaluation_plan.json')
    assert os.uname().nodename == manifest['hosts'][host]['hostname']
    tasks = eval_queue.tasks_for(manifest, plan, host)
    def priority(t):
        family, _, depth, seed, pool = t['job'].split('/')
        return (t['step'] != 300000, not (family == 'hard' and
            (depth, pool) in [('L12', 'small'), ('L5', 'medium')]))
    tasks.sort(key=priority)
    queue = OUT/f'test_queue_host{host}'
    logs = queue/'logs'
    logs.mkdir(parents=True, exist_ok=True)
    lock = (queue/'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = queue/'status.json'
    identity = hashlib.sha256(json.dumps([manifest, plan, 'bf16-fixed-algorithms-v1'],sort_keys=True).encode()).hexdigest()
    state = read(status) if status.exists() else dict(identity=identity, completed=[], attempts={}, failed={})
    assert identity == state['identity']
    done = set(state['completed'])
    cache = BASE/f'evaluation_cache_{host}'
    active = {}
    bench = None
    bench_result = OUT/'concurrency_check/result.json'
    while True:
        for key, (proc, gpu, task) in list(active.items()):
            rc = proc.poll()
            if rc is None:
                continue
            del active[key]
            folder = OUT/'evaluations'/task['job']/f"step_{task['step']:08d}"
            names = {p['name'] for p in plan['panels'] if p['kind']=='basic' or task['step'] in plan['structure_global_steps']}
            if rc == 0 and all((folder/f'receipt_{n}.json').is_file() for n in names):
                done.add(key)
            else:
                state['failed'][key] = dict(returncode=rc, attempt=state['attempts'][key])
        pending = [t for t in tasks if (key:=eval_queue.tid(t)) not in done and key not in active
                   and state['attempts'].get(key,0)<2]
        if bench and bench.poll() is not None:
            if bench.returncode:
                (OUT/'benchmark_error').touch()
            bench = None
        paused = ((queue/'PAUSE').exists() or (OUT/'benchmark_error').exists()
                  or shutil.disk_usage(OUT).free < 100*1024**3)
        ready = [t for t in pending if (Path(t['output'])/'checkpoints'/f"milestone_{t['step']:08d}.pt").is_file()]
        cards = inventory()
        if host == 1 and not bench and not bench_result.exists() and not paused:
            if any(g==7 and n==0 and used<256 for g,n,used,_,_ in cards):
                with (queue/'benchmark.log').open('ab') as log:
                    bench = subprocess.Popen([sys.executable,'-u',__file__,'--benchmark',str(host),'--gpu','7'],
                        stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),),
                        env=dict(os.environ, COT_EVAL_LOCK=str(lock.fileno())))
        limit = 2
        if bench_result.exists():
            result = read(bench_result)
            if not result['matched']:
                paused = True
            elif result['speedup'] < 1:
                limit = 1
        for gpu, nctx, used, free, util in cards:
            if paused or not ready or (host == 1 and gpu == 7 and bench):
                continue
            occupied = sum(item[1]==gpu for item in active.values())
            if occupied >= limit:
                continue
            if occupied:
                if nctx != occupied or free < 16384 or capacity() < 64*1024**3:
                    continue
            elif nctx or used>=256 or util>=10:
                continue
            task = ready.pop(0)
            key = eval_queue.tid(task)
            attempt = state['attempts'].get(key,0)+1
            proc = launch(task['job'],task['step'],gpu,logs/f'{key}.attempt{attempt}.log',lock,cache)
            state['attempts'][key] = attempt
            state['failed'].pop(key,None)
            active[key] = (proc,gpu,task)
        state.update(completed=sorted(done), pending=[eval_queue.tid(t) for t in pending if eval_queue.tid(t) not in active],
            running={k:dict(pid=p.pid,gpu=g,job=t['job'],step=t['step']) for k,(p,g,t) in active.items()},
            paused=paused, updated=time.time(), total=len(tasks))
        eval_queue.save(status,state)
        if not active and not pending and not bench:
            break
        time.sleep(6)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--host',type=int,choices=[0,1])
    parser.add_argument('--worker')
    parser.add_argument('--step',type=int)
    parser.add_argument('--panel')
    parser.add_argument('--benchmark',type=int)
    parser.add_argument('--gpu',type=int)
    args=parser.parse_args()
    if args.worker:
        worker(args.worker,args.step,args.panel)
    elif args.benchmark is not None:
        with os.fdopen(os.dup(int(os.environ['COT_EVAL_LOCK'])),'a') as lock:
            benchmark(args.gpu,lock,BASE/f'evaluation_cache_{args.benchmark}')
    else:
        run(args.host)
