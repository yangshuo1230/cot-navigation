"""Run from the unified repository root on the two shared-storage hosts."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path.cwd()
OUT = ROOT / 'outputs/dfs_hard_n120_20261129'
sys.path[:0] = [str(ROOT/'studies/n64_clean'), str(ROOT/'src')]
PROTOS = ['dfs_nodes_backtrack', 'dfs_state']

def save(path, data):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)

def prepare_panel():
    import prepare
    OUT.mkdir(exist_ok=True)
    prepare.SHAPES[120] = (10, 12)
    root = prepare.dataset('hard', 120)
    for proto in PROTOS:
        prepare.prepare_cache(root, proto)
    jobs = []
    for proto, run in zip(PROTOS, ['dfs_node_backtrack_20261127','dfs_n64_short300k_20261122']):
        for depth in [9,12]:
            for seed in range(4):
                name = f'hard/{proto}/L{depth}/s{seed}/large'
                model = ROOT/'outputs'/run/name
                for step in [60000,300000]:
                    assert (model/'checkpoints'/f'milestone_{step:08d}.pt').is_file()
                jobs.append(dict(name=name, output=str(model), config=str(model/'resolved_config.yaml')))
    save(OUT/'manifest.json',dict(jobs=jobs))
    save(OUT/'evaluation_plan.json',dict(base_global_steps=[60000,300000],structure_global_steps=[],
        panels=[dict(name='hard_n120', n=120, family='hard',kind='basic',root=str(root))]))

def oracle(job, cfg_path, step_dir):
    import torch
    from cot_navigation.config import load_config
    from cot_navigation.models.transformer import build_model
    from cot_navigation.protocols.clean_audit import audit_clean_trace
    from cot_navigation.protocols.tokenizer import Tokenizer
    from cot_navigation.evaluation.rollout import generate
    cfg = load_config([cfg_path])
    tok = Tokenizer.from_config(cfg)
    model = build_model(cfg.model,len(tok),tok.pad)
    weights = torch.load(Path(cfg_path).parent/'checkpoints/milestone_00300000.pt',weights_only=False,map_location='cpu')
    model.load_state_dict(weights['model'])
    del weights
    model.cuda().eval()
    predpath = step_dir/'eval/predictions_test_milestone-hard_n120.jsonl'
    items = [json.loads(line) for line in predpath.read_bytes().splitlines()]
    assert len(items)==1024
    result = []
    for i in range(0,len(items),64):
        batch = items[i:i+64]
        prompts = [r['prompt_tokens'] for r in batch]
        # Every legal explicit DFS has at most 2*N-1 node tokens.
        forced = generate(model,[p+[p[-3]] for p in prompts],PROTOS[0],tok,'bf16',max_new_tokens=242,cot_margin=8)
        free = generate(model,prompts,PROTOS[0],tok,'bf16',max_new_tokens=242,cot_margin=8)
        for r,p,f,b in zip(batch,prompts,forced,free):
            adj = defaultdict(set)
            for j in range(0,len(p)-4,3):
                adj[p[j+1]].add(p[j+2])
                adj[p[j+2]]
            adj[p[-3]]; adj[p[-2]]
            def score(row, prefix):
                return audit_clean_trace(prefix+row['trace_tokens'],r['label'],PROTOS[0],adj,p[-3],p[-2],tok,
                                         budget_terminated=row['generation_limit_reached'])
            fs,bs=score(f,[p[-3]]),score(b,[])
            result.append(dict(q=r['query_id'],label=r['label'],archived=r['semantic_valid'],free=bs['valid'],
                               forced=fs['valid'],first_free=bs['first'],first_forced=fs['first']))
    save(step_dir/'forced_source.json',result)

def run_card(gpu, proto, depth, seed):
    name=f'hard/{proto}/L{depth}/s{seed}/large'
    job=next(j for j in json.loads((OUT/'manifest.json').read_text())['jobs'] if j['name']==name)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),COT_N64_EVAL_OUTPUT=str(OUT),
             CUBLAS_WORKSPACE_CONFIG=':4096:8',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
             PYTHONPATH=str(ROOT/'src'),NUMPY_MADVISE_HUGEPAGE='0')
    host = {'__COT_PRIVATE_TEXT_00000__':0,'__COT_PRIVATE_TEXT_00001__':1}[os.uname().nodename]
    cache=ROOT/'outputs/dfs_node_backtrack_20261127'/f'evaluation_cache_{host}'
    env.update(TRITON_CACHE_DIR=str(cache/'triton'),TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),
               TORCHINDUCTOR_COMPILE_THREADS='1')
    log=OUT/(name.replace('/','_')+'.log')
    with log.open('a') as f:
        for step in [300000,60000]:
            args=[sys.executable,str(Path(__file__).resolve()),'worker',name,str(step)]
            subprocess.run(args,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        folder=OUT/'evaluations'/name/'step_00300000'
        if proto==PROTOS[0] and not (folder/'forced_source.json').exists():
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'oracle',name,job['config'],str(folder)],
                           env=env,stdout=f,stderr=subprocess.STDOUT,check=True)

if __name__=='__main__':
    action=sys.argv[1]
    if action=='prepare':
        prepare_panel()
    elif action=='queue':
        depth=int(sys.argv[2])
        with ThreadPoolExecutor(8) as pool:
            todo=[pool.submit(run_card,j*4+s,proto,depth,s) for j,proto in enumerate(PROTOS) for s in range(4)]
            for t in todo:t.result()
    elif action=='worker':
        import torch
        import evaluate
        torch.use_deterministic_algorithms(True)
        name,step=sys.argv[2:]
        sys.argv=['evaluate','--job',name,'--step',step,'--gpu','0','--panel','hard_n120']
        evaluate.main()
    elif action=='oracle':
        import torch
        torch.use_deterministic_algorithms(True)
        oracle(sys.argv[2],sys.argv[3],Path(sys.argv[4]))
