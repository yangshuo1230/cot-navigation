"""Compare native Frontier continuation and a DFS GRPO sampled update on an idle GPU."""
import argparse
from contextlib import chdir
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import tempfile
import subprocess
import sys

import numpy as np
import torch
from compare_training import digest

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def frontier(a, result):
    legacy = a.mode == 'legacy'
    arm = a.rl/'outputs/n16_paired_frontier_sft_40k/L6_explicit'
    parent = arm/'milestone_40000.pt'
    data = a.legacy/'data/n64_short_v1/hard_n16_large'
    with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
        root = Path(tmp)
        work = root/'work'
        work.mkdir()
        with chdir(work):
            if legacy:
                # The production script resolves its read-only data and output relative to cwd.
                (root/'cot-navigation-unified').symlink_to(a.legacy, target_is_directory=True)
                os.environ['GIT_DIR'] = subprocess.check_output(['git','-C',str(a.rl),'rev-parse','--absolute-git-dir'],text=True).strip()
                from frontier_pair_sft import main
                main(6,'explicit',parent,40001)
                out = work/'outputs/n16_paired_frontier_sft_40k/L6_explicit'
            else:
                from cot_navigation.cli import main
                out = work/'run'
                main(['sft','frontier','6','explicit','--data',str(data),'--out',str(out),'--resume',str(parent),'--end','40001'])
        ck = torch.load(out/'milestone_40001.pt',map_location='cpu',weights_only=False)
        prior = torch.load(parent,map_location='cpu',weights_only=False)
        assert ck['updates']==40001 and digest(ck['model'])!=digest(prior['model'])
        for state in ck['optimizer']['state'].values():
            assert int(state['step'])==40001
        metrics = json.loads((out/'final_test.json').read_text())
        assert metrics['queries']==1024
        if os.environ.get('PARITY_TENSOR_DIR'):
            torch.save((ck['model'],ck['optimizer']),Path(os.environ['PARITY_TENSOR_DIR'])/'frontier.pt')
        cfg = ck['config'].copy()
        cfg.pop('git' if legacy else 'source_sha256')
        result['frontier'] = dict(parent_sha256=sha(parent),step=ck['updates'],config=cfg,
            model=digest(ck['model']),optimizer=digest(ck['optimizer']),final_test=metrics)

def dfs(a, result, *, run=None, step=50000):
    mod = importlib.import_module('dfs_outcome_grpo' if a.mode=='legacy' else 'cot_navigation.rl.reachability.dfs_grpo')
    run = run or a.rl/'outputs/dfs_joint_grpo_50k/dfs_nodes_L6'
    parent_cfg=json.loads((run/'config.json').read_text())
    cfg=mod.load_config([Path(parent_cfg['parent']).parents[1]/'resolved_config.yaml'])
    store=mod.ContextStore(a.legacy/'data/n64_short_v1/hard_n64_large')
    assert store.fingerprint==parent_cfg['dataset']
    tok=mod.Tokenizer.from_config(cfg)
    protocol=parent_cfg['protocol']
    beta=parent_cfg.get('entropy_beta',0.)
    ck=run/f'grpo_{step:05d}.pt'
    state=torch.load(ck,map_location='cpu',weights_only=False)
    model=mod.build_model(cfg.model,len(tok),tok.pad).cuda().eval()
    model.load_state_dict(state['model'])
    opt=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=0.)
    opt.load_state_dict(state['optimizer'])
    policy=copy.deepcopy(model).to(torch.bfloat16).eval()
    decoder=mod.Decoder(policy,tok)
    ids=store.indices('test')
    archive=run/f'test_{step:05d}.json'
    past=json.loads(archive.read_text())
    rows=[]; traces=[]
    for start in range(0,len(ids),mod.BATCH):
        sub=ids[start:start+mod.BATCH]
        qs=[mod.question(store,i,tok) for i in sub]
        seq,_=decoder.generate(qs,True)
        for i,q,s in zip(sub,qs,seq,strict=True):
            joint,ans,valid=mod.verdict(q,s,protocol,tok)
            rows.append(dict(index=int(i),label=q[1],joint=joint,answer=ans,valid=valid,length=len(s)))
        traces.extend(seq)
    assert len(rows)==1024 and past['step']==state['step']==step
    mismatches=[r['index'] for r,h in zip(rows,past['rows'],strict=True) if r!=h]
    train=store.indices('train')
    pools=[train[store.arrays['label'][train]==y] for y in (0,1)]
    batches=[]
    for batch in range(state['batch']+1,state['batch']+9):
        rng=np.random.default_rng([mod.SEED,batch]);torch.manual_seed(mod.SEED+batch)
        ids=np.concatenate([rng.choice(pool,mod.QUERIES//2,replace=False) for pool in pools])
        qs=[mod.question(store,i,tok) for i in ids for _ in range(mod.GROUP)]
        seq,old=decoder.generate(qs)
        verdicts=[mod.verdict(q,s,protocol,tok) for q,s in zip(qs,seq,strict=True)]
        rewards=np.array(verdicts)[:,0].astype(float).reshape(mod.QUERIES,mod.GROUP)
        std=rewards.std(1,keepdims=True)
        record=dict(batch=batch,ids=ids.tolist(),outcomes=digest(verdicts),sampled_tokens=digest(seq),
                    sampled_logprobs=digest([old[i,:len(s)].cpu() for i,s in enumerate(seq)]),
                    mixed_groups=int((std>0).sum()))
        batches.append(record)
        if record['mixed_groups']:
            adv=((rewards-rewards.mean(1,keepdims=True))/(std+1e-6)).flatten()
            record['advantages']=digest(adv)
            record['updates']=[]
            for _ in range(2):
                entropy=mod.train_pass(model,opt,qs,seq,old,adv,tok,entropy_beta=beta)
                if beta:
                    assert np.isfinite(entropy) and entropy>0
                    record.setdefault('entropy',[]).append(entropy)
                if os.environ.get('PARITY_TENSOR_DIR'):
                    torch.save((model.state_dict(),opt.state_dict()),Path(os.environ['PARITY_TENSOR_DIR'])/f'dfs{_+1}.pt')
                record['updates'].append(dict(model=digest(model.state_dict()),optimizer=digest(opt.state_dict())))
            assert record['updates'][0]['model'] != record['updates'][1]['model']
            break
    else: raise AssertionError('No mixed group in eight deterministic batches')
    result['dfs']=dict(checkpoint=sha(ck),archive=sha(archive),data=store.fingerprint,n=len(rows),
                       test_rows=digest(rows),test_tokens=digest(traces),archive_mismatches=mismatches,
                       graph_buckets=sorted(decoder.graphs),batches=batches)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('legacy','candidate'))
    p.add_argument('legacy',type=Path);p.add_argument('rl',type=Path);p.add_argument('result',type=Path)
    a=p.parse_args()
    a.legacy=a.legacy.resolve();a.rl=a.rl.resolve();a.result=a.result.resolve()
    assert torch.cuda.device_count()==1
    import cot_navigation
    expected = (a.legacy if a.mode=='legacy' else Path(__file__).resolve().parents[1])/'src'
    assert Path(cot_navigation.__file__).resolve().is_relative_to(expected)
    if os.environ.get('PARITY_DETERMINISTIC')=='1':
        torch.use_deterministic_algorithms(True,warn_only=True)
    out={};torch.set_num_threads(2)
    frontier(a,out)
    a.result.write_text(json.dumps(out,indent=2)+'\n')
    if os.environ.get('PARITY_DETERMINISTIC')=='1':
        torch.use_deterministic_algorithms(True)
    dfs(a,out)
    a.result.write_text(json.dumps(out,indent=2)+'\n')
