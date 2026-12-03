"""Observe the first two native optimizer passes after the explicit GRPO 20k boundary."""
import argparse
from contextlib import chdir
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch
from compare_training import digest

class CompletedBatch(Exception):
    pass

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['legacy','candidate']);p.add_argument('legacy',type=Path)
    p.add_argument('rl',type=Path);p.add_argument('result',type=Path)
    a=p.parse_args()
    old=a.legacy.resolve();rl=a.rl.resolve();target=a.result.resolve()
    legacy=a.mode=='legacy'
    if legacy: import frontier_outcome_grpo as module
    else: from cot_navigation.rl.reachability import frontier_grpo as module
    assert torch.cuda.device_count()==1
    torch.use_deterministic_algorithms(True)
    arm='L6_explicit'
    ck_rel=Path('outputs/frontier_outcome_grpo_50k')/arm/'grpo_20000.pt'
    parent=Path('outputs/n16_paired_frontier_sft_40k')/arm/'milestone_40000.pt'
    sizes={16:old/'data/n64_short_v1/hard_n16_large',32:rl/'outputs/frontier_size_sampling_8k/hard_n32',64:rl/'outputs/frontier_n64_goal/hard_n64'}
    result=dict(resume_sha256=hashlib.sha256((rl/ck_rel).read_bytes()).hexdigest(),batches=[],updates=[])
    with tempfile.TemporaryDirectory() as tmp,chdir(tmp):
        out=ck_rel.parent
        out.mkdir(parents=True)
        ck_rel.symlink_to(rl/ck_rel)
        config_path=out/'config.json'
        original=(rl/config_path).read_bytes()
        config_path.write_bytes(original)
        parent.parent.mkdir(parents=True)
        parent.symlink_to(rl/parent)
        if legacy: module.POOLS=sizes
        stock_roll=module.rollout
        def watch_roll(dec,qs,greedy=False):
            seq,old_lp=stock_roll(dec,qs,greedy)
            if not greedy:
                result['batches'].append(dict(sizes=[len(q.adj) for q in qs[::8]],query_ids=[q.index for q in qs[::8]],
                    prompts=digest([q.prompt for q in qs]),actions=digest([q.actions for q in qs]),tokens=digest(seq),
                    logprobs=digest([old_lp[i,:len(s)] for i,s in enumerate(seq)]),
                    rewards=digest([module.score(q,s,dec.tok,True) for q,s in zip(qs,seq,strict=True)])))
                assert len(result['batches'])<=8
            return seq,old_lp
        module.rollout=watch_roll
        stock_update=module.train_pass
        def watch_update(model,opt,prompts,seq,old_lp,adv,tok,actions,entropy_beta):
            entropy=stock_update(model,opt,prompts,seq,old_lp,adv,tok,actions,entropy_beta)
            result['updates'].append(dict(advantages=digest(adv),model=digest(model.state_dict()),optimizer=digest(opt.state_dict())))
            if len(result['updates'])==2:raise CompletedBatch()
            return entropy
        module.train_pass=watch_update
        try:
            if legacy: module.main(6,'explicit')
            else:
                from cot_navigation.cli import main as cli
                argv=['rl','frontier-grpo','6','explicit','--checkpoint',str(parent),'--out',str(out)]
                for n,path in sizes.items(): argv.extend([f'--data-{n}',str(path)])
                cli(argv)
        except CompletedBatch: pass
        assert len(result['updates'])==2 and len(set(result['batches'][-1]['sizes']))>1
        panels={}
        for n in sizes:
            fn=f'val_n{n}_20000.json'
            current=json.loads((out/fn).read_text());history=json.loads((rl/out/fn).read_text())
            assert [r['index'] for r in current['rows']]==[r['index'] for r in history['rows']]
            panels[n]=dict(rows=len(current['rows']),sha=digest(current),historical_row_mismatches=sum(x!=y for x,y in zip(current['rows'],history['rows'],strict=True)))
        assert config_path.read_bytes()==original
        result['preserved_original_config']=True
        result['panels']=panels
    target.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    main()
