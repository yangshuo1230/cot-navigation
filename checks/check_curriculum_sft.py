"""Bounded replay of production curriculum checkpoints, including both size transitions."""
import argparse
from contextlib import chdir
import hashlib
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import torch
from compare_training import digest


class EndUpdate(Exception):
    pass


def replay(args, protocol, total_step):
    legacy=args.mode=='legacy'
    if legacy: import frontier_curriculum_sft as module
    else: from cot_navigation.sft.reachability import frontier_curriculum as module
    arm=f'L{args.depth}_{protocol}'
    parent=Path('outputs/n16_paired_frontier_sft_40k')/arm/'milestone_40000.pt'
    out=Path('outputs/frontier_curriculum_sft_50k')/arm
    ref=Path('outputs/frontier_outcome_grpo_50k')/arm/'config.json'
    pools={16:args.old/'data/n64_short_v1/hard_n16_large',32:args.rl/'outputs/frontier_size_sampling_8k/hard_n32',64:args.rl/'outputs/frontier_n64_goal/hard_n64'}
    groups=[]; models=[]; losses=[]
    loss_fn=module.teacher_loss
    def observe(model,questions,traces,tok):
        models[:]=[model]
        groups.append(dict(nodes=len(questions[0].adj),ids=[q.index for q in questions],labels=[q.label for q in questions],
                           actions=digest([q.actions for q in questions]),prompts=digest([q.prompt for q in questions]),targets=digest(traces)))
        loss,count=loss_fn(model,questions,traces,tok)
        losses.append([loss.item(),count])
        return loss,count
    def after_update(opt,unused_args,unused_kwargs):
        assert len(groups)>0 and sum(len(g['ids']) for g in groups)==64
        torch.save((models[0].state_dict(),opt.state_dict()),args.tensors/f'{args.mode}_{protocol}_{total_step}.pt')
        raise EndUpdate
    with tempfile.TemporaryDirectory() as tmp,chdir(tmp):
        parent.parent.mkdir(parents=True);parent.symlink_to(args.rl/parent)
        ref.parent.mkdir(parents=True);ref.symlink_to(args.rl/ref)
        out.mkdir(parents=True)
        input_ck=parent
        if total_step>40000:
            input_ck=out/f'milestone_{total_step:06}.pt';input_ck.symlink_to(args.rl/input_ck)
            cfg=out/'config.json';cfg.write_bytes((args.rl/cfg).read_bytes())
        if legacy: module.POOLS=pools
        from torch.optim.optimizer import register_optimizer_step_post_hook
        handle=register_optimizer_step_post_hook(after_update)
        try:
            with patch.object(module,'teacher_loss',observe):
                if legacy:module.main(args.depth,protocol)
                else:
                    from cot_navigation.cli import main
                    argv=['sft','frontier-curriculum',str(args.depth),protocol,'--reference',str(ref),'--checkpoint',str(parent),'--out',str(out)]
                    for n,p in pools.items():argv.extend([f'--data-{n}',str(p)])
                    main(argv)
        except EndUpdate:
            assert total_step<90000
        finally:handle.remove()
        if total_step>40000:assert cfg.read_bytes()==(args.rl/cfg).read_bytes()
        panels={}
        for split in (['val','test'] if total_step==90000 else ['val']):
            for n in pools:
                f=out/f'{split}_n{n}_{total_step-40000:05}.json'
                observed=json.loads(f.read_text());arch=json.loads((args.rl/f).read_text())
                assert observed==arch, (str(f),'history differs')
                panels[f.name]=dict(n=observed['n'],digest=digest(observed))
        return dict(source_checkpoint_sha256=hashlib.sha256(input_ck.read_bytes()).hexdigest(),groups=groups,losses=losses,panels=panels)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['legacy','candidate']);p.add_argument('old',type=Path);p.add_argument('rl',type=Path)
    p.add_argument('tensors',type=Path);p.add_argument('result',type=Path)
    p.add_argument('--depth', type=int, choices=(6,12), default=6)
    a=p.parse_args()
    assert torch.cuda.device_count()==1
    cases=[(protocol,n) for protocol in ('explicit','implicit') for n in (40000,50000,60000,90000)]
    result={}
    for protocol,n in cases:
        key=f'{protocol}_{n}'
        result[key]=replay(a,protocol,n)
        a.result.write_text(json.dumps(result,indent=2)+'\n')
        print(a.mode,key,'passed',flush=True)
