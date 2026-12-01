"""Continue paired frontier SFT on the same size curriculum and panels as GRPO."""
import argparse
import copy
import hashlib
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

from dfs_warm_rl import Sampler
from frontier_outcome_grpo import Decoder, POOLS, SEED, atomic, evaluate_policy
from frontier_pair_sft import ContextStore, Tokenizer, TransformerLM, demonstration, teacher_loss


def main(depth, protocol):
    arm = f'L{depth}_{protocol}'
    root = Path('outputs')
    reference = json.loads((root/'frontier_outcome_grpo_50k'/arm/'config.json').read_text())
    parent = Path(reference['parent'])
    stores = {n: ContextStore(path) for n, path in POOLS.items()}
    assert reference['pools'] == {str(n): s.fingerprint for n, s in stores.items()}
    assert hashlib.sha256(parent.read_bytes()).hexdigest() == reference['sha256']
    curriculum = reference['curriculum']
    tok = Tokenizer(256, enable_stop=True)
    samplers = {n: Sampler(store, 'train', tok, SEED, True) for n, store in stores.items()}
    explicit = protocol == 'explicit'
    torch.manual_seed(0)
    torch.set_num_threads(2)
    model = TransformerLM(len(tok), depth, 1, 128, 512, 4096, dropout=0).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.)
    out = root/'frontier_curriculum_sft_50k'/arm
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(parent=str(parent), sha256=reference['sha256'], depth=depth, protocol=protocol,
               curriculum=curriculum, pools=reference['pools'], seed=SEED, initial_updates=40000,
               additional_updates=50000, batch=64, lr=3e-4, git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    path = out/'config.json'
    if path.exists():
        assert json.loads(path.read_text()) == cfg
    else:
        atomic(path, lambda p: p.write_text(json.dumps(cfg, indent=2)))
    saved = sorted(out.glob('milestone_*.pt'))
    ck = torch.load(saved[-1] if saved else parent, map_location='cpu', weights_only=False)
    start = ck['updates'] - 40000
    assert 0 <= start <= 50000 and (saved or start == 0)
    model.load_state_dict(ck['model'])
    opt.load_state_dict(ck['optimizer'])
    del ck
    policy = copy.deepcopy(model).to(torch.bfloat16).eval()
    decoder = Decoder(policy, tok)

    def evaluate(step, split):
        with torch.no_grad():
            for dst, src in zip(policy.parameters(), model.parameters(), strict=True):
                dst.copy_(src)
        evaluate_policy(out, step, split, stores, tok, decoder, explicit)

    evaluate(start, 'val')
    loss_sum = token_sum = 0
    for step in range(start+1, 50001):
        mix = next(stage[1:] for stage in curriculum if step <= stage[0])
        sizes = np.random.default_rng([SEED,step]).choice([16,32,64],64,p=mix)
        for n in set(sizes):
            samplers[n].rng = np.random.default_rng([SEED,40000+step,int(n)])
        rng, nav_rng = random.Random(2*(40000+step)), random.Random(2*(40000+step)+1)
        groups = {}
        total = 0
        for j,n in enumerate(sizes):
            q = samplers[n].question(j%2)
            h = demonstration(q,tok,rng,nav_rng,explicit)
            total += len(h)
            groups.setdefault(n,[]).append((q,h))
        opt.zero_grad(set_to_none=True)
        for group in groups.values():
            for off in range(0,len(group),32):
                qs, hs = zip(*group[off:off+32])
                loss,_ = teacher_loss(model,qs,hs,tok)
                (loss/total).backward()
                loss_sum += loss.detach().item()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        token_sum += total
        if step == start+1 or step%100 == 0:
            print('additional_updates',step,'total_updates',40000+step,'token_ce',loss_sum/token_sum,flush=True)
            loss_sum = token_sum = 0
        if step%5000 == 0:
            atomic(out/f'milestone_{40000+step:06}.pt',lambda p:torch.save(dict(
                model=model.state_dict(),optimizer=opt.state_dict(),updates=40000+step,config=cfg),p))
        if step%1000 == 0:
            evaluate(step,'val')
    evaluate(50000,'test')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('depth',type=int,choices=(6,12))
    parser.add_argument('protocol',choices=('implicit','explicit'))
    args = parser.parse_args()
    main(args.depth,args.protocol)
