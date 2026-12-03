"""Continue paired frontier SFT on the same size curriculum and panels as GRPO."""
import argparse
import copy
import hashlib
import json
import random
import fcntl
from pathlib import Path

import numpy as np
import torch

from cot_navigation.data.reachability.frontier import Sampler
from cot_navigation.rl.reachability.frontier_grpo import Decoder, SEED, atomic, evaluate_policy
from cot_navigation.tools.envcheck import _source_fingerprint
from .frontier import ContextStore, Tokenizer, TransformerLM, demonstration, teacher_loss


def same_run(record, expected):
    # SHA-256 binds the parent weights even if the experiment folder moved.
    provenance = {'parent', 'git', 'source_sha256'}
    return (isinstance(record.get('parent'), str)
            and {k: v for k, v in record.items() if k not in provenance}
            == {k: v for k, v in expected.items() if k not in provenance})


def train(depth, protocol, reference, parent, pools, out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _train(depth, protocol, reference, parent, pools, out)


def _train(depth, protocol, reference, parent, pools, out):
    reference = json.loads(reference.read_text())
    if (reference['depth'], reference['protocol']) != (depth, protocol):
        raise ValueError('Reference depth or protocol differs')
    stores = {n: ContextStore(path) for n, path in pools.items()}
    if reference['pools'] != {str(n): s.fingerprint for n, s in stores.items()}:
        raise ValueError('Reference data pool fingerprints differ')
    if hashlib.sha256(parent.read_bytes()).hexdigest() != reference['sha256']:
        raise ValueError('Parent checkpoint SHA-256 differs')
    curriculum = reference['curriculum']
    tok = Tokenizer(256, enable_stop=True)
    samplers = {n: Sampler(store, 'train', tok, SEED, True) for n, store in stores.items()}
    explicit = protocol == 'explicit'
    torch.manual_seed(0)
    torch.set_num_threads(2)
    model = TransformerLM(len(tok), depth, 1, 128, 512, 4096, dropout=0).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.)
    cfg = dict(parent=str(parent), sha256=reference['sha256'], depth=depth, protocol=protocol,
               curriculum=curriculum, pools=reference['pools'], seed=SEED, initial_updates=40000,
               additional_updates=50000, batch=64, lr=3e-4, source_sha256=_source_fingerprint(Path(__file__).resolve().parents[4]))
    path = out/'config.json'
    if path.exists():
        previous = json.loads(path.read_text())
        if not same_run(previous, cfg):
            raise ValueError('Curriculum resume configuration differs')
    saved = sorted(out.glob('milestone_*.pt'))
    ck = torch.load(saved[-1] if saved else parent, map_location='cpu', weights_only=False)
    start = ck['updates'] - 40000
    if not (0 <= start <= 50000) or (not saved and start != 0):
        raise ValueError('Unexpected curriculum checkpoint step')
    if saved:
        if saved[-1].name != f"milestone_{ck['updates']:06}.pt" or not same_run(ck['config'], cfg):
            raise ValueError('Curriculum milestone identity differs')
    elif (ck['config']['protocol'], ck['config']['depth'], ck['config']['data']) != (protocol, depth, stores[16].fingerprint):
        raise ValueError('Paired SFT parent identity differs')
    model.load_state_dict(ck['model'])
    opt.load_state_dict(ck['optimizer'])
    del ck
    if not path.exists():
        atomic(path, lambda p: p.write_text(json.dumps(cfg, indent=2)))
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


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('depth', type=int, choices=(6, 12))
    parser.add_argument('protocol', choices=('implicit', 'explicit'))
    parser.add_argument('--reference', type=Path, required=True, help='Matching Frontier GRPO config.json')
    parser.add_argument('--checkpoint', type=Path, required=True, help='Paired SFT 40k parent')
    parser.add_argument('--out', type=Path, required=True)
    for size in (16, 32, 64):
        parser.add_argument(f'--data-{size}', type=Path, required=True)
    args = parser.parse_args(argv)
    pools = {size: getattr(args, f'data_{size}') for size in (16, 32, 64)}
    train(args.depth, args.protocol, args.reference, args.checkpoint.resolve(), pools, args.out)
