"""Short single-hop SFT warm start using the navigation model and DFS action space."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from .one_edge import Bank, Tokenizer, TransformerLM, atomic_json, next_logp, rename_prompt


class Graphs:
    def __init__(self, path, tok):
        manifest = json.loads((path.parent/'manifest.json').read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['splits'][path.name]['sha']
        with np.load(path) as f:
            self.names = f['nodes'].astype(np.int64) + tok.node_lo
            self.edges = f['edges'].astype(np.int64)
        adj = np.zeros((len(self.names), 16, 16), dtype=bool)
        adj[np.arange(len(adj))[:, None], self.edges[:, 0], self.edges[:, 1]] = True
        self.adj = adj
        # eligible[k] can begin a path of k edges and still have an outgoing edge.
        self.eligible = [adj.any(2)]
        for _ in range(3):
            self.eligible.append((adj & self.eligible[-1][:, None, :]).any(2))
        self.pools = [np.flatnonzero(mask.any(1)) for mask in self.eligible]
        self.tok = tok

    def batch(self, ids, hops, rng, rename):
        # Random priorities give a uniform choice from each row's valid set.
        def choose(mask):
            assert mask.any(1).all()
            return np.where(mask, rng.random(mask.shape), -1.).argmax(1)

        names = self.names[ids]
        if rename:
            names = np.take_along_axis(names, rng.random(names.shape).argsort(1), 1)
        row = np.arange(len(ids))
        path = [choose(self.eligible[hops][ids])]
        for left in reversed(range(hops)):
            path.append(choose(self.adj[ids, path[-1]] & self.eligible[left][ids]))
        goals = np.ones(names.shape, dtype=bool)
        for node in path:
            goals[row, node] = False
        target = choose(goals)
        edges = self.edges[ids]
        x = np.empty((len(ids), 3*edges.shape[2]+5+hops), dtype=np.int64)
        prefix = x[:, :3*edges.shape[2]].reshape(len(ids), -1, 3)
        prefix[:, :, 0] = self.tok.id('<EDGE>')
        prefix[:, :, 1] = names[row[:, None], edges[:, 0]]
        prefix[:, :, 2] = names[row[:, None], edges[:, 1]]
        tail = x[:, 3*edges.shape[2]:]
        tail[:, 0], tail[:, 1], tail[:, 2], tail[:, 3] = (
            self.tok.id('<QUERY>'), names[row, path[0]], names[row, target], self.tok.id('|'))
        tail[:, 4:] = np.stack([names[row, node] for node in path], axis=1)
        order = names.argsort(1)
        options = np.take_along_axis(names, order, 1)
        legal = np.take_along_axis(self.adj[ids, path[-1]], order, 1)
        return tuple(torch.as_tensor(a, device='cuda') for a in (x, options, legal))


def action_logp(model, x, nodes, tok):
    decisions = nodes.new_tensor([tok.yes, tok.no]).expand(len(x), -1)
    return next_logp(model, x, torch.cat([nodes, decisions], dim=1))


def loss(model, batch, tok):
    x, nodes, legal = batch
    lp = action_logp(model, x, nodes, tok)[:, :16]
    return (-(lp*legal).sum(1)/legal.sum(1)).mean()


def make_eval(data, split, tok, seed):
    file = data/f'n16_{split}.npz'
    bank = Bank(file, tok, 'cuda', seed)
    graphs = Graphs(file, tok)
    rng = np.random.default_rng(seed+17)
    # Match the existing four fixed, per-graph cyclic relabelings.
    rename_rng = np.random.default_rng(191)
    renamed = []
    for _ in range(4):
        order = rename_rng.random(graphs.names.shape).argsort(1)
        perm = np.empty_like(order)
        np.put_along_axis(perm, order, np.roll(order, 1, axis=1), axis=1)
        p = torch.as_tensor(perm, device='cuda').repeat_interleave(8, 0)
        x = rename_prompt(bank.prompt, bank.opts, p, len(tok))
        renamed.append((x, bank.opts, torch.empty_like(bank.legal).scatter_(1, p, bank.legal)))
    mid = []
    for hops in range(1, 4):
        ids = np.repeat(graphs.pools[hops], 8)
        mid.append(graphs.batch(ids, hops, rng, False))
    alt = bank.prompt.clone()
    alt[:, -4] = alt[:, -1] = bank.alt_token
    return (bank.prompt, bank.opts, bank.legal), (alt, bank.opts, bank.alt_legal), bank.alt_valid, renamed, mid


@torch.no_grad()
def evaluate(model, panel, tok):
    base, alt, valid, renamed, mid = panel
    def hits(batch, ce=None):
        x, nodes, legal = batch
        lp = torch.cat([action_logp(model, x[i:i+64], nodes[i:i+64], tok)
                        for i in range(0, len(x), 64)])
        if ce is not None:
            ce.append(-(lp[:, :16].double()*legal).sum(1)/legal.sum(1))
        picks = lp.argmax(1)
        return (picks < 16) & legal.gather(1, picks.clamp_max(15)[:, None])[:, 0]
    def count(hit):
        return dict(hits=int(hit.sum()), n=hit.numel(), rate=float(hit.double().mean()))
    start_ce, mid_ce = [], []
    orig = hits(base, start_ce)
    middle = [hits(batch, mid_ce) for batch in mid]
    ce = .5*(torch.cat(start_ce).mean()+torch.cat(mid_ce).mean())
    return dict(loss=float(ce), start=count(orig), renamed_both=count(torch.cat([orig & hits(b) for b in renamed])),
                source_both=count((orig & hits(alt))[valid]), midway=count(torch.cat(middle)),
                midway_by_hops=[count(h) for h in middle])


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    tok = Tokenizer(256, enable_stop=True)
    torch.manual_seed(0)
    model = TransformerLM(len(tok), args.depth, 1, 128, 512, 4096, dropout=0).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.)
    rng = np.random.default_rng(20261129)
    train = Graphs(args.data/'n16_train.npz', tok)
    val = make_eval(args.data, 'val', tok, 20261201)
    config = dict(depth=args.depth, seed=0, batch=64, max_updates=args.max_updates, eval_interval=250,
                  stop_threshold=.9, lr=3e-4, warmup=100, weight_decay=0., actions=18,
                  dataset=hashlib.sha256((args.data/'manifest.json').read_bytes()).hexdigest(),
                  git=subprocess.check_output(['git','-C',str(Path(__file__).resolve().parents[5]),'rev-parse','HEAD'], text=True).strip())
    replay_step = 0
    if args.extend_from:
        source = torch.load(args.extend_from, map_location='cpu', weights_only=False)
        replay_step = source['updates']
        assert 0 < replay_step < args.max_updates and replay_step % config['eval_interval'] == 0
        for key in ('depth','dataset','seed','batch','lr','warmup','weight_decay','actions'):
            assert source['config'][key] == config[key], key
        config['replayed_from'] = str(args.extend_from)
        config['source_sha256'] = hashlib.sha256(args.extend_from.read_bytes()).hexdigest()
    atomic_json(args.out/'config.json', config)
    best_score = -1
    window_loss = torch.zeros((), device='cuda', dtype=torch.float64)
    window_steps = 0
    for step in range(config['max_updates']+1):
        if step:
            opt.zero_grad(set_to_none=True)
            hops = int(rng.integers(1, 4))
            for length in (0, hops):
                ids = rng.choice(train.pools[length], 32, replace=False)
                part = .5*loss(model, train.batch(ids, length, rng, True), tok)
                part.backward()
                window_loss += part.detach()
            window_steps += 1
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.param_groups[0]['lr'] = 3e-4*min(1., step/100)
            opt.step()
        if step == replay_step and args.extend_from:
            for key, value in model.state_dict().items():
                if not torch.equal(value.cpu(), source['model'][key]):
                    raise RuntimeError(f'Replayed weight differs at {key}')
            del source
            print('Verified replay at', step, flush=True)
        if step%config['eval_interval'] == 0 or step == args.max_updates:
            train_ce = float(window_loss/window_steps) if window_steps else None
            window_loss.zero_()
            window_steps = 0
            if step < replay_step:
                continue
            metrics = evaluate(model, val, tok)
            metrics['train_window_loss'] = train_ce
            score = min(metrics[k]['rate'] for k in ('renamed_both','source_both','midway'))
            atomic_json(args.out/f'val_{step}.json', metrics)
            print(step, {k: round(metrics[k]['rate'], 4) for k in ('renamed_both','source_both','midway')}, flush=True)
            if score > best_score:
                best_score, best_step = score, step
                tmp = args.out/'writing.pt'
                torch.save(dict(model=model.state_dict(), updates=step, config=config), tmp)
                tmp.replace(args.out/'best.pt')
            if args.extend_from and (step == replay_step or step%5000 == 0 or step == args.max_updates):
                tmp = args.out/'milestone_writing.pt'
                torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), updates=step,
                                rng=rng.bit_generator.state, config=config), tmp)
                tmp.replace(args.out/f'milestone_{step}.pt')
            if not args.extend_from and score >= config['stop_threshold']:
                break
    if args.extend_from:
        final_test = evaluate(model, make_eval(args.data, 'test', tok, 20261202), tok)
        atomic_json(args.out/'final_test.json', final_test)
    model.load_state_dict(torch.load(args.out/'best.pt', map_location='cpu', weights_only=False)['model'])
    test = evaluate(model, make_eval(args.data, 'test', tok, 20261202), tok)
    atomic_json(args.out/'complete.json', dict(final_updates=step, best_updates=best_step,
                threshold_met=best_score>=config['stop_threshold'], test=test))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('outputs/n8_n16_one_edge/data'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--depth', type=int, choices=[6,12], required=True)
    parser.add_argument('--max-updates', type=int, default=2000)
    parser.add_argument('--extend-from', type=Path)
    main(parser.parse_args())
