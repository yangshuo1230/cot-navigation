"""Compare original and substituted source predictions at the paired endpoints."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import torch

from .pilot import ContextStore, Tokenizer, TransformerLM, query


@torch.no_grad()
def substitutions(model, queries):
    original = changed = new_correct = both = pairs = 0
    for start in range(0, len(queries), 8):
        batch = queries[start:start+8]
        prompts, options, targets = [], [], []
        for q in batch:
            assert q.prompt[-3:-1] == [q.src, q.dst]
            sources = [q.src] + [n for n in q.actions[:-2] if n not in (q.src, q.dst)]
            assert len(sources) == 15
            for source in sources:
                row = q.prompt.copy()
                row[-3] = source
                prompts.append(row)
                options.append(q.actions)
            targets.append(sources)
        device = model.embed.weight.device
        opts = torch.tensor(options, device=device)
        logits = model(torch.tensor(prompts, device=device))[:, -1].float().gather(1, opts)
        chosen = opts.gather(1, logits.argmax(1, keepdim=True)).reshape(len(batch), 15).cpu()
        correct = chosen == torch.tensor(targets)
        original += int(correct[:, 0].sum())
        new_correct += int(correct[:, 1:].sum())
        both += int((correct[:, :1] & correct[:, 1:]).sum())
        changed += int((chosen[:, :1] != chosen[:, 1:]).sum())
        pairs += len(batch)*14
    return dict(n=len(queries), original_correct=original, pairs=pairs, output_changed=changed,
                substituted_correct=new_correct, both_correct=both,
                originally_correct_pairs=original*14)


def trace_stats(path, src, cfg):
    digest = hashlib.sha256()
    windows = []
    copies = window_count = updates = batches = 0
    with gzip.open(path,'rt') as stream:
        for line in stream:
            step, records = json.loads(line)
            batches += 1
            assert step == batches and len(records)==64
            digest.update(json.dumps([r[0] for r in records]).encode())
            for idx, actions, prefix, error, reward, adv in records:
                ok = src[idx] == actions[0]
                assert bool(prefix) == ok
                if cfg['arm']=='copy':
                    assert len(actions)==1 and reward==float(ok)
                else:
                    alpha = cfg.get('alpha',0.2)
                    assert reward == (alpha*prefix/16 if error else 1.)
                window_count += int(ok)
            updates += int(any(r[5] != 0 for r in records))
            if step%200==0:
                copies += window_count
                windows.append(window_count)
                window_count = 0
    assert batches==2000 and len(windows)==10
    return dict(train_query_hash=digest.hexdigest(), train_copies=copies, train_samples=64*batches,
                train_copy_windows=windows, optimizer_updates=updates)


def main():
    parser = argparse.ArgumentParser()
    for opt in ('data','baseline','new'):
        parser.add_argument('--'+opt, required=True, type=Path)
    args = parser.parse_args()
    store = ContextStore(args.data)
    tok = Tokenizer(256, enable_stop=True)
    qs = [query(store,i,tok) for i in store.indices('val')]
    src = [tok.node_id(int(row[s])) for row,s in zip(store.arrays['node_token'],store.arrays['s_topo'])]
    report = {}
    for depth in (6,12):
        for name, run in [('alpha02',args.baseline/f'L{depth}_B'),
                          ('alpha08',args.new/f'L{depth}_alpha08'), ('copy',args.new/f'L{depth}_copy')]:
            cfg = json.loads((run/'config.json').read_text())
            assert cfg['depth']==depth and (run/'COMPLETE').read_text()=='2000'
            logs=[json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
            vals=[row for row in logs if 'val' in row]
            assert [row['step'] for row in vals]==list(range(0,2001,200))
            model = TransformerLM(len(tok),depth,1,128,512,4096,dropout=0).cuda().eval()
            ckpt = torch.load(run/'latest.pt',map_location='cpu',weights_only=True)
            assert ckpt['step']==2000
            model.load_state_dict(ckpt['model'])
            result = substitutions(model,qs)
            assert result['original_correct']==vals[-1]['val']['overall']['start_correct']
            result.update(trace_stats(run/'rollouts.jsonl.gz',src,cfg))
            assert result['optimizer_updates']==next(r['optimizer_updates'] for r in reversed(logs) if 'optimizer_updates' in r)
            result.update(config=cfg, validation=vals)
            report[f'L{depth}_{name}']=result
            print(depth,name,result['original_correct'],result['output_changed'],result['both_correct'],flush=True)
        arms=[report[f'L{depth}_{name}'] for name in ('alpha02','alpha08','copy')]
        assert len({r['config']['initial_weights'] for r in arms})==1
        assert len({r['validation'][0]['val']['overall']['start_correct'] for r in arms})==1
    assert len({r['train_query_hash'] for r in report.values()})==1
    assert len({r['config']['fingerprint'] for r in report.values()})==1
    (args.new/'comparison.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
