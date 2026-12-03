"""Compare a frozen test panel in two independent interpreters on CPU."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys


def evaluate(args):
    import numpy as np
    import torch
    import cot_navigation
    from cot_navigation.config import load_config
    from cot_navigation.models.transformer import build_model
    from cot_navigation.protocols.clean_audit import audit_clean_trace
    from cot_navigation.protocols.render import context_prompt, render_task
    from cot_navigation.protocols.tokenizer import Tokenizer

    expected = Path(os.environ['PYTHONPATH']).resolve()
    assert Path(cot_navigation.__file__).resolve().is_relative_to(expected)
    base = 'cot_navigation.' + ('evaluation.' if args.worker == 'legacy' else 'evaluation.reachability.')
    generate = importlib.import_module(base + 'rollout').generate
    data = 'cot_navigation.' + ('data.' if args.worker == 'legacy' else 'data.reachability.')
    shards = importlib.import_module(data + 'shards')
    cfg = load_config([args.config])
    tok = Tokenizer.from_config(cfg)
    model = build_model(cfg.model, len(tok), tok.pad).cpu().eval()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'], strict=True)
    manifest_path = args.data / 'manifest.json'
    assert shards.is_complete(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    selected = None
    if args.panel_seed is not None:
        by_label = [[], []]
        for part in manifest['splits']['test']['shards']:
            path = args.data / 'test' / part['file']
            if shards.file_sha256(path) != part['checksum']:
                raise ValueError(f'Shard does not match manifest: {path.name}')
            with np.load(path, allow_pickle=False) as arrays:
                for identity, label in zip(arrays['sample_id'], arrays['label'], strict=True):
                    by_label[int(label)].append(int(identity))
        rng = np.random.default_rng(args.panel_seed)
        selected = {int(i) for ids in by_label
                    for i in rng.choice(sorted(ids), args.per_class, replace=False)}
        if len(selected) != 2 * args.per_class:
            raise ValueError('Duplicate sample identity in selected panel')
    rows = []
    counts = [0, 0]
    for part in manifest['splits']['test']['shards']:
        path = args.data / 'test' / part['file']
        assert shards.is_complete(path)
        with np.load(path, allow_pickle=False) as arr:
            ids = arr['sample_id']
            for i, label in enumerate(arr['label']):
                if selected is not None and int(ids[i]) not in selected:
                    continue
                label = int(label)
                if counts[label] >= args.per_class:
                    continue
                nodes = [tok.node_id(int(v)) for v in arr['node_token'][i]]
                edges = list(zip(arr['edge_src'][i].tolist(), arr['edge_dst'][i].tolist()))
                s, t = int(arr['s_topo'][i]), int(arr['t_topo'][i])
                adj = [[] for _ in nodes]
                for u, v in edges:
                    adj[u].append(v)
                prompt = context_prompt(tok, nodes, edges, s, t)
                ref = render_task(tok, cfg.protocol.name, label, prompt, adj, s, t, nodes)
                x = torch.tensor([prompt], dtype=torch.long)
                with torch.inference_mode():
                    logits, attention = model(x, return_attn=True)
                generated = generate(model, [prompt], cfg.protocol.name, tok,
                                     cot_margin=cfg.protocol.cot_margin, max_new_tokens=args.max_new_tokens)[0]
                graph = {nodes[u]: {nodes[v] for v in children} for u, children in enumerate(adj)}
                audit = audit_clean_trace(generated['trace_tokens'], label, cfg.protocol.name,
                                          graph, nodes[s], nodes[t], tok,
                                          budget_terminated=generated['generation_limit_reached'] or generated['cot_interrupted'])
                def digest(tensor):
                    return hashlib.sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()
                rows.append(dict(id=int(arr['sample_id'][i]), label=label, reference=ref.tokens,
                                 generated=generated['generated'], prediction=generated['pred'],
                                 first_error=audit['first'], limited=generated['generation_limit_reached'],
                                 logits=digest(logits[:, -1]), attention=[digest(a) for a in attention]))
                counts[label] += 1
                if min(counts) == args.per_class:
                    break
        if min(counts) == args.per_class:
            break
    if min(counts) != args.per_class:
        raise ValueError(f'Insufficient test support: {counts}')
    return dict(protocol=cfg.protocol.name, step=checkpoint['step'], rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('legacy-src', 'config', 'checkpoint', 'data'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--per-class', type=int, default=4)
    p.add_argument('--max-new-tokens', type=int, default=0, help='0 uses the production context budget')
    p.add_argument('--panel-seed', type=int, help='Sample without replacement across the full test split, separately by label')
    p.add_argument('--worker', choices=['legacy', 'candidate'], help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.per_class < 1:
        p.error('--per-class must be positive')
    if a.worker:
        print(json.dumps(evaluate(a)))
        return
    candidate = Path(__file__).resolve().parents[1] / 'src'
    results = []
    for mode, source in [('legacy', a.legacy_src), ('candidate', candidate)]:
        env = dict(os.environ, PYTHONPATH=str(source.resolve()), PYTHONDONTWRITEBYTECODE='1',
                   CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1', WANDB_MODE='disabled', GIT_OPTIONAL_LOCKS='0')
        output = subprocess.check_output([sys.executable, __file__, *sys.argv[1:],
                                          '--worker', mode], env=env, text=True)
        results.append(json.loads(output))
    old, new = results
    if old != new:
        for first, second in zip(old['rows'], new['rows']):
            if first != second:
                raise ValueError(f"Mismatch on {first['id']}: {[k for k in first if first[k] != second[k]]}")
        raise ValueError('Panel metadata or lengths differ')
    rows = new['rows']
    print(json.dumps(dict(protocol=new['protocol'], step=new['step'], per_label=a.per_class,
                          checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                          sample_ids=[r['id'] for r in rows],
                          generated_tokens=sum(len(r['generated']) for r in rows),
                          reached_limit=sum(r['limited'] for r in rows),
                          config_sha256=hashlib.sha256(a.config.read_bytes()).hexdigest(),
                          manifest_sha256=hashlib.sha256((a.data/'manifest.json').read_bytes()).hexdigest(),
                          panel_seed=a.panel_seed, max_new_tokens=a.max_new_tokens,
                          evidence_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                          matched_fields=list(rows[0]), equal=True), indent=2))


if __name__ == '__main__':
    main()
