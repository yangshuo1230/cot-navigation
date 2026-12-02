"""Frozen hard-DAG 1M panel, C1 source-identity linear ridge readout."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

root = Path.cwd()
sys.path.insert(0, str(root / "src"))
from cot_navigation.config import load_config
from cot_navigation.models.transformer import build_model
from cot_navigation.protocols.tokenizer import Tokenizer

out = Path(__file__).resolve().parent / "c1_results"
out.mkdir(exist_ok=True)
torch.set_num_threads(2)
for seed in (0, 1):
    for protocol in ("dfs_nodes", "dfs_state"):
        run = root / "outputs/depth_sweep_4096_20261101/hard" / protocol / "L9" / f"s{seed}"
        cfg = load_config([run / "resolved_config.yaml"])
        tok = Tokenizer.from_config(cfg)
        cp = run / "checkpoints/step_01000000.pt"
        state = torch.load(cp, map_location="cpu", weights_only=False)
        assert state["step"] == 1000000 and cfg.model.layers == 9
        model = build_model(cfg.model, len(tok), tok.pad).eval().requires_grad_(False)
        model.load_state_dict(state["model"])
        del state
        bank = {}
        graph_ids = set()
        for split, count in (("train", 64), ("val", 16), ("test", 32)):
            shard = sorted((root / cfg.data.root / split).glob("*.npz"))[0]
            chunks, labels = [], []
            with np.load(shard) as data, torch.inference_mode():
                for row in range(count):
                    names = data["node_token"][row]
                    u, v = names[data["edge_src"][row]], names[data["edge_dst"][row]]
                    key = tuple(sorted(zip(u.tolist(), v.tolist())))
                    assert key not in graph_ids
                    graph_ids.add(key)
                    ids = np.empty((len(u), 3), dtype=np.int64)
                    ids[:, 0] = tok.id("<EDGE>")
                    ids[:, 1] = [tok.node_id(int(x)) for x in u]
                    ids[:, 2] = [tok.node_id(int(x)) for x in v]
                    # Use only internal edges, with every offset inside the graph.
                    ends = 3 * torch.arange(1, len(u)-1, 3) + 2
                    positions = ends[:, None] + torch.arange(-2, 4)
                    layers = []
                    def capture(module, args, output):
                        h = output[0] if isinstance(output, tuple) else output
                        layers.append(h[0, positions].clone())
                    hooks = [b.register_forward_hook(capture) for b in model.blocks]
                    try:
                        model(torch.from_numpy(ids.reshape(1,-1)))
                    finally:
                        for hook in hooks:
                            hook.remove()
                    chunks.append(torch.stack(layers, dim=1))
                    labels.append(torch.from_numpy(u[1:-1:3].astype(np.int64)))
            bank[split] = torch.cat(chunks), torch.cat(labels)
        scores = []
        for layer in range(9):
            for col, offset in enumerate(range(-2, 4)):
                x, y = bank["train"]
                x = x[:,layer,col]
                center = x.mean(0)
                x = x-center
                targets = torch.nn.functional.one_hot(y,256).float()
                prior = targets.mean(0)
                gram = x.T @ x
                ridge = .01 * gram.diag().mean().clamp_min(1e-6)
                w = torch.linalg.solve(gram + ridge*torch.eye(x.shape[1]), x.T@(targets-prior))
                entry = dict(layer=layer+1, offset=offset)
                for split in ("val","test"):
                    features, gold = bank[split]
                    pred = ((features[:,layer,col]-center)@w+prior).argmax(1)
                    entry[split] = float((pred==gold).float().mean())
                scores.append(entry)
        result = dict(protocol=protocol, seed=seed, depth=9, step=1000000,
                      sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),
                      samples={s:len(y) for s,(_,y) in bank.items()}, scores=scores)
        path = out / f"{protocol}_L9_s{seed}.json"
        path.write_text(json.dumps(result, indent=2))
        print(path.name, flush=True)
