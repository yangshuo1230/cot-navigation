"""Export matched reference attention from the fixed 400k correction checkpoints."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from cot_navigation.config import load_config
from cot_navigation.models.transformer import build_model
from cot_navigation.protocols.tokenizer import Tokenizer


BATCHES = {
    "explicit": (
        "dfs_paired_matched400k_s0123_20261104",
        "dfs_paired_matched_l12l4_400k_s0123_20261105",
    ),
    "implicit": ("dfs_implicit_revisit400k_s0123_20261107",),
}
BASE = ROOT / "studies/depth_attention_20261104/explorer"
OUT = ROOT / "studies/correction_attention_400k/explorer"


def main():
    torch.set_num_threads(4)
    device = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    baseline_run = ROOT / "outputs/depth_sweep_4096_20261101/hard/dfs_state/L6/s0"
    original = Tokenizer.from_config(load_config([baseline_run / "resolved_config.yaml"]))
    references = {case: json.loads((BASE / f"L6_s0_{case}.json").read_text()) for case in ("yes", "no")}
    launches = ROOT / "outputs/correction_paired_natural/launches"
    count = 0
    for protocol, batches in BATCHES.items():
        for batch in batches:
            for checkpoint in sorted((launches / batch / "dfs_state").glob("*/s*/checkpoints/step_00400000.pt")):
                run = checkpoint.parent.parent
                variant = run.parent.name.split("_")
                name = f"C400_{protocol}_{variant[0].upper()}_{variant[1]}_{run.name}"
                count += 1
                if all((OUT / f"{name}_{case}.json").is_file() for case in references):
                    continue
                cfg = load_config([run / "resolved_config.yaml"])
                tok = Tokenizer.from_config(cfg)
                model = build_model(cfg.model, len(tok), tok.pad).eval()
                model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"])
                model.to(device)
                for case, reference in references.items():
                    tokens = [tok.id(original.name(i)) for i in reference["raw_ids"]]
                    with torch.inference_mode():
                        _, weights = model(torch.tensor(tokens, device=device)[None], return_attn=True)
                    attention = np.stack([w[0, 0].float().cpu().numpy() for w in weights]).astype("<f4")
                    assert attention.shape == (cfg.model.layers, len(tokens), len(tokens))
                    assert np.allclose(attention.sum(-1), 1, atol=4e-6)
                    raw = attention.tobytes()
                    stem = OUT / f"{name}_{case}"
                    with gzip.open(stem.with_suffix(".attention.f32.gz"), "wb", compresslevel=1) as stream:
                        stream.write(raw)
                    data = dict(reference, raw_ids=tokens, model=name, checkpoint=str(checkpoint),
                                attention_shape=list(attention.shape), attention_sha256=hashlib.sha256(raw).hexdigest(),
                                training_step=400_000, correction_protocol=protocol,
                                injection_rate=int(variant[1][1:]), seed=int(run.name[1:]), batch=batch)
                    stem.with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                    print(name, case, list(attention.shape), flush=True)
                    del weights, attention, raw
                del model
    assert count == 72, count


if __name__ == "__main__":
    main()
