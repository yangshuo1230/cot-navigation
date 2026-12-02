"""Frozen forward passes. Only the residual at the consumed node is kept."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from common import CODE_VERSION, STUDY, dump_json, load_json, log
from corpus import load_corpus
from cot_navigation.config import load_config
from cot_navigation.models.transformer import build_model
from cot_navigation.protocols.tokenizer import Tokenizer

_FRACTION_SET = False


def prepare_device():
    global _FRACTION_SET
    if not torch.cuda.is_available():
        return torch.device("cpu")
    if not _FRACTION_SET:
        torch.cuda.set_per_process_memory_fraction(0.1)
        _FRACTION_SET = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda")


def load_model(spec, device):
    cfg = load_config([Path(spec["run"]) / "resolved_config.yaml"])
    tok = Tokenizer.from_config(cfg)
    model = build_model(cfg.model, len(tok), tok.pad)
    state = torch.load(spec["path"], map_location="cpu", weights_only=False)
    if int(state["step"]) != int(spec["step"]):
        raise RuntimeError(f"{spec['id']} checkpoint step {state['step']} != {spec['step']}")
    model.load_state_dict(state["model"], strict=True)
    del state
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if int(model.n_layers) != int(spec["layers"]):
        raise RuntimeError(f"{spec['id']} has {model.n_layers} layers")
    return model, tok


def acts_paths(spec, size):
    path = STUDY / "acts" / f"{spec['id']}_{size}.npz"
    return path, path.with_suffix(".json")


@torch.inference_mode()
def extract_spec(spec, size, device, force=False):
    meta, corpus = load_corpus(spec["difficulty"], size)
    path, sidecar = acts_paths(spec, size)
    ckpt = Path(spec["path"])
    stat = ckpt.stat()
    if sidecar.exists() and path.exists() and not force:
        info = load_json(sidecar)
        if (
            info.get("code_version") == CODE_VERSION
            and info.get("align_sha256") == meta["align_sha256"]
            and info.get("bytes") == stat.st_size
            and info.get("mtime_ns") == stat.st_mtime_ns
        ):
            log(f"reuse acts {spec['id']} {size}")
            return info
    model, tok = load_model(spec, device)
    tokens = corpus["seq_tokens"]
    offsets = corpus["seq_offsets"]
    pos_seq = corpus["pos_seq"]
    pos_tok = corpus["pos_tok"]
    n_pos = int(meta["n_positions"])
    n_seq = int(meta["n_sequences"])
    buckets = [[] for _ in range(n_seq)]
    for row, (seq_id, tok_index) in enumerate(zip(pos_seq, pos_tok)):
        buckets[int(seq_id)].append((row, int(tok_index)))
    hidden = np.empty((n_pos, model.n_layers, model.d_model), np.float16)
    max_err = 0.0
    batch_size = 8
    for start in range(0, n_seq, batch_size):
        batch = list(range(start, min(n_seq, start + batch_size)))
        seqs = [tokens[int(offsets[i]):int(offsets[i + 1])].tolist() for i in batch]
        width = max(len(seq) for seq in seqs)
        ids = torch.full((len(seqs), width), tok.pad, dtype=torch.long, device=device)
        for row, seq in enumerate(seqs):
            ids[row, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        capture = {}
        logits = model(ids, capture=capture)
        resid = torch.stack([tensor.float() for tensor in capture["resid"]], dim=2)
        if resid.shape[2] != model.n_layers:
            raise RuntimeError("capture length does not match depth")
        probe_at = buckets[batch[0]][0][1]
        predicted = model.lm_head(model.final_norm(resid[0, probe_at, -1]))
        err = float((predicted - logits[0, probe_at]).abs().max())
        max_err = max(max_err, err)
        if err > 1e-3:
            raise RuntimeError(f"hidden state at the consumed token does not rebuild logits ({err})")
        for local, seq_id in enumerate(batch):
            for row, tok_index in buckets[seq_id]:
                hidden[row] = resid[local, tok_index].half().cpu().numpy()
        del resid, logits, capture, ids
    raw = torch.as_tensor(corpus["pos_raw"].astype(np.int64) + tok.node_lo, device=device)
    embedding = model.embed.weight.detach()[raw].float().cpu().numpy().astype(np.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, h=hidden, emb=embedding)
    info = {
        "code_version": CODE_VERSION,
        "id": spec["id"],
        "size": size,
        "align_sha256": meta["align_sha256"],
        "step": int(spec["step"]),
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "n_layers": int(model.n_layers),
        "d_model": int(model.d_model),
        "logit_max_abs": max_err,
        "n_positions": n_pos,
    }
    dump_json(sidecar, info)
    log(f"extracted {spec['id']} {size} positions={n_pos} logit_err={max_err:.3e}")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return info
