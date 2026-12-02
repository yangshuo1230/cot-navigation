"""Greedy free generation. Probes stay the ones fit on reference train.

Only the legal consumed prefix is labeled. The illegal suffix gets no search
state. Failed queries still contribute their earlier legal positions. Nothing
is refit, and rows are not filtered by whether the next token was correct.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from common import CODE_VERSION, PHASES, SET_TASKS, STUDY, TASKS, dump_json, load_json, log
from corpus import load_corpus
from cot_navigation.config import load_config
from cot_navigation.evaluation.rollout import generate
from cot_navigation.protocols.search_replay import replay_nodes
from extract import load_model
from labels import label_sets, parent_task_active, replay_prefix
from probes import score_saved

PHASE_ID = {name: index for index, name in enumerate(PHASES)}


def _is_node(tok, token):
    return tok.node_lo <= int(token) < tok.node_lo + tok.n_node_tokens


def _adj(n_nodes, src, dst):
    adj = [[] for _ in range(n_nodes)]
    for u, v in zip(src.tolist(), dst.tolist()):
        adj[int(u)].append(int(v))
    return adj


def _done(spec, size, align):
    path = STUDY / "free" / f"{spec['id']}_{size}.json"
    if not path.exists():
        return False
    meta = load_json(path)
    if meta.get("code_version") != CODE_VERSION or meta.get("align_sha256") != align or not meta.get("complete"):
        return False
    if int(meta.get("n_legal_positions", 0)) == 0:
        return True
    folder = STUDY / "free"
    return all((folder / f"{spec['id']}_{size}_{kind}.npz").exists() for kind in ("linear", "mlp", "embedding", "identity"))


def _save_metrics(spec, size, kind, fit_path, features, bundle, device):
    fit = np.load(fit_path)
    layers = np.asarray(fit["layers"])
    fit.close()
    metrics = score_saved(fit_path, features, bundle, device)
    path = STUDY / "free" / f"{spec['id']}_{size}_{kind}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, metrics=metrics, tasks=np.array(TASKS), layers=layers)


def _generate(model, tok, prompts, margin):
    try:
        with torch.no_grad():
            return generate(model, prompts, "dfs_nodes", tok, precision="fp32", cot_margin=margin)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        rows = []
        for prompt in prompts:
            with torch.no_grad():
                rows.extend(generate(model, [prompt], "dfs_nodes", tok, precision="fp32", cot_margin=margin))
        return rows


@torch.no_grad()
def _forward(model, tok, sequences, positions, device):
    n_pos = len(positions)
    hidden = np.empty((n_pos, model.n_layers, model.d_model), np.float32)
    embedding = np.empty((n_pos, model.d_model), np.float32)
    buckets = [[] for _ in sequences]
    for row, (seq_id, tok_index) in enumerate(positions):
        buckets[seq_id].append((row, tok_index))
    max_err = 0.0
    checked = False
    for start in range(0, len(sequences), 8):
        batch = list(range(start, min(len(sequences), start + 8)))
        seqs = [sequences[i] for i in batch]
        width = max(len(seq) for seq in seqs)
        ids = torch.full((len(seqs), width), tok.pad, dtype=torch.long, device=device)
        for row, seq in enumerate(seqs):
            ids[row, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        capture = {}
        logits = model(ids, capture=capture)
        resid = torch.stack([tensor.float() for tensor in capture["resid"]], dim=2)
        if not checked:
            probe_at = buckets[batch[0]][0][1]
            predicted = model.lm_head(model.final_norm(resid[0, probe_at, -1]))
            err = float((predicted - logits[0, probe_at]).abs().max())
            max_err = err
            checked = True
            if err > 1e-3:
                raise RuntimeError(f"free-gen hidden state does not rebuild logits ({err})")
        for local, seq_id in enumerate(batch):
            for row, tok_index in buckets[seq_id]:
                hidden[row] = resid[local, tok_index].float().cpu().numpy()
                token = int(sequences[seq_id][tok_index])
                embedding[row] = model.embed.weight.detach()[token].float().cpu().numpy()
        del resid, logits, capture, ids
    return hidden, embedding, max_err


def evaluate(spec, size, device, force=False):
    meta, corpus = load_corpus(spec["difficulty"], size)
    if _done(spec, size, meta["align_sha256"]) and not force:
        log(f"reuse free {spec['id']} {size}")
        return load_json(STUDY / "free" / f"{spec['id']}_{size}.json")
    cfg = load_config([Path(spec["run"]) / "resolved_config.yaml"])
    margin = int(cfg.protocol.cot_margin)
    model, tok = load_model(spec, device)
    n_nodes = int(meta["n_nodes"])
    seq_ids = np.flatnonzero((corpus["seq_split"] == 2) & (corpus["seq_variant"] == 0))
    prompts = []
    records = []
    offsets = corpus["seq_offsets"]
    tokens = corpus["seq_tokens"]
    for seq in seq_ids:
        prompt_len = int(corpus["seq_prompt_len"][seq])
        start = int(offsets[seq])
        prompts.append(tokens[start:start + prompt_len].astype(int).tolist())
        records.append(int(seq))
    outputs = []
    for start in range(0, len(prompts), 4):
        outputs.extend(_generate(model, tok, prompts[start:start + 4], margin))
        if start and start % 32 == 0:
            log(f"free {spec['id']} {size} generated {start}/{len(prompts)}")
    if len(outputs) != len(prompts):
        raise RuntimeError("generation count does not match test queries")

    behavior_rows = []
    sequences = []
    positions = []
    row_meta = []
    phase_hist = {name: 0 for name in PHASES}
    pop_hist = {}
    for seq, prompt, out in zip(records, prompts, outputs):
        raws = corpus["seq_raw"][seq].astype(int)
        inverse = {tok.node_id(int(raw)): local for local, raw in enumerate(raws)}
        adj = _adj(n_nodes, corpus["seq_edge_src"][seq], corpus["seq_edge_dst"][seq])
        src = int(corpus["seq_src"][seq])
        dst = int(corpus["seq_dst"][seq])
        label = int(corpus["seq_label"][seq])
        locals_ = []
        stop_token = None
        for token in out["trace_tokens"]:
            if token not in inverse:
                stop_token = int(token)
                break
            locals_.append(inverse[int(token)])
        states, illegal_at = replay_prefix(adj, src, dst, locals_)
        node_after = illegal_at is not None or (stop_token is not None and _is_node(tok, stop_token))
        terminal_ids = {tok.yes, tok.no, tok.id("<EOS>")}
        if "<STOP>" in tok.stoi:
            terminal_ids.add(tok.id("<STOP>"))
        body = []
        clean = True
        for token in out["trace_tokens"]:
            token = int(token)
            if token in terminal_ids:
                break
            if token not in inverse:
                clean = False
                break
            body.append(token)
        want = "FOUND" if label == 1 else "EXHAUST"
        if clean:
            replayed = replay_nodes(adj, src, dst, body, inverse)
            trace_legal = bool(replayed["valid"] and replayed["terminal"] == want)
        else:
            trace_legal = False
        pred = out["pred"]
        correct = pred is not None and int(pred) == label
        ref_len = int(np.sum(corpus["pos_seq"] == seq))
        behavior_rows.append({
            "correct": bool(correct),
            "format_fail": bool(out["format_fail"]),
            "trace_legal": trace_legal,
            "legal_nodes": len(states),
            "reference_nodes": ref_len,
        })
        if not states:
            continue
        full = list(prompt) + [int(token) for token in out["trace_tokens"]]
        seq_slot = len(sequences)
        sequences.append(full)
        for index, state in enumerate(states):
            terminal = (index + 1 == len(states)) and not node_after
            sets = label_sets(state)
            hot = np.zeros((len(SET_TASKS), 256), np.uint8)
            for task_i, task in enumerate(SET_TASKS):
                for local in sets[task]:
                    hot[task_i, int(raws[local])] = 1
            token_at = int(full[len(prompt) + index])
            raw = int(raws[state.local])
            if token_at != tok.node_id(raw):
                raise RuntimeError("free-gen position is not the consumed node")
            phase_hist[state.phase] += 1
            pop_hist[str(state.n_pops)] = pop_hist.get(str(state.n_pops), 0) + 1
            positions.append((seq_slot, len(prompt) + index))
            row_meta.append({
                "hot": hot,
                "raws": raws.astype(np.int16),
                "local": state.local,
                "raw": raw,
                "phase": PHASE_ID[state.phase],
                "parent": -1 if state.parent_next is None else int(raws[state.parent_next]),
                "active": int(parent_task_active(state, terminal)),
                "query": int(corpus["seq_query"][seq]),
                "sample": int(corpus["seq_sample_id"][seq]),
            })

    n_queries = len(behavior_rows)
    n_fail = sum(row["format_fail"] for row in behavior_rows)
    behavior = {
        "code_version": CODE_VERSION,
        "align_sha256": meta["align_sha256"],
        "complete": True,
        "id": spec["id"],
        "size": size,
        "step": int(spec["step"]),
        "n_queries": n_queries,
        "answer_accuracy": None if n_queries == 0 else sum(row["correct"] for row in behavior_rows) / n_queries,
        "format_fail_rate": None if n_queries == 0 else n_fail / n_queries,
        "answer_accuracy_formatted": None if n_queries == n_fail else (
            sum(row["correct"] for row in behavior_rows) / (n_queries - n_fail)
        ),
        "trace_legal_rate": None if n_queries == 0 else sum(row["trace_legal"] for row in behavior_rows) / n_queries,
        "mean_legal_nodes": None if n_queries == 0 else float(np.mean([row["legal_nodes"] for row in behavior_rows])),
        "mean_reference_nodes": None if n_queries == 0 else float(np.mean([row["reference_nodes"] for row in behavior_rows])),
        "n_legal_positions": len(row_meta),
        "phase_hist": phase_hist,
        "pop_hist": pop_hist,
    }
    folder = STUDY / "free"
    folder.mkdir(parents=True, exist_ok=True)
    if not row_meta:
        behavior["logit_max_abs"] = None
        dump_json(folder / f"{spec['id']}_{size}.json", behavior)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        log(f"free {spec['id']} {size} has no legal positions")
        return behavior

    hidden, embedding, max_err = _forward(model, tok, sequences, positions, device)
    behavior["logit_max_abs"] = max_err
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    raw_rows = []
    raw_of = {}
    pos_seq = []
    for row in row_meta:
        key = int(row["query"])
        if key not in raw_of:
            raw_of[key] = len(raw_rows)
            raw_rows.append(row["raws"])
        pos_seq.append(raw_of[key])
    bundle = {
        "y": np.stack([row["hot"] for row in row_meta]),
        "seq_raw": np.stack(raw_rows),
        "pos_seq": np.asarray(pos_seq, np.int32),
        "pos_parent_raw": np.asarray([row["parent"] for row in row_meta], np.int16),
        "pos_parent_active": np.asarray([row["active"] for row in row_meta], np.uint8),
        "pos_query": np.asarray([row["query"] for row in row_meta], np.int32),
        "pos_variant": np.zeros(len(row_meta), np.int8),
        "pos_split": np.full(len(row_meta), 2, np.int8),
        "pos_phase": np.asarray([row["phase"] for row in row_meta], np.int8),
        "pos_raw": np.asarray([row["raw"] for row in row_meta], np.int16),
        "pos_sample_id": np.asarray([row["sample"] for row in row_meta], np.int64),
    }
    _save_metrics(spec, size, "linear", STUDY / "fits" / f"{spec['id']}_{size}_linear.npz", hidden, bundle, device)
    _save_metrics(spec, size, "mlp", STUDY / "fits" / f"{spec['id']}_{size}_mlp.npz", hidden, bundle, device)
    _save_metrics(
        spec, size, "embedding", STUDY / "fits" / f"{spec['id']}_{size}_embedding.npz",
        embedding[:, None, :], bundle, device,
    )
    eye = np.eye(256, dtype=np.float32)[bundle["pos_raw"].astype(np.int64)]
    _save_metrics(
        spec, size, "identity", STUDY / "fits" / f"identity_{spec['difficulty']}_{size}_identity.npz",
        eye[:, None, :], bundle, device,
    )
    dump_json(folder / f"{spec['id']}_{size}.json", behavior)
    log(
        f"free {spec['id']} {size} legal={behavior['trace_legal_rate']:.3f} "
        f"answer={behavior['answer_accuracy']:.3f} positions={behavior['n_legal_positions']}"
    )
    return behavior
