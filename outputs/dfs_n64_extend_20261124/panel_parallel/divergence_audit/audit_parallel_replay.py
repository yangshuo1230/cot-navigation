"""Replay frozen native batches and score the two observed branches at their common prefix."""

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch

from cot_navigation.config import load_config
from cot_navigation.evaluation.rollout import (
    _autocast,
    _decode_step,
    _gather_row,
    generate,
    pad_rows,
)
from cot_navigation.models.compiled_inference import CompiledInference
from cot_navigation.models.transformer import build_model
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.training.checkpoint import load_checkpoint
from cot_navigation.training.trainer import _generation_chunks

BASE = Path("outputs/dfs_n64_extend_20261124")
STUDY = BASE / "panel_parallel"
OUT = STUDY / "divergence_audit"


def read(p):
    return json.loads(p.read_text())


def load(case):
    job = next(
        j for j in read(BASE / "manifest.json")["jobs"] if j["name"] == case["job"]
    )
    cfg = load_config([job["config"]])
    tok = Tokenizer.from_config(cfg)
    raw = build_model(cfg.model, len(tok), pad_id=tok.pad).cuda().eval()
    path = Path(job["output"]) / "checkpoints" / f"milestone_{case['step']:08d}.pt"
    expected = read(Path(case["folder"]) / "receipt_hard_n64.json")["identity"][
        "checkpoint"
    ]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    blob = load_checkpoint(str(path), map_location="cpu")
    assert blob["step"] == case["step"]
    raw.load_state_dict(blob["model"])
    return cfg, tok, raw


def batches(folder, panel, cfg):
    path = folder / "eval" / f"predictions_test_milestone-{panel}.jsonl"
    with path.open() as f:
        rows = (json.loads(line) for line in f)
        native = (
            SimpleNamespace(prompt_len=len(r["prompt_tokens"]), data=r) for r in rows
        )
        yield from (
            [v.data for v in chunk]
            for chunk in _generation_chunks(
                native,
                cfg.evaluation.free_batch_size,
                cfg.evaluation.free_max_prefill_tokens,
            )
        )


def replay(case, dest, full_panel=False):
    cfg, tok, raw = load(case)
    assert cfg.evaluation.compile_generation and cfg.train.precision == "bf16"
    model = CompiledInference(raw)
    results = {}
    for panel in ("hard_n64",) if full_panel else ("hard_n64", "simple_n48"):
        results[panel] = []
        for rows in batches(Path(case["folder"]), panel, cfg):
            assert len(rows) == 64
            gen = generate(
                model,
                [r["prompt_tokens"] for r in rows],
                cfg.protocol.name,
                tok,
                cfg.train.precision,
                cot_margin=cfg.protocol.cot_margin,
                max_new_tokens=cfg.evaluation.max_new_tokens,
            )
            results[panel].extend(
                {
                    "uid": r["query_uid"],
                    "pred": g["pred"],
                    "trace": hashlib.sha256(
                        bytes(str(g["trace_tokens"]), "ascii")
                    ).hexdigest(),
                    "archive_pred": r["pred"],
                    "archive_trace": hashlib.sha256(
                        bytes(str(r["trace_tokens"]), "ascii")
                    ).hexdigest(),
                }
                for r, g in zip(rows, gen)
            )
            if not full_panel:
                break
    dest.write_text(
        json.dumps(
            dict(
                job=case["job"],
                step=case["step"],
                results=results,
                fallbacks=sorted(model.compile_fallbacks),
            )
        )
    )


@torch.no_grad()
def branch_scores(mode, folder_name, panels=None):
    folder = STUDY / folder_name
    cfg, tok, raw = load(
        dict(job="hard/dfs_nodes/L5/s0/small", step=120000, folder=folder)
    )
    model = CompiledInference(raw) if mode == "compiled_bf16" else raw
    precision = "fp32" if mode == "fp32" else "bf16"
    if precision == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    cases = defaultdict(dict)
    for f in read(OUT / "flips.json"):
        if panels is not None and f["panel"] not in panels:
            continue
        cases[f["panel"]][f["query_uid"]] = f
    result = []
    for panel, flips in cases.items():

        def archived_sequences(directory):
            file = (
                STUDY / directory / "eval" / f"predictions_test_milestone-{panel}.jsonl"
            )
            with file.open() as stream:
                return {
                    row["query_uid"]: (row["trace_tokens"], row["pred"])
                    for row in map(json.loads, stream)
                }

        original = archived_sequences("parallel_original_L5_120k")
        unchanged = {
            uid
            for uid, sequence in archived_sequences("serial_reference_L5_120k").items()
            if original[uid] == sequence
        }
        for batch in batches(folder, panel, cfg):
            targets = [
                (i, flips[r["query_uid"]])
                for i, r in enumerate(batch)
                if r["query_uid"] in flips
            ]
            if not targets:
                continue
            prompts = [r["prompt_tokens"] for r in batch]
            tokens, lengths = pad_rows(
                prompts,
                tok.pad,
                (
                    raw.lm_head.weight.device
                    if hasattr(raw, "lm_head")
                    else next(raw.parameters()).device
                ),
            )
            device = tokens.device
            cache = model.new_cache(
                len(batch),
                device,
                torch.float32 if precision == "fp32" else torch.bfloat16,
            )
            with _autocast(device, precision):
                scores = model(
                    tokens,
                    positions=torch.arange(tokens.shape[1], device=device).expand_as(
                        tokens
                    ),
                    cache=cache,
                    cache_mode="prefill",
                )
            cache.lengths.copy_(lengths)
            cache.valid_length = tokens.shape[1]
            scores = _gather_row(scores, lengths - 1)
            live = list(range(len(batch)))
            end = max(f["first_generated_pos"] for _, f in targets)
            for pos in range(1, end + 1):
                for i, f in targets:
                    if f["first_generated_pos"] != pos:
                        continue
                    logits = scores[live.index(i)].float()
                    serial, parallel = (
                        tok.id(f[k]) for k in ("serial_token", "parallel_token")
                    )
                    top = logits.topk(2)
                    controls = [j for j in live if batch[j]["query_uid"] in unchanged]
                    control = (
                        min(controls, key=lambda j: abs(j - i)) if controls else None
                    )
                    control_values = (
                        scores[live.index(control)].float().topk(2).values
                        if control is not None
                        else None
                    )
                    rank = lambda k: int((logits > logits[k]).sum()) + 1
                    result.append(
                        dict(
                            panel=panel,
                            uid=f["query_uid"],
                            control_uid=(
                                batch[control]["query_uid"]
                                if control is not None
                                else None
                            ),
                            control_gap=(
                                float(control_values[0] - control_values[1])
                                if control is not None
                                else None
                            ),
                            pos=pos,
                            live=len(live),
                            serial=float(logits[serial]),
                            parallel=float(logits[parallel]),
                            ranks=[rank(serial), rank(parallel)],
                            argmax=tok.name(int(logits.argmax())),
                            top2_gap=float(top.values[0] - top.values[1]),
                        )
                    )
                if pos == end:
                    break
                keep = [
                    k
                    for k, i in enumerate(live)
                    if len(batch[i]["trace_tokens"]) >= pos
                ]
                if len(keep) != len(live):
                    cache.select_batch(torch.tensor(keep, device=device))
                    live = [live[k] for k in keep]
                feed = torch.tensor(
                    [[batch[i]["trace_tokens"][pos - 1]] for i in live], device=device
                )
                cache.valid_length = max(len(prompts[i]) + pos - 1 for i in live)
                scores = _decode_step(model, cache, feed, precision)
    assert len(result) == sum(len(v) for v in cases.values())
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--case", type=int)
    p.add_argument("--primary", action="store_true")
    p.add_argument("--tag", required=True)
    p.add_argument("--mode", choices=["fp32", "eager_bf16", "compiled_bf16"])
    p.add_argument("--folder", default="serial_reference_L5_120k")
    p.add_argument("--panels", nargs="+")
    a = p.parse_args()
    dest = OUT / f"{a.tag}.json"
    if a.primary:
        replay(
            dict(
                job="hard/dfs_nodes/L5/s0/small",
                step=120000,
                folder=STUDY / "serial_reference_L5_120k",
            ),
            dest,
            full_panel=True,
        )
    elif a.case is not None:
        replay(read(OUT / "cases.json")[a.case], dest)
    else:
        dest.write_text(json.dumps(branch_scores(a.mode, a.folder, a.panels)))
