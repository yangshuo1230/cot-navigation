"""Build comparable all-position natural DFS error pools for two donor depths."""
import argparse
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from run import audit_pair, write_json

HISTORICAL = ROOT / "outputs/correction_paired_natural/launches/dfs_implicit_revisit400k_s0123_20261107/dfs_state"
DEPTHS = (6, 9)
SEEDS = (0, 1)
CHUNK = 128
POLICY = "cross_depth_all_positions_explicit_v1"


def setup(depth, pool):
    from cot_navigation.config import load_config
    from cot_navigation.data.dataset import ContextStore
    from cot_navigation.data.paired_natural import identity, pool_path
    from cot_navigation.data.scale_prepared import ScalePreparedRows
    from cot_navigation.data.shards import file_sha256
    from cot_navigation.protocols.tokenizer import Tokenizer

    paths = [HISTORICAL / f"l{depth}_p0/s{seed}" for seed in SEEDS]
    donor_cfg = load_config([paths[0] / "resolved_config.yaml"])
    assert donor_cfg.model.layers == depth and donor_cfg.protocol.mistake_rate == 0
    cfg = replace(donor_cfg, protocol=replace(
        donor_cfg.protocol, paired_error_style="explicit", mistake_cache_root=str(pool / f"l{depth}")))
    tok = Tokenizer.from_config(cfg)
    source = ContextStore(cfg.data.root)
    prepared = ScalePreparedRows(source, cfg, tok)
    ids = source.indices("train")
    assert len(ids) == 50_000 and cfg.protocol.trajectory_variants == 4
    checkpoints = [p / "checkpoints/latest.pt" for p in paths]
    receipt = dict(policy=POLICY, identity=identity(source, cfg, tok), depth=depth,
                   donors=[dict(seed=s, step=400000, checkpoint=str(p), sha256=file_sha256(p))
                           for s, p in zip(SEEDS, checkpoints, strict=True)],
                   routing="donor seed = (query_id + trajectory_variant) modulo 2",
                   completion="BF16 greedy; full-clean causal prescreen; KV decode divergent fields from original prefix")
    return cfg, tok, source, prepared, ids, pool_path(source, cfg, tok), receipt


def mine(depth, shard, workers, pool, work):
    import numpy as np
    import torch

    from cot_navigation.data.mine_natural_candidates import complete_fields
    from cot_navigation.data.mistakes import records, audit_reference
    from cot_navigation.data.natural_mistakes import describe_error
    from cot_navigation.data.paired_natural import insert_events
    from cot_navigation.data.shards import atomic_savez
    from cot_navigation.evaluation.rollout import pad_rows
    from cot_navigation.models.compiled_inference import CompiledInference
    from cot_navigation.models.transformer import build_model
    from cot_navigation.training.checkpoint import load_checkpoint

    torch.set_num_threads(2)
    cfg, tok, source, prepared, ids, _, receipt = setup(depth, pool)
    models = []
    for donor in receipt["donors"]:
        blob = load_checkpoint(donor["checkpoint"], map_location="cpu")
        assert blob["step"] == donor["step"] and blob["arch"]["vocab_hash"] == tok.hash()
        model = build_model(cfg.model, len(tok), pad_id=tok.pad).cuda().eval()
        model.load_state_dict(blob["model"])
        models.append(CompiledInference(model).eval())
    start_time = time.monotonic()
    with torch.inference_mode():
        for chunk in range(shard, (len(ids)+CHUNK-1)//CHUNK, workers):
            target = work / f"l{depth}/parts/{chunk:04d}.npz"
            if target.exists():
                continue
            batch_ids = ids[chunk*CHUNK:(chunk+1)*CHUNK]
            rows = [[], []]
            events = {}
            counts = Counter()
            for i in batch_ids:
                index = int(i)
                for variant in range(prepared.variants(index)):
                    row = prepared.row(index, variant)
                    row_id = int(prepared.arrays["query_offsets"][index]) + variant
                    recs = records(row, tok)
                    audit_reference(row, recs, tok, fifo=False)
                    rows[(index+variant) % 2].append((row_id, row, recs))
                    events[row_id] = []
            for model, items in zip(models, rows, strict=True):
                items.sort(key=lambda item: len(item[1].tokens))
                pending = []
                for begin in range(0, len(items), 24):
                    batch = items[begin:begin+24]
                    tokens, _ = pad_rows([row.tokens for _, row, _ in batch], tok.pad, "cuda")
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        top = model(tokens).argmax(-1).cpu().numpy()
                    for (row_id, row, recs), pred in zip(batch, top, strict=True):
                        for rec in recs:
                            lo, hi = rec["spans"]["cands"]
                            counts["fields"] += 1
                            # Include the closing delimiter in the comparison.
                            gold = row.tokens[lo:hi+1]
                            differences = np.flatnonzero(pred[lo-1:hi] != gold)
                            if not len(differences):
                                counts["exact_prescreen"] += 1
                                continue
                            # Re-decode from the original prefix so saved events
                            # use the same greedy candidate-completion routine.
                            pending.append((row_id, row, rec, lo, hi))
                pending.sort(key=lambda item: item[3])
                for begin in range(0, len(pending), 32):
                    batch = pending[begin:begin+32]
                    outputs = complete_fields(model, [row.tokens[:lo] for _, row, _, lo, _ in batch],
                                              tok, cap=model.max_seq_len)
                    for (row_id, row, rec, lo, hi), (pred, reason) in zip(batch, outputs, strict=True):
                        counts[reason] += 1
                        if reason != "closed" or describe_error(rec["cands"], pred, (), ()) is None:
                            continue
                        counts["natural_events"] += 1
                        events[row_id].append(dict(start=rec["start"], end=rec["end"],
                            lo=lo, hi=hi, action=rec["action_start"], predicted=pred))
            plans, payload, offsets, row_ids = [], [], [0], []
            for items in rows:
                for row_id, row, _ in items:
                    candidates = sorted(events[row_id], key=lambda e: e["start"])
                    wrong = insert_events(row, candidates, tok, cfg)
                    accepted = {e["original_start"] for e in wrong.meta.get("natural_events", [])}
                    kept = [e for e in candidates if e["start"] in accepted]
                    audit_pair(row, wrong, kept, tok)
                    assert len(wrong.tokens) <= cfg.model.max_seq_len
                    for e in kept:
                        row_ids.append(row_id)
                        plans.append([e[k] for k in ("start","end","lo","hi","action")])
                        payload.extend(e["predicted"])
                        offsets.append(len(payload))
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic_savez(target, covered=np.asarray(sorted(events), dtype=np.int32),
                         row_ids=np.asarray(row_ids, dtype=np.int32),
                         plans=np.asarray(plans, dtype=np.int32).reshape(-1, 5),
                         predictions=np.asarray(payload, dtype=np.int32),
                         prediction_offsets=np.asarray(offsets, dtype=np.int64),
                         counts=np.asarray(json.dumps(dict(counts))))
            print(depth, chunk, dict(counts), "elapsed", round(time.monotonic()-start_time), flush=True)


def pack(depth, pool, work):
    import numpy as np

    from cot_navigation.data.shards import atomic_savez, file_sha256, mark_complete

    cfg, tok, source, prepared, ids, target, report = setup(depth, pool)
    count = len(prepared.arrays["fields"])
    covered = np.zeros(count, dtype=np.bool_)
    entries = {}
    stats = Counter()
    for chunk in range((len(ids)+CHUNK-1)//CHUNK):
        path = work / f"l{depth}/parts/{chunk:04d}.npz"
        with np.load(path, allow_pickle=False) as a:
            indices = a["covered"]
            assert not covered[indices].any()
            covered[indices] = True
            stats.update(json.loads(a["counts"].item()))
            row_ids, plans, preds, offsets = (a[k] for k in
                ("row_ids","plans","predictions","prediction_offsets"))
            for i, row in enumerate(row_ids):
                entries.setdefault(int(row), []).append((plans[i], preds[offsets[i]:offsets[i+1]]))
    qoffsets = prepared.arrays["query_offsets"]
    expected = np.zeros_like(covered)
    for i in ids:
        expected[qoffsets[i]:qoffsets[i+1]] = True
    assert np.array_equal(expected, covered)
    assert int(covered.sum()) == 200000
    origin = np.zeros(count, dtype=np.uint8)
    event_offsets = np.zeros(count+1, dtype=np.int64)
    payload, prediction_offsets, plans = [], [0], []
    for row in range(count):
        for plan, pred in entries.get(row, []):
            plans.append(plan)
            payload.extend(pred)
            prediction_offsets.append(len(payload))
            origin[row] = 1
        event_offsets[row+1] = len(plans)
    eligible = np.flatnonzero(origin)
    labels = prepared.arrays["fields"][eligible,2]
    queries = np.searchsorted(qoffsets, eligible, side="right") - 1
    by_label = {str(y): dict(variants=int(sum(labels==y)),
                            queries=len(np.unique(queries[labels==y]))) for y in (0, 1)}
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_savez(target, plans=np.asarray(plans,dtype=np.int32).reshape(-1,5),
                 predictions=np.asarray(payload,dtype=np.int32),
                 prediction_offsets=np.asarray(prediction_offsets,dtype=np.int64),
                 event_offsets=event_offsets, covered=covered, origin=origin)
    stats.update(train_queries=len(ids), train_variants=int(covered.sum()), natural_variants=len(eligible),
                 packed_events=len(plans), unique_error_queries=len(np.unique(queries)))
    digest = file_sha256(target)
    report.update(statistics=dict(stats), by_label=by_label, sha256=digest, artificial_fraction=0.,
                  audit="full train coverage, no held-out entries, exact clean reconstruction for each packed trajectory")
    write_json(target.with_suffix(".json"), report)
    mark_complete(target, digest)
    print("COMPLETE", depth, target, dict(stats), by_label, flush=True)
    return dict(depth=depth, path=str(target), statistics=dict(stats), by_label=by_label, sha256=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=list(range(1, 8)))
    parser.add_argument("--worker", type=int, nargs=3, metavar=("DEPTH","SHARD","TOTAL"))
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.worker:
        mine(*args.worker, args.pool, args.work)
        return
    if len(args.gpus) < 2 or len(set(args.gpus)) != len(args.gpus):
        raise ValueError("provide at least two distinct GPUs")
    from cot_navigation.experiments.scheduler import file_lock
    with file_lock(args.work / ".lock", blocking=False):
        args.work.mkdir(parents=True, exist_ok=True)
        plan = [setup(depth,args.pool)[-1] for depth in DEPTHS]
        manifest = args.work / "plan.json"
        if manifest.exists() and json.loads(manifest.read_text()) != plan:
            raise ValueError("mining plan changed")
        write_json(manifest,plan)
        processes = []
        try:
            split = len(args.gpus)//2
            for depth, gpus in zip(DEPTHS, (args.gpus[:split],args.gpus[split:]), strict=True):
                for i,gpu in enumerate(gpus):
                    command = [sys.executable, "-u", __file__, "--pool", str(args.pool),
                               "--work", str(args.work), "--worker", str(depth), str(i), str(len(gpus))]
                    with (args.work/f"l{depth}_gpu{gpu}.log").open("a") as log:
                        proc = subprocess.Popen(command, env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu)},
                                                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    processes.append(proc)
                    print("START",depth,gpu,proc.pid,flush=True)
            codes = [p.wait() for p in processes]
            if any(codes):
                raise RuntimeError(f"mining worker exits: {codes}")
            pools = [pack(depth,args.pool,args.work) for depth in DEPTHS]
            write_json(args.work/"summary.json",dict(pools=pools,minimum_target_error_queries=20000,
                target_met=all(p["statistics"]["unique_error_queries"]>=20000 for p in pools)))
        finally:
            for p in processes:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)


if __name__ == "__main__":
    main()

