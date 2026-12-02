"""Matched candidate-content crossover with 6- and 9-layer natural donors."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cot_navigation.experiments import scheduler
from cross_depth import HISTORICAL, setup

ARMS = ("donor6", "donor9", "clean")
DEPTHS = (6, 9)
SEEDS = (2, 3)
BASE_STEP = 400000
SCHEMA = "explicit_cross_depth_same_position_v1"
SOURCE_POOL = Path("data/natural_correction/cross_depth_explicit_n100_20261109")


def prepare(pool):
    import numpy as np
    from cot_navigation.data.shards import atomic_savez, file_sha256, mark_complete
    from cot_navigation.data.paired_natural import insert_events
    from run import audit_pair

    sources = [setup(depth, SOURCE_POOL) for depth in DEPTHS]
    targets = [setup(depth, pool)[-2] for depth in DEPTHS]
    inputs = [entry[-2] for entry in sources]
    cfg, tok, store, prepared, ids, _, _ = sources[0]
    source_hashes = [file_sha256(path) for path in inputs]
    for path, checksum in zip(inputs, source_hashes, strict=True):
        if json.loads(path.with_suffix(".json").read_text())["sha256"] != checksum:
            raise ValueError(f"source checksum mismatch: {path}")
    arrays = []
    for path in inputs:
        with np.load(path, allow_pickle=False) as f:
            arrays.append(dict(f))
    a, b = arrays
    if not np.array_equal(a["covered"], b["covered"]):
        raise ValueError("donor scans differ in query/variant coverage")
    eligible = np.flatnonzero(a["origin"] & b["origin"])
    query_offsets = prepared.arrays["query_offsets"]
    chosen = {}
    rng = np.random.default_rng(7319)
    counts = Counter()

    def predicted(pool, i):
        lo, hi = pool["prediction_offsets"][i:i+2]
        return pool["predictions"][lo:hi].tolist()

    for row_id in eligible:
        query = int(np.searchsorted(query_offsets, row_id, side="right") - 1)
        left, right = [{int(p["plans"][i, 0]): i for i in range(*p["event_offsets"][row_id:row_id+2])}
                       for p in arrays]
        for pos in sorted(left.keys() & right.keys()):
            idx = left[pos], right[pos]
            values = [predicted(p, i) for p, i in zip(arrays, idx, strict=True)]
            if sorted(values[0]) == sorted(values[1]):
                continue
            if not np.array_equal(a["plans"][idx[0]], b["plans"][idx[1]]):
                raise ValueError("same position has different record spans")
            counts["different_positions"] += 1
            priority = rng.random()
            if query not in chosen or priority < chosen[query][0]:
                chosen[query] = priority, int(row_id), idx, values
    if not set(chosen) <= set(map(int, ids)):
        raise ValueError("non-training query in paired pool")
    count = len(a["covered"])
    origin = np.zeros(count, dtype=np.uint8)
    for query, (_, row_id, idx, values) in chosen.items():
        origin[row_id] = 1
        row = prepared.row(query, row_id-int(query_offsets[query]))
        counts[f"label_{row.label}_queries"] += 1
        for p, i, value in zip(arrays, idx, values, strict=True):
            event = dict(zip(("start","end","lo","hi","action"), map(int,p["plans"][i]), strict=True),
                         predicted=value)
            audited = insert_events(row, [event], tok, cfg)
            if not audited.meta.get("natural_events"):
                raise ValueError("paired repair does not fit")
            audit_pair(row, audited, [event], tok)
    n = len(chosen)
    assert min(counts[f"label_{y}_queries"] for y in (0, 1)) >= 32
    event_offsets = np.concatenate(([0], np.cumsum(origin, dtype=np.int64)))
    packed = sorted(chosen.values(), key=lambda e: e[1])
    for j, (path, source) in enumerate(zip(targets, sources, strict=True)):
        plans, predictions, offsets = [], [], [0]
        for _, _, idx, values in packed:
            plans.append(arrays[j]["plans"][idx[j]])
            predictions.extend(values[j])
            offsets.append(len(predictions))
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_savez(path, plans=np.asarray(plans,dtype=np.int32).reshape(-1,5),
                     predictions=np.asarray(predictions,dtype=np.int32),
                     prediction_offsets=np.asarray(offsets,dtype=np.int64),
                     event_offsets=event_offsets, covered=a["covered"], origin=origin)
        checksum = file_sha256(path)
        scheduler.write_json(path.with_suffix(".json"), dict(
            identity=source[-1]["identity"], schema=SCHEMA, sha256=checksum,
            source_sha256=source_hashes, counts=dict(counts), unique_queries=n))
        mark_complete(path, checksum)
    # Intervals divide the start checkpoint and preserve the absolute optimizer
    # schedule. Choose the longest run below 20 mean corruptions per query.
    half = max(k for k in range(500, BASE_STEP//2 + 1, 500)
               if BASE_STEP % k == 0 and 2*k*64*.3 <= 20*n)
    receipt = dict(schema=SCHEMA, unique_queries=n, counts=dict(counts),
                   source_sha256=source_hashes, pools=list(map(str, targets)),
                   steps=2*half, mean_error_exposures=2*half*64*.3/n)
    scheduler.write_json(pool/"paired.json", receipt)
    return receipt


@dataclass
class Branch(scheduler.Job):
    pool: Path | None = None
    arm: str = ""
    resume_from: Path | None = None

    def command(self, checkpoint=None, parent=None):
        return [sys.executable, "-u", __file__, "--worker", "--pool", str(self.pool),
                "--arm", self.arm, "--config", str(self.config), "--checkpoint", str(checkpoint)]


def worker(args):
    sys.path.insert(0, str(ROOT/"studies/correction_reproduction"))
    from worker import install
    from cot_navigation.config import load_config
    from cot_navigation.data.paired_natural import PairedNaturalPool, pool_path
    from cot_navigation.data.shards import file_sha256
    from cot_navigation.training.trainer import Trainer

    cfg = load_config([args.config])
    receipt = json.loads((args.pool/"paired.json").read_text())
    assert receipt["schema"] == SCHEMA and cfg.train.max_steps == BASE_STEP+receipt["steps"]
    # The historical checkpoints store this exact length-weighting policy.
    install("matched_clean")
    trainer = Trainer(cfg, resume=str(args.checkpoint), load_correction_catalog=False)
    cfg.protocol.paired_error_style = "explicit"
    cfg.protocol.paired_max_events = 1
    cfg.protocol.mistake_rate = 0. if args.arm == "clean" else .3
    cfg.protocol.mistake_cache_root = str(args.pool / ("l9" if args.arm == "donor9" else "l6"))
    member = trainer._primary_member()
    path = pool_path(member.store, cfg, trainer.tok)
    record = json.loads(path.with_suffix(".json").read_text())
    assert record["schema"] == SCHEMA and file_sha256(path) == record["sha256"]
    member.correction_catalog = PairedNaturalPool(member.store, member.prepared_tasks, cfg, trainer.tok)
    phase = dict(arm=args.arm, start=BASE_STEP, end=cfg.train.max_steps,
                 paired=receipt, pool_sha256=record["sha256"], mistake_rate=cfg.protocol.mistake_rate,
                 learning_rate=trainer.schedule.lr_at(BASE_STEP))
    target = trainer.out/"training_phase.json"
    if target.exists() and json.loads(target.read_text()) != phase:
        raise ValueError("paired phase changed")
    scheduler.write_json(target, phase)
    trainer.fit()
    audit_test(trainer, member)


def audit_test(trainer, member):
    from cot_navigation.analysis.natural_event_audit import analyze

    predictions = trainer.out/"eval/predictions_test_last.jsonl"
    rows = [json.loads(x) for x in predictions.read_text().splitlines()]
    groups = {str(y): Counter() for y in (0,1)}
    for r in rows:
        q = r["query_id"]
        store, tok = member.store, trainer.tok
        nodes = store.node_vocab_ids(q, tok)
        adj = {nodes[u]:[nodes[v] for v in vs] for u,vs in enumerate(store.adj(q))}
        audit = analyze(r["trace_tokens"], r["pred"], adj, nodes[int(store.arrays["s_topo"][q])],
                        nodes[int(store.arrays["t_topo"][q])], tok, label=r["label"],
                        prompt_len=len(r["prompt_tokens"]), max_seq_len=trainer.raw.max_seq_len,
                        interrupted=r["cot_interrupted"])
        groups[str(r["label"])].update(n=1, trace_valid=int(audit["trace_valid"]),
            literal_valid=int(audit["literal_valid"]), first_repaired=int(audit["first_repaired"]),
            candidate_first_error=int(bool(audit["first"] and audit["first"]["field"]=="candidate")))
    scheduler.write_json(trainer.out/"eval/semantic_test_last.json", dict(
        checkpoint_step=trainer.completed, by_label=groups))


def launch(args):
    import yaml

    out, pool = args.out.resolve(), args.pool.resolve()
    with scheduler.file_lock(out/".launch.lock", blocking=False):
        receipt = json.loads((pool/"paired.json").read_text()) if (pool/"paired.json").exists() else prepare(pool)
        print("PAIRED", receipt, flush=True)
        steps = BASE_STEP + receipt["steps"]
        jobs, models = [], []
        config_root = out/"configs"
        config_root.mkdir(exist_ok=True)
        for depth in DEPTHS:
            for seed in SEEDS:
                source = HISTORICAL/f"l{depth}_p0/s{seed}"
                for arm in ARMS:
                    name = f"l{depth}_s{seed}_{arm}"
                    run = out/name
                    raw = yaml.safe_load((source/"resolved_config.yaml").read_text())
                    raw["output_dir"] = str(run)
                    train = raw["train"]
                    primary = train["scale_roots"].index(raw["data"]["root"])
                    train["scale_stage_ends"].append(steps)
                    train["scale_stage_weights"].extend(float(i==primary) for i in range(len(train["scale_roots"])))
                    train.update(max_steps=steps, save_interval=receipt["steps"]//2,
                                 eval_interval=receipt["steps"]//2, free_eval_interval=receipt["steps"]//2)
                    raw["evaluation"].update(extra_sets=[], final_checkpoints=["last"], save_trace_tokens=True)
                    raw["tracking"].update(mode="disabled",name=name)
                    path = config_root/f"{name}.yaml"
                    text = yaml.safe_dump(raw,sort_keys=False)
                    if path.exists() and path.read_text()!=text:
                        raise ValueError(f"branch config changed: {path}")
                    path.write_text(text)
                    jobs.append(Branch(name,path,[],run,steps, pool=pool, arm=arm,
                                       resume_from=source/"checkpoints/latest.pt"))
                    models.append(dict(id=name, group=f"l{depth}_{arm}", layers=depth, seed=seed,
                                       training_arm=arm, run=str(run), expected_final_step=steps))
        scheduler.write_json(out/"cohort.json",dict(schema=SCHEMA, models=models, pool=receipt))
        args.wait=True
        env={**os.environ,"OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2","TORCHINDUCTOR_COMPILE_THREADS":"2"}
        scheduler.run_jobs(args,jobs,out,args.gpus,env)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--gpus",type=int,nargs="+",default=list(range(1,8)))
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--config",type=Path)
    parser.add_argument("--checkpoint",type=Path)
    args=parser.parse_args()
    os.chdir(ROOT)
    (worker if args.worker else launch)(args)
