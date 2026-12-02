"""Stagewise explicit DFS correction with reciprocal same-depth donors."""
import argparse
from collections import Counter
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cot_navigation.experiments import scheduler

STUDY = Path(__file__).resolve()
TEMPLATE = ROOT / "configs/generated/correction_paired_natural/dfs_paired_matched400k_s0123_20261104"
ARMS = ("own", "foreign", "clean")
DEPTHS = (6, 9)
SEEDS = range(4)
PHASE_STEPS = 50_000
MINING_QUERIES = 8192
POOL_POLICY = "donor_union_v1"
CONTROLS = (
    "Reciprocal 0↔1 and 2↔3 midpoints from the own arm after the shared first half. "
    "Union of donor-eligible rows with shared coordinates across arms: three of each "
    "ten exposures draw from each donor, and four draw from ordinary training rows. "
    "Each correction arm corrupts only its assigned donor slots; the clean arm corrupts none."
)


@dataclass
class DonorUnion:
    catalogs: tuple
    active_donor: int | None

    def for_exposure(self, role):
        donor = role // 3
        return self.catalogs[donor], donor == self.active_donor


@dataclass
class StudyJob(scheduler.Job):
    worker_args: tuple[str, ...] = ()
    completion_receipt: Path | None = None
    resume_from: Path | None = None

    def command(self, checkpoint=None, parent=None):
        command = [sys.executable, str(STUDY), *self.worker_args, "--config", str(self.config)]
        if checkpoint is not None:
            command += ["--checkpoint", str(checkpoint)]
        return command


def train(args):
    from cot_navigation.config import dump_config, load_config
    from cot_navigation.data.paired_natural import PairedNaturalPool, pool_path
    from cot_navigation.data.shards import file_sha256, load_json
    from cot_navigation.training.trainer import Trainer

    cfg = load_config([args.config])
    start = args.end - PHASE_STEPS
    phase = start // PHASE_STEPS
    mixed = phase % 2 == 1
    if mixed != (args.pool is not None):
        raise ValueError("only second-half segments use a donor pool")
    if mixed:
        receipt = load_json(args.pool.parent / "complete.json")
        if (receipt["step"] != start or receipt["depth"] != cfg.model.layers
                or receipt.get("policy") != POOL_POLICY):
            raise ValueError("donor pool was mined at a different depth or step")
    trainer = Trainer(cfg, resume=args.checkpoint, load_correction_catalog=False)
    if not start <= trainer.completed <= args.end:
        raise ValueError(f"checkpoint at {trainer.completed} outside segment [{start}, {args.end}]")
    provenance = dict(start=start, end=args.end, arm=args.arm, seed=cfg.train.model_seed,
                      error_rate=0., pools={})
    if mixed:
        cfg.protocol.mistake_cache_root = str(args.pool)
        expected_seed = cfg.train.model_seed ^ (args.arm == "foreign")
        pair = expected_seed & ~1
        if args.pool.name != f"s{expected_seed}":
            raise ValueError(f"wrong donor directory for {args.arm}: {args.pool}")
        provenance["pool_policy"] = POOL_POLICY
        stage = phase // 2
        width = len(trainer.scale_members)
        weights = cfg.train.scale_stage_weights[stage*width:(stage+1)*width]
        for member, weight in zip(trainer.scale_members, weights, strict=True):
            if weight:
                catalogs, reports = [], []
                for seed in (pair, pair + 1):
                    donor_cfg = replace(cfg, protocol=replace(
                        cfg.protocol, mistake_cache_root=str(args.pool.parent / f"s{seed}")))
                    path = pool_path(member.store, donor_cfg, trainer.tok)
                    report = load_json(path.with_suffix(".json"))
                    if (report["selected_donor_seed"] != seed or report.get("policy") != POOL_POLICY
                            or file_sha256(path) != report["sha256"]):
                        raise ValueError(f"donor pool identity/checksum mismatch: {path}")
                    catalogs.append(PairedNaturalPool(member.store, member.prepared_tasks, donor_cfg, trainer.tok))
                    reports.append(dict(path=str(path), **report))
                active = None if args.arm == "clean" else expected_seed - pair
                member.correction_catalog = DonorUnion(tuple(catalogs), active)
                provenance["pools"][member.root] = reports
        cfg.protocol.mistake_rate = 0. if args.arm == "clean" else .3
        provenance["error_rate"] = cfg.protocol.mistake_rate
    else:
        cfg.protocol.paired_pool_fraction = 0.
    phase_file = trainer.out / "training_phase.json"
    if phase_file.exists() and load_json(phase_file) != provenance:
        raise ValueError("phase data changed since initialization")
    scheduler.write_json(phase_file, provenance)
    (trainer.out / "resolved_config.yaml").write_text(dump_config(cfg))
    trainer.fit(stop_at=args.end)


def mine(args):
    import numpy as np
    import torch
    from cot_navigation.config import load_config
    from cot_navigation.data.dataset import ContextStore
    from cot_navigation.data.mine_natural_candidates import complete_fields
    from cot_navigation.data.mistakes import records
    from cot_navigation.data.natural_mistakes import describe_error
    from cot_navigation.data.paired_natural import identity, insert_events, pool_path
    from cot_navigation.data.scale_prepared import ScalePreparedRows
    from cot_navigation.data.shards import atomic_savez, file_sha256, load_json, mark_complete
    from cot_navigation.evaluation.sampling import stratified_ids
    from cot_navigation.models.compiled_inference import CompiledInference
    from cot_navigation.models.transformer import build_model
    from cot_navigation.protocols.tokenizer import Tokenizer
    from cot_navigation.training.checkpoint import load_checkpoint

    torch.set_num_threads(2)
    cfg = load_config([args.config])
    tok = Tokenizer.from_config(cfg)
    seeds = (args.pair, args.pair + 1)
    models, donors = [], []
    for seed, path in zip(seeds, args.donors, strict=True):
        blob = load_checkpoint(path, map_location="cpu")
        phase = load_json(path.parents[1] / "training_phase.json")
        if (blob["step"] != args.end or blob["arch"]["vocab_hash"] != tok.hash()
                or phase["seed"] != seed or phase["end"] != args.end
                or phase["arm"] != ("shared" if args.end == PHASE_STEPS else "own")):
            raise ValueError(f"wrong donor step, seed or vocabulary: {path}")
        model = build_model(cfg.model, len(tok), pad_id=tok.pad).cuda().eval()
        model.load_state_dict(blob["model"])
        models.append(CompiledInference(model).eval())
        donors.append(dict(seed=seed, path=str(path), step=args.end, sha256=file_sha256(path)))
    width = len(cfg.train.scale_roots)
    stage = (args.end - 1) // (2 * PHASE_STEPS)
    for scale, weight in enumerate(cfg.train.scale_stage_weights[stage*width:(stage+1)*width]):
        if not weight:
            continue
        source = ContextStore(cfg.train.scale_roots[scale])
        prepared = ScalePreparedRows(source, cfg, tok)
        ids = stratified_ids(source.indices("train"), source.arrays["shape_id"],
                             source.arrays["distance"], source.arrays["label"], 0, 7319)
        selected, counts = ({}, {}), Counter()
        eligibility = [f"donor_{donor}_eligible_label_{label}" for donor in range(2) for label in (0, 1)]
        covered = np.zeros(len(prepared.arrays["fields"]), dtype=np.bool_)
        for begin in range(0, len(ids), 128):
            contexts, rows = [], {}
            for index in ids[begin:begin+128]:
                variant = int(np.random.default_rng(7319 + index).integers(prepared.variants(index)))
                row = prepared.row(index, variant)
                row_id = int(prepared.arrays["query_offsets"][index]) + variant
                covered[row_id] = True
                rows[row_id] = row
                for record in records(row, tok):
                    lo, hi = record["spans"]["cands"]
                    event = dict(start=record["start"], end=record["end"], lo=lo, hi=hi,
                                 action=record["action_start"])
                    contexts.append((row_id, event, row.tokens[:lo], record["cands"]))
            contexts.sort(key=lambda case: len(case[2]))
            choices = ({}, {})
            for offset in range(0, len(contexts), 32):
                batch = contexts[offset:offset+32]
                prompts = [case[2] for case in batch]
                first, second = [complete_fields(model, prompts, tok, cap=cfg.model.max_seq_len)
                                 for model in models]
                for (row_id, event, _, correct), a, b in zip(batch, first, second, strict=True):
                    counts["fields"] += 1
                    eligible = []
                    for donor, (pred, reason) in enumerate((a, b)):
                        if reason != "closed" or describe_error(correct, pred, (), ()) is None:
                            continue
                        counts[f"donor_{donor}_errors"] += 1
                        candidate = dict(event, predicted=pred)
                        if not insert_events(rows[row_id], [candidate], tok, cfg).meta.get("natural_events"):
                            continue
                        eligible.append(donor)
                        old = choices[donor].get(row_id)
                        if old is None or candidate["start"] < old["start"]:
                            choices[donor][row_id] = candidate
                    if len(eligible) == 2:
                        counts["shared_fields"] += 1
                        counts["shared_fields_different"] += a[0] != b[0]
            for donor, events in enumerate(choices):
                selected[donor].update(events)
                for row_id in events:
                    counts[f"donor_{donor}_eligible_label_{rows[row_id].label}"] += 1
            common = choices[0].keys() & choices[1].keys()
            counts["union_rows"] += len(choices[0].keys() | choices[1].keys())
            counts["shared_rows"] += len(common)
            counts["shared_rows_same_selected_error"] += sum(choices[0][i] == choices[1][i] for i in common)
            counts["queries"] += len(rows)
            if counts["queries"] % 1024 == 0:
                print(f"scale {scale} {dict(counts)}", flush=True)
            if counts["queries"] >= MINING_QUERIES and min(counts[key] for key in eligibility) >= 32:
                break
        if min(counts[key] for key in eligibility) < 32:
            raise RuntimeError(f"fewer than 32 eligible rows for a donor/label at scale {scale}: {counts}")

        for donor_idx, seed in enumerate(seeds):
            events = selected[donor_idx]
            origin = np.zeros(len(covered), dtype=np.uint8)
            origin[list(events)] = 1
            event_offsets = np.concatenate(([0], np.cumsum(origin, dtype=np.int64)))
            cfg.protocol.mistake_cache_root = str(args.pool / f"s{seed}")
            target = pool_path(source, cfg, tok)
            plans, predictions, prediction_offsets = [], [], [0]
            for _, event in sorted(events.items()):
                plans.append([event[key] for key in ("start", "end", "lo", "hi", "action")])
                predictions.extend(event["predicted"])
                prediction_offsets.append(len(predictions))
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic_savez(target, plans=np.asarray(plans, dtype=np.int32).reshape(-1, 5),
                         predictions=np.asarray(predictions, dtype=np.int32),
                         prediction_offsets=np.asarray(prediction_offsets, dtype=np.int64),
                         event_offsets=event_offsets, covered=covered, origin=origin)
            digest = file_sha256(target)
            scheduler.write_json(target.with_suffix(".json"), dict(
                identity=identity(source, cfg, tok), donors=donors, selected_donor_seed=seed,
                statistics=dict(counts), sha256=digest, artificial_fraction=0., policy=POOL_POLICY))
            mark_complete(target, digest)
        print(f"Packed scale {scale} {dict(counts)}", flush=True)
    scheduler.write_json(args.pool / "complete.json", dict(
        depth=cfg.model.layers, step=args.end, donors=donors, policy=POOL_POLICY))


def plan(output, config_root, write):
    import yaml

    stages, models = [], []
    for phase in range(8):
        end = (phase + 1) * PHASE_STEPS
        mixed = phase % 2 == 1
        jobs = []
        for depth in DEPTHS:
            for seed in SEEDS:
                for arm in (ARMS if phase else ("shared",)):
                    run = output / f"p{phase+1}" / f"l{depth}" / f"s{seed}" / arm
                    config = config_root / f"p{phase+1}_l{depth}_s{seed}_{arm}.yaml"
                    template = TEMPLATE / f"l{depth}_p30_s{seed}.yaml"
                    cfg = yaml.safe_load(template.read_text())
                    cfg["output_dir"] = str(run)
                    # The checkpoint compatibility snapshot is constant across
                    # segments; the runtime mixture is recorded in training_phase.json.
                    cfg["protocol"].update(mistake_rate=0., paired_max_events=1)
                    cfg["tracking"].update(mode="disabled", name=str(run.relative_to(output)))
                    cfg["train"].update(eval_interval=25000, free_eval_interval=25000)
                    if end != 400000:
                        cfg["evaluation"]["final_checkpoints"] = []
                    if write:
                        config.write_text(yaml.safe_dump(cfg, sort_keys=False))
                    command = ["train", "--end", str(end), "--arm", arm]
                    if mixed:
                        donor = seed ^ 1 if arm == "foreign" else seed
                        command += ["--pool", str(output / "mining" / f"step{end-PHASE_STEPS}" /
                                                  f"l{depth}_pair{seed//2}" / f"s{donor}")]
                    parent = None if not phase else output / f"p{phase}" / f"l{depth}" / f"s{seed}" / (
                        "shared" if phase == 1 else arm) / "checkpoints/latest.pt"
                    jobs.append(StudyJob(f"p{phase+1}_l{depth}_s{seed}_{arm}", config, [], run, end,
                                         worker_args=tuple(command), resume_from=parent))
                    if end == 400000:
                        models.append(dict(id=f"dfs_state_l{depth}_{arm}_s{seed}", group=f"l{depth}_{arm}",
                                           layers=depth, seed=seed, error_rate=.3 if arm != "clean" else 0.,
                                           training_arm=arm, run=str(run), expected_final_step=end))
        if mixed:
            mining = []
            for depth in DEPTHS:
                for pair in (0, 2):
                    step = end - PHASE_STEPS
                    work = output / "mining" / f"step{step}" / f"l{depth}_pair{pair//2}"
                    donor_runs = [output / f"p{phase}" / f"l{depth}" / f"s{s}" /
                                  ("shared" if phase == 1 else "own") / "checkpoints/latest.pt"
                                  for s in (pair, pair+1)]
                    command = ("mine", "--end", str(step), "--pair", str(pair), "--pool", str(work),
                               "--donors", *map(str, donor_runs))
                    mining.append(StudyJob(f"mine{step}_l{depth}_pair{pair//2}",
                                           TEMPLATE / f"l{depth}_p30_s{pair}.yaml", [], work, step,
                                           worker_args=command, completion_receipt=work / "complete.json"))
            stages.append(mining)
        stages.append(jobs)
    return stages, models


def launch(args):
    output = ROOT / "outputs/correction_donor_matching" / args.run_name
    config_root = ROOT / "configs/generated/correction_donor_matching" / args.run_name
    if not args.resume and output.exists():
        raise ValueError(f"run already exists: {output}")
    config_root.mkdir(parents=True, exist_ok=True)
    with scheduler.file_lock(output / ".launch.lock", blocking=False):
        stages, models = plan(output, config_root, write=not args.resume)
        plan_path = output / "launch_plan.json"
        record = [[dict(name=j.name, command=j.command(j.resume_from), end=j.steps)
                   for j in jobs] for jobs in stages]
        if args.resume:
            if json.loads(plan_path.read_text()) != record:
                raise ValueError("continuation differs from original plan")
        else:
            scheduler.write_json(plan_path, record)
            scheduler.write_json(output / "cohort.json", dict(
                schema="navigation_training_cohort_v1", cohort=args.run_name, models=models,
                controls=CONTROLS, pool_policy=POOL_POLICY,
                stage_ends=[100000, 200000, 300000, 400000], donor_steps=[50000, 150000, 250000, 350000]))
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "2",
               "MKL_NUM_THREADS": "2", "TORCHINDUCTOR_COMPILE_THREADS": "2"}
        args.wait = True
        for wave, jobs in enumerate(stages, 1):
            print(f"Wave {wave}/{len(stages)}: {len(jobs)} jobs", flush=True)
            scheduler.run_jobs(args, jobs, output, args.gpus, env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("launch")
    start.add_argument("--run-name", required=True)
    start.add_argument("--resume", action="store_true")
    start.add_argument("--gpus", type=int, nargs="+", default=list(range(8)))
    for name in ("train", "mine"):
        worker = sub.add_parser(name)
        worker.add_argument("--config", type=Path, required=True)
        worker.add_argument("--end", type=int, required=True)
        worker.add_argument("--pool", type=Path)
        if name == "train":
            worker.add_argument("--arm", choices=(*ARMS, "shared"), required=True)
            worker.add_argument("--checkpoint")
        else:
            worker.add_argument("--pair", type=int, choices=(0, 2), required=True)
            worker.add_argument("--donors", type=Path, nargs=2, required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    {"launch": launch, "train": train, "mine": mine}[args.command](args)


if __name__ == "__main__":
    main()
