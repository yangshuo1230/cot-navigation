"""Replicate the original matched pairs and extend stage four to 1M."""
import argparse
import json
import os
import sys
from pathlib import Path

import yaml

from run import ROOT, P, Job, file_sha256, load_config, scheduler, sources


STEPS = 1_000_000
SAVE_INTERVAL = 200_000
SEEDS = range(4, 12)
TEMPLATES = {
    6: ("dfs_paired_matched400k_s0123_20261104", "p30"),
    9: ("dfs_implicit_revisit400k_s0123_20261107", "p30_implicit"),
}


def build(name):
    base = Path("configs/generated/correction_paired_natural")
    generated = base / name
    generated.mkdir(parents=True, exist_ok=True)
    output = ROOT / "outputs/correction_paired_natural/launches" / name
    jobs, template_hashes = [], {}
    for depth, (cohort, correction) in TEMPLATES.items():
        for seed in SEEDS:
            for group in ("p0", correction):
                template = base / cohort / f"l{depth}_{group}_s0.yaml"
                template_hashes[str(template)] = file_sha256(template)
                cfg = yaml.safe_load(template.read_text())
                assert cfg["train"]["max_steps"] == 400_000
                assert cfg["train"]["scale_stage_ends"] == [100_000, 200_000, 300_000, 400_000]
                assert cfg["train"]["min_lr"] == 1e-4
                job_name = f"dfs_state/l{depth}_{group}/s{seed}"
                arm = "matched_clean" if group == "p0" else "correction"
                cfg["output_dir"] = str(output / job_name)
                cfg["train"].update(model_seed=seed, max_steps=STEPS, lr_decay_steps=400_000,
                                    save_interval=SAVE_INTERVAL, keep_last=5)
                cfg["train"]["scale_stage_ends"][-1] = STEPS
                cfg["tracking"].update(mode="disabled", group=name, name=f"{name}/{job_name}",
                                       variant=arm, notes=f"1M matched replication of {cohort}")
                path = generated / f"l{depth}_{group}_s{seed}.yaml"
                content = yaml.safe_dump(cfg, sort_keys=False)
                if path.exists():
                    assert path.read_text() == content, f"Config changed: {path}"
                else:
                    path.write_text(content)
                load_config([path])
                jobs.append(Job(job_name, path.resolve(), [], output / job_name, STEPS, arm=arm))
    return output, jobs, template_hashes


def audit(jobs):
    import torch
    from cot_navigation.models.transformer import build_model
    from cot_navigation.protocols.tokenizer import Tokenizer
    from cot_navigation.training.schedule import WarmupCosine
    from paired_audit import audit_pools
    from worker import weight_hash

    torch.set_num_threads(2)
    pools, models, initial = [], [], {}
    for job in jobs:
        cfg = load_config([job.config])
        tok = Tokenizer.from_config(cfg)
        key = (cfg.model.layers, cfg.train.model_seed)
        torch.manual_seed(cfg.train.model_seed)
        model = build_model(cfg.model, len(tok), pad_id=tok.pad)
        digest = weight_hash(model)
        assert initial.setdefault(key, digest) == digest
        if cfg.train.model_seed == SEEDS.start and job.arm == "matched_clean":
            pools.extend(audit_pools(cfg, tok))
        schedule = WarmupCosine(None, cfg.train.warmup_steps, cfg.train.lr_decay_steps,
                                cfg.train.lr, cfg.train.min_lr)
        original = WarmupCosine(None, cfg.train.warmup_steps, 400_000,
                                cfg.train.lr, cfg.train.min_lr)
        assert all(schedule.lr_at(i) == original.lr_at(i) for i in (0, 100_000, 399_999))
        assert schedule.lr_at(400_000) == schedule.lr_at(STEPS) == 1e-4
        models.append(dict(id=job.name.replace("/", "_"), group=job.name.split("/")[1],
                           layers=cfg.model.layers, seed=cfg.train.model_seed,
                           training_arm=job.arm, error_rate=cfg.protocol.mistake_rate,
                           error_style=cfg.protocol.paired_error_style,
                           run=str(job.output), expected_final_step=STEPS, initial_sha256=digest))
    assert len(jobs) == 32 and len(initial) == 16
    return pools, models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="dfs_explicit6_implicit9_1m_s04to11_20261108")
    parser.add_argument("--gpus", type=int, nargs="+", default=list(range(8)))
    for flag in ("launch", "background", "wait", "resume"):
        parser.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    output, jobs, templates = build(args.run_name)
    receipt_path = output.parent / f"{output.name}.prepared.json"
    plan = scheduler.plan_record(jobs)
    hashes = {**sources(), **templates, str(Path(__file__).relative_to(ROOT)): file_sha256(Path(__file__))}

    def verify(*_):
        receipt = json.loads(receipt_path.read_text())
        assert receipt["jobs"] == plan and receipt["source_hashes"] == hashes
        for pool in receipt["pools"]:
            assert file_sha256(Path(pool["path"])) == pool["sha256"]

    if not args.launch:
        pools, models = audit(jobs)
        output.parent.mkdir(parents=True, exist_ok=True)
        scheduler.write_json(receipt_path, dict(jobs=plan, source_hashes=hashes, pools=pools))
        scheduler.write_json(P / "cohorts" / f"{output.name}.json", dict(
            schema="navigation_training_cohort_v1", cohort=output.name, status="prepared",
            exposure_seed=0, error_seed=0, stage_ends=[100_000, 200_000, 300_000, STEPS],
            lr_decay_steps=400_000, checkpoint_steps=list(range(SAVE_INTERVAL, STEPS + 1, SAVE_INTERVAL)),
            controls="Matched exposure within each depth and its historical pool",
            evaluations="Existing frozen mixed final tests, 512 queries per graph", models=models))
    else:
        verify()
    args.dry_run = not args.launch
    return scheduler.execute(args, output, jobs, sys.argv[1:], script_path=Path(__file__),
                             data_preparer=verify)


if __name__ == "__main__":
    raise SystemExit(main())
