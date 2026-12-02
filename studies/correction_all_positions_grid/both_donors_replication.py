"""Replicate both original-recipe donor pools on four new initialization seeds."""
import argparse
import json
import os
from pathlib import Path
import sys

import yaml

from l9_donor_replication import (
    ROOT, OLD, LAUNCHES, OLD_POOL, NEW_POOL, STEPS, Job, file_sha256, load_config, scheduler,
)

NAME = "dfs_paired_matched400k_bothdonors_s4567_20261110"


def prepare():
    from cot_navigation.data.dataset import ContextStore
    from cot_navigation.data.paired_natural import identity, pool_path
    from cot_navigation.data.shards import is_complete
    from cot_navigation.protocols.tokenizer import Tokenizer

    out = LAUNCHES/NAME
    generated = ROOT/"configs/generated/correction_paired_natural"/NAME
    generated.mkdir(parents=True, exist_ok=True)
    models, jobs, pools = [], [], {}
    for depth in (6,9):
        for donor, root, checkpoints in ((6,OLD_POOL,[185000,200000]), (9,NEW_POOL,[155000,200000])):
            for seed in range(4,8):
                for rate,arm in ((0,"matched_clean"),(30,"correction")):
                    template = LAUNCHES/OLD/f"dfs_state/l{depth}_p{rate}/s0/resolved_config.yaml"
                    raw = yaml.safe_load(template.read_text())
                    assert raw["model"]["layers"]==depth and raw["train"]["max_steps"]==STEPS
                    assert raw["train"]["scale_stage_ends"]==[100000,200000,300000,400000]
                    q=raw["protocol"]
                    assert q["mistake_cache_root"]==OLD_POOL and q["mistake_rate"]==rate/100
                    assert q["paired_matched_sampling"] and q["paired_pool_fraction"]==.6
                    assert not q["mistake_mask_errors"] and not q.get("paired_max_events",0)
                    assert q.get("paired_error_style","explicit")=="explicit"
                    name=f"dfs_state/donor{donor}_l{depth}_p{rate}/s{seed}"
                    destination=out/name
                    raw["output_dir"]=str(destination)
                    raw["train"]["model_seed"]=seed
                    q["mistake_cache_root"]=root
                    raw["tracking"].update(mode="disabled",name=f"{NAME}/{name}",group=NAME,variant=arm)
                    path=generated/f"donor{donor}_l{depth}_p{rate}_s{seed}.yaml"
                    content=yaml.safe_dump(raw,sort_keys=False)
                    if path.exists() and path.read_text()!=content:
                        raise ValueError(f"prepared config differs: {path}")
                    path.write_text(content)
                    cfg=load_config([path])
                    if str(donor) not in pools:
                        tok=Tokenizer.from_config(cfg)
                        receipt=[]
                        for scale in cfg.train.scale_roots:
                            store=ContextStore(scale)
                            pool=pool_path(store,cfg,tok)
                            report=json.loads(pool.with_suffix(".json").read_text())
                            checksum=file_sha256(pool)
                            assert is_complete(pool) and report["identity"]==identity(store,cfg,tok)
                            assert pool.with_suffix(".npz.complete").read_text().strip()==checksum
                            assert report["artificial_fraction"]==0.
                            assert report["statistics"]["train_queries"]==50000
                            assert [d["step"] for d in report["donors"]]==checkpoints
                            receipt.append(dict(path=str(pool),sha256=checksum))
                        pools[str(donor)]=receipt
                    jobs.append(Job(name,path,[],destination,STEPS,arm=arm))
                    models.append(dict(id=name.replace("/","_"),group=f"donor{donor}_l{depth}_p{rate}",
                        layers=depth,seed=seed,error_rate=rate/100,training_arm=arm,
                        donor_depth=donor,run=str(destination),expected_final_step=STEPS,
                        historical_template_sha256=file_sha256(template)))
    assert len(jobs)==32 and all(len(p)==6 for p in pools.values())
    receipt=dict(schema="navigation_training_cohort_v1",cohort=NAME,models=models,donor_pools=pools,
        controls="Original explicit 400k recipe, paired clean per donor pool, initialization seeds 4–7.")
    cohort=ROOT/"studies/correction_all_positions_grid/cohorts"/f"{NAME}.json"
    if cohort.exists() and json.loads(cohort.read_text())!=receipt:
        raise ValueError("cohort provenance changed")
    scheduler.write_json(cohort,receipt)
    return out,jobs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name",choices=[NAME],default=NAME)
    p.add_argument("--gpus",type=int,nargs="+",default=list(range(8)))
    for flag in ("launch","background","resume"):
        p.add_argument("--"+flag,action="store_true")
    args=p.parse_args()
    args.wait=True
    args.dry_run=not args.launch
    os.chdir(ROOT)
    out,jobs=prepare()
    return scheduler.execute(args,out,jobs,sys.argv[1:],script_path=Path(__file__),
                             data_preparer=lambda *_: None)


if __name__=="__main__":
    raise SystemExit(main())
