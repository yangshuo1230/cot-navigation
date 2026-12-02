"""Repeat the historical explicit 400k matched experiment with the 9-layer pool."""
import argparse
import json
import os
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"studies/correction_reproduction")]

from cot_navigation.config import load_config
from cot_navigation.data.shards import file_sha256
from cot_navigation.experiments import scheduler
from suite import Job

OLD = "dfs_paired_matched400k_s0123_20261104"
NEW = "dfs_paired_matched400k_l9donor_s0123_20261109"
OLD_POOL = "data/natural_correction/paired_natural_full_20261104"
NEW_POOL = "data/natural_correction/paired_natural_l9_original_recipe_20261109"
LAUNCHES = ROOT/"outputs/correction_paired_natural/launches"
STEPS = 400000


def prepare(args):
    from cot_navigation.data.dataset import ContextStore
    from cot_navigation.data.paired_natural import identity, pool_path
    from cot_navigation.data.shards import is_complete
    from cot_navigation.protocols.tokenizer import Tokenizer

    out = LAUNCHES/NEW
    generated = ROOT/"configs/generated/correction_paired_natural"/NEW
    generated.mkdir(parents=True, exist_ok=True)
    jobs, models, history = [], [], []
    pools = {}
    for depth in (6,9):
        for seed in range(4):
            for rate,arm in ((0,"matched_clean"),(30,"correction")):
                name=f"dfs_state/l{depth}_p{rate}/s{seed}"
                old=LAUNCHES/OLD/name
                template=old/"resolved_config.yaml"
                data=yaml.safe_load(template.read_text())
                assert data["model"]["layers"]==depth and data["train"]["model_seed"]==seed
                assert data["train"]["max_steps"]==STEPS
                assert data["train"]["scale_stage_ends"]==[100000,200000,300000,400000]
                protocol=data["protocol"]
                assert protocol["mistake_cache_root"]==OLD_POOL
                assert protocol["mistake_rate"]==rate/100 and protocol["paired_pool_fraction"]==.6
                assert protocol["paired_matched_sampling"] and not protocol["mistake_mask_errors"]
                assert protocol.get("paired_max_events",0)==0
                assert protocol.get("paired_error_style","explicit")=="explicit"
                old_test=old/"eval/free_test_last.json"
                assert json.loads(old_test.read_text())["checkpoint_step"]==STEPS
                checkpoint=old/"checkpoints/latest.pt"
                assert checkpoint.is_file()
                history.append(dict(run=str(old),checkpoint_sha256=file_sha256(checkpoint),
                                    config_sha256=file_sha256(template), final_report_sha256=file_sha256(old_test)))
                destination=out/name
                data["output_dir"]=str(destination)
                protocol["mistake_cache_root"]=NEW_POOL
                data["tracking"].update(mode="disabled",name=f"{NEW}/{name}",group=NEW,variant=arm)
                path=generated/f"l{depth}_p{rate}_s{seed}.yaml"
                content=yaml.safe_dump(data,sort_keys=False)
                if path.exists() and path.read_text()!=content:
                    raise ValueError(f"prepared config differs: {path}")
                path.write_text(content)
                cfg=load_config([path])
                if not pools:
                    tok=Tokenizer.from_config(cfg)
                    for root in cfg.train.scale_roots:
                        store=ContextStore(root)
                        pool=pool_path(store,cfg,tok)
                        report=json.loads(pool.with_suffix(".json").read_text())
                        assert is_complete(pool) and report["identity"]==identity(store,cfg,tok)
                        assert pool.with_suffix(".npz.complete").read_text().strip()==file_sha256(pool)
                        assert report["artificial_fraction"]==0.
                        assert report["statistics"]["train_queries"]==50000
                        assert report["statistics"]["train_variants"]==200000
                        assert [d["step"] for d in report["donors"]]==[155000,200000]
                        pools[root]=dict(path=str(pool),sha256=file_sha256(pool))
                jobs.append(Job(name,path,[],destination,STEPS,arm=arm))
                models.append(dict(id=name.replace("/","_"),group=f"l{depth}_p{rate}",
                    layers=depth,seed=seed,error_rate=rate/100,training_arm=arm,
                    donor_depth=9,run=str(destination),expected_final_step=STEPS))
    assert len(jobs)==16 and len(pools)==6
    receipt=dict(schema="navigation_training_cohort_v1",cohort=NEW,models=models,
                 donor_pool=pools,historical_comparison=history,
                 controls="Original explicit 400k recipe. New 9-layer pool, with its own matched-clean control.")
    cohort=ROOT/"studies/correction_all_positions_grid/cohorts"/f"{NEW}.json"
    if cohort.exists() and json.loads(cohort.read_text())!=receipt:
        raise ValueError("cohort provenance changed")
    scheduler.write_json(cohort,receipt)
    return out,jobs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name",choices=[NEW],default=NEW)
    parser.add_argument("--gpus",type=int,nargs="+",default=list(range(8)))
    parser.add_argument("--background",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--launch",action="store_true")
    args=parser.parse_args()
    os.chdir(ROOT)
    args.wait=True
    args.dry_run=not args.launch
    out,jobs=prepare(args)
    return scheduler.execute(args,out,jobs,sys.argv[1:],script_path=Path(__file__),
                             data_preparer=lambda *_: None)


if __name__=="__main__":
    raise SystemExit(main())
