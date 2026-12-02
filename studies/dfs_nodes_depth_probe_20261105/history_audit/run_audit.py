"""Run the shortcut audit. Sets the GPU before torch is imported."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

STUDY = Path("/mnt/ningxuefei/yangshuo/cot-navigation-unified/studies/dfs_nodes_depth_probe_20261105")
sys.path.insert(0, str(STUDY))
sys.path.insert(0, str(STUDY / "history_audit"))

from common import checkpoint_specs, pick_gpu
from paths import AUDIT, CODE_VERSION, dump_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", default="static,frozen,train,report")
    parser.add_argument("--sizes", default="n12,n16,n24,n32")
    parser.add_argument("--specs", default="all")
    parser.add_argument("--kinds", default="linear,mlp,embedding")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    gpu = pick_gpu()
    if gpu is None:
        raise SystemExit("no GPU has 12 GiB free")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu["index"])
    dump_json(AUDIT / "device.json", {"physical_index": gpu["index"], "free_mib": gpu["free_mib"], "util": gpu["util"]})
    import torch
    from extract import prepare_device
    device = prepare_device()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sizes = tuple(args.sizes.split(","))
    specs = checkpoint_specs() if args.specs == "all" else [
        spec for spec in checkpoint_specs() if spec["id"] in set(args.specs.split(","))
    ]
    stages = set(args.stages.split(","))
    dump_json(AUDIT / "config.json", {
        "code_version": CODE_VERSION,
        "sizes": list(sizes),
        "specs": [spec["id"] for spec in specs],
        "stages": sorted(stages),
        "kinds": args.kinds.split(","),
        "gpu": gpu["index"],
        "reads": str(STUDY),
        "writes": str(AUDIT),
        "navigation_weights": "frozen",
        "original_fits": "read-only",
        "margin": 0.05,
        "max_epochs": 80,
        "no_http_server": True,
    })
    if "static" in stages:
        from stage_static import write_all
        write_all(sizes, device)
    if "frozen" in stages:
        from stage_models import build_bundle, score_identity, score_spec
        for difficulty in ("simple", "hard"):
            for size in sizes:
                bundle = build_bundle(difficulty, size, device)
                score_identity(difficulty, size, bundle, device)
                for spec in specs:
                    if spec["difficulty"] != difficulty:
                        continue
                    score_spec(spec, size, bundle, device)
                del bundle
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    if "oracle" in stages:
        from stage_models import build_bundle, refresh_oracle, refresh_oracle_identity
        for difficulty in ("simple", "hard"):
            for size in sizes:
                bundle = build_bundle(difficulty, size, device)
                refresh_oracle_identity(difficulty, size, bundle, device)
                for spec in specs:
                    if spec["difficulty"] != difficulty:
                        continue
                    refresh_oracle(spec, size, bundle, device)
                del bundle
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    if "train" in stages:
        from stage_train import run
        run(specs, sizes, device, tuple(args.kinds.split(",")))
    if "report" in stages:
        from report_audit import write
        from html_audit import write as write_html
        from paths import load_json
        write(allow_partial=args.allow_partial)
        write_html()
        status = load_json(AUDIT / "report_status.json")
        if status["missing"] and not args.allow_partial:
            raise SystemExit(f"{len(status['missing'])} audit outputs are missing")


if __name__ == "__main__":
    main()
