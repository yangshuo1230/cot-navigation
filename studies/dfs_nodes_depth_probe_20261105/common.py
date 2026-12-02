"""Shared paths and checkpoint list. Does not import torch."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/mnt/ningxuefei/yangshuo/cot-navigation-unified")
sys.path.insert(0, str(ROOT / "src"))
STUDY = ROOT / "studies/dfs_nodes_depth_probe_20261105"
SWEEP = ROOT / "outputs/depth_sweep_4096_20261101"
CODE_VERSION = "dfs-depth-probe-v1"
SEED = 20261105
VARIANTS = 4
OUT_DIM = 256
PRIMARY_SIZES = ("n12", "n16", "n24")
EXTENSION_SIZES = ("n32", "n64", "n100")
BASE_QUOTA = {"train": 256, "val": 64, "test": 64}
DOUBLE_QUOTA = {"train": 512, "val": 128, "test": 128}
MIN_TEST_MULTI = 30
SPLIT_CODE = {"train": 0, "val": 1, "test": 2}

SIZES = {
    "simple": {
        "n12": "data/scale_v1/context_l3w4_n12_m18_train50000_s0",
        "n16": "data/scale_v1/context_l4w4_n16_m24_train50000_s0",
        "n24": "data/scale_v1/context_l4w6_n24_m36_train50000_s0",
        "n32": "data/scale_v1/context_l4w8_n32_m48_train50000_s0",
        "n64": "data/scale_v1/context_l8w8_n64_m96_train50000_s0",
        "n100": "data/scale_v1/context_l10w10_n100_m150_train50000_s0",
    },
    "hard": {
        "n12": "data/hard_dag_v1/context_r3b4_n12_m24_train50000_s0",
        "n16": "data/hard_dag_v1/context_r4b4_n16_m32_train50000_s0",
        "n24": "data/hard_dag_v1/context_r4b6_n24_m48_train50000_s0",
        "n32": "data/hard_dag_v1/context_r4b8_n32_m64_train50000_s0",
        "n64": "data/hard_dag_v1/context_r8b8_n64_m128_train50000_s0",
        "n100": "data/hard_dag_v1/context_r10b10_n100_m200_train50000_s0",
    },
}

CONFIG_RUN = {
    "simple": SWEEP / "simple/dfs_nodes/L3/s0/resolved_config.yaml",
    "hard": SWEEP / "hard/dfs_nodes/L3/s0/resolved_config.yaml",
}

SET_TASKS = (
    "stack_set",
    "visited",
    "search_ancestors",
    "out_neighbors",
    "out_neighbors_open",
    "parent_out",
    "parent_open",
    "dag_ancestors",
)
TASKS = SET_TASKS + ("parent_next",)
PHASES = ("down", "backtrack_1", "backtrack_multi", "found", "exhaust")
SLICES = ("all", "down", "backtrack_1", "backtrack_multi", "found", "exhaust", "parent_active")
SPLITS = ("val", "test")
METRIC_NAMES = (
    "auroc",
    "auprc",
    "positive_rate",
    "precision",
    "recall",
    "f1",
    "exact",
    "size_error",
    "topk_exact",
    "threshold",
    "n_positions",
    "n_queries",
    "top1",
)
PROBE_INITS = 3
LINEAR_LR = 5e-2
LINEAR_WD = 0.1
MLP_LR = 1e-3
MLP_WD = 1e-3
MLP_HIDDEN = 64
MLP_DROPOUT = 0.1
# Forty full-batch steps at the specified MLP learning rate left a separable
# problem at AUROC 0.917 while the loss was still falling. The cap is 80 so
# the fixed MLP can pass the separable check. Learning rate, width, dropout
# and weight decay stay as specified, and patience is still 8.
MAX_EPOCHS = 80
PATIENCE = 8


def checkpoint_specs():
    """Nineteen frozen forwards. Hard's latest point is the same 1,000,000-step file."""

    specs = []
    for layers in (3, 6, 9, 12):
        for seed in (0, 1):
            specs.append({
                "id": f"hard_L{layers}_s{seed}_matched",
                "difficulty": "hard",
                "layers": layers,
                "model_seed": seed,
                "budget": "matched",
                "step": 1_000_000,
                "role": "depth",
                "rel": f"hard/dfs_nodes/L{layers}/s{seed}/checkpoints/step_01000000.pt",
            })
    for layers in (3, 6, 9, 12):
        specs.append({
            "id": f"simple_L{layers}_s0_matched",
            "difficulty": "simple",
            "layers": layers,
            "model_seed": 0,
            "budget": "matched",
            "step": 600_000,
            "role": "depth",
            "rel": f"simple/dfs_nodes/L{layers}/s0/checkpoints/stage_00600000.pt",
        })
    specs.append({
        "id": "simple_L3_s1_matched",
        "difficulty": "simple",
        "layers": 3,
        "model_seed": 1,
        "budget": "matched",
        "step": 600_000,
        "role": "seed_only",
        "rel": "simple/dfs_nodes/L3/s1/checkpoints/stage_00600000.pt",
    })
    latest = (
        (3, 0, 1_000_000, "step_01000000.pt"),
        (3, 1, 1_000_000, "step_01000000.pt"),
        (6, 0, 1_000_000, "step_01000000.pt"),
        (6, 1, 70_000, "step_00070000.pt"),
        (9, 0, 850_000, "step_00850000.pt"),
        (12, 0, 670_000, "step_00670000.pt"),
    )
    for layers, seed, step, name in latest:
        specs.append({
            "id": f"simple_L{layers}_s{seed}_latest",
            "difficulty": "simple",
            "layers": layers,
            "model_seed": seed,
            "budget": "latest",
            "step": step,
            "role": "latest",
            "rel": f"simple/dfs_nodes/L{layers}/s{seed}/checkpoints/{name}",
        })
    for spec in specs:
        spec["path"] = str(SWEEP / spec["rel"])
        spec["run"] = str((SWEEP / spec["rel"]).parents[1])
    return specs


MISSING_RUNS = (
    {"difficulty": "simple", "layers": 9, "model_seed": 1, "reason": "directory never created"},
    {"difficulty": "simple", "layers": 12, "model_seed": 1, "reason": "directory never created"},
)


def sha256_file(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def dump_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def load_json(path):
    return json.loads(Path(path).read_text())


def log(message):
    line = time.strftime("%H:%M:%S") + " " + message
    print(line, flush=True)
    with (STUDY / "run.log").open("a") as handle:
        handle.write(line + "\n")


def gpu_table():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"],
        text=True,
    )
    rows = []
    for line in out.strip().splitlines():
        index, used, total, util = [int(part.strip()) for part in line.split(",")]
        rows.append({
            "index": index,
            "used_mib": used,
            "total_mib": total,
            "free_mib": total - used,
            "util": util,
        })
    return rows


def pick_gpu(prefer=None):
    """Lowest-utilization GPU that still has 12 GiB free. Never kills other jobs."""

    rows = gpu_table()
    if prefer is not None:
        chosen = next(row for row in rows if row["index"] == int(prefer))
        if chosen["free_mib"] >= 12000:
            return chosen
    eligible = [row for row in rows if row["free_mib"] >= 12000]
    if not eligible:
        return None
    eligible.sort(key=lambda row: (row["util"], -row["free_mib"], row["index"]))
    return eligible[0]


def mid_layer(n_layers):
    """1-based index of block ceil(L/2)."""

    return (n_layers + 1) // 2
