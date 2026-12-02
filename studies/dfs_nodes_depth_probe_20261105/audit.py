"""Read checkpoint steps and weight hashes. Does not assume latest.pt finished training."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from common import CODE_VERSION, CONFIG_RUN, MISSING_RUNS, SWEEP, checkpoint_specs, dump_json, log, sha256_file
from cot_navigation.config import load_config


def weight_sha(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    digest = hashlib.sha256()
    for key in sorted(state["model"]):
        tensor = state["model"][key].detach().cpu().float().contiguous()
        digest.update(key.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    step = int(state["step"])
    layers = None
    arch = state.get("arch") or state.get("config")
    if isinstance(arch, dict):
        layers = arch.get("layers") or arch.get("n_layers")
    del state
    return step, digest.hexdigest(), layers


def audit():
    rows = []
    for spec in checkpoint_specs():
        path = Path(spec["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        step, weights, arch_layers = weight_sha(path)
        if step != spec["step"]:
            raise RuntimeError(f"{path} step {step} != expected {spec['step']}")
        cfg = load_config([Path(spec["run"]) / "resolved_config.yaml"])
        if int(cfg.model.layers) != int(spec["layers"]):
            raise RuntimeError(f"{spec['id']} config layers {cfg.model.layers}")
        if cfg.protocol.name != "dfs_nodes":
            raise RuntimeError(spec["id"])
        latest = Path(spec["run"]) / "checkpoints" / "latest.pt"
        latest_info = None
        if latest.is_file():
            latest_step, latest_weights, _ = weight_sha(latest)
            latest_info = {
                "step": latest_step,
                "weights_sha256": latest_weights,
                "weights_match_selected": latest_weights == weights,
            }
        row = {
            "id": spec["id"],
            "difficulty": spec["difficulty"],
            "layers": spec["layers"],
            "model_seed": spec["model_seed"],
            "budget": spec["budget"],
            "role": spec["role"],
            "expected_step": spec["step"],
            "step": step,
            "path": spec["path"],
            "file_sha256": sha256_file(path),
            "weights_sha256": weights,
            "arch_layers_in_checkpoint": arch_layers,
            "d_model": int(cfg.model.d_model),
            "heads": int(cfg.model.heads),
            "d_ff": int(cfg.model.d_ff),
            "max_seq_len": int(cfg.model.max_seq_len),
            "node_vocab": int(cfg.data.node_vocab),
            "trajectory_variants": int(cfg.protocol.trajectory_variants),
            "data_root": cfg.data.root,
            "latest": latest_info,
        }
        rows.append(row)
        log(f"audit {spec['id']} step {step} weights {weights[:12]}")
    hard_latest = []
    for layers in (3, 6, 9, 12):
        for seed in (0, 1):
            run = SWEEP / f"hard/dfs_nodes/L{layers}/s{seed}"
            selected = next(row for row in rows if row["id"] == f"hard_L{layers}_s{seed}_matched")
            hard_latest.append({
                "id": f"hard_L{layers}_s{seed}",
                "numbered_step": selected["step"],
                "latest": selected["latest"],
                "same_training_point": bool(selected["latest"] and selected["latest"]["step"] == 1_000_000),
            })
    payload = {
        "code_version": CODE_VERSION,
        "config_runs": {key: str(path) for key, path in CONFIG_RUN.items()},
        "checkpoints": rows,
        "missing_runs": list(MISSING_RUNS),
        "hard_latest_is_step_1000000": hard_latest,
        "note": (
            "Hard depth comparison uses step_01000000.pt. Simple depth comparison uses "
            "seed 0 stage_00600000.pt. simple L3 seed 1 at 600000 is a same-depth seed "
            "check, not a depth curve. Latest simple checkpoints are a separate section."
        ),
    }
    from common import STUDY
    dump_json(STUDY / "checkpoints.json", payload)
    return payload


if __name__ == "__main__":
    audit()
