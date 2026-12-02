"""Read-only depth probe. Cached steps are reused; other jobs are left running."""

from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path("/mnt/ningxuefei/yangshuo/cot-navigation-unified")
STUDY = ROOT / "studies/dfs_nodes_depth_probe_20261105"
sys.path.insert(0, str(STUDY))
os.chdir(ROOT)

from common import (  # noqa: E402
    CODE_VERSION,
    EXTENSION_SIZES,
    LINEAR_LR,
    LINEAR_WD,
    MAX_EPOCHS,
    MLP_DROPOUT,
    MLP_HIDDEN,
    MLP_LR,
    MLP_WD,
    PATIENCE,
    PRIMARY_SIZES,
    checkpoint_specs,
    dump_json,
    load_json,
    log,
    pick_gpu,
)


def _state():
    path = STUDY / "timing.json"
    if path.exists():
        payload = load_json(path)
        if payload.get("code_version") == CODE_VERSION and "primary_fit_seconds" in payload:
            return payload
    return {
        "code_version": CODE_VERSION,
        "primary_fit_seconds": 0.0,
        "pilot_extract_seconds": None,
        "pilot_linear_seconds": None,
        "sizes": list(PRIMARY_SIZES),
        "extension": None,
        "extension_reason": None,
    }


def _save(state):
    dump_json(STUDY / "timing.json", state)


def _fit(state, label, fn):
    started = time.time()
    fn()
    elapsed = time.time() - started
    state["primary_fit_seconds"] = float(state.get("primary_fit_seconds", 0.0)) + elapsed
    _save(state)
    log(f"{label} {elapsed:.1f}s cumulative_fit {state['primary_fit_seconds']:.0f}s")


def _config():
    dump_json(STUDY / "config.json", {
        "code_version": CODE_VERSION,
        "seed": 20261105,
        "primary_sizes": list(PRIMARY_SIZES),
        "extension_sizes": list(EXTENSION_SIZES),
        "linear_lr": LINEAR_LR,
        "linear_wd": LINEAR_WD,
        "mlp_lr": MLP_LR,
        "mlp_wd": MLP_WD,
        "mlp_hidden": MLP_HIDDEN,
        "mlp_dropout": MLP_DROPOUT,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "checkpoints": [spec["id"] for spec in checkpoint_specs()],
        "epoch_note": (
            "MLP max epochs are 80 because 40 steps at lr 1e-3 left a separable "
            "problem at AUROC 0.917 while the loss was still falling. Width, dropout, "
            "weight decay and patience are unchanged. This was set before any navigation-model test score."
        ),
    })


def _corpus(corpus, sizes):
    for size in sizes:
        for difficulty in ("simple", "hard"):
            corpus.build_size(difficulty, size)
    corpus.write_manifest(list(PRIMARY_SIZES) + [size for size in sizes if size not in PRIMARY_SIZES])


def _extract_all(extract, specs, sizes, device):
    for spec in specs:
        for size in sizes:
            extract.extract_spec(spec, size, device)


def _fit_all(state, probes, specs, sizes, device, count_time):
    for difficulty in ("simple", "hard"):
        for size in sizes:
            probes.write_controls(difficulty, size)
            if count_time:
                _fit(state, f"identity {difficulty} {size}", lambda d=difficulty, s=size: probes.fit_identity(d, s, device))
            else:
                probes.fit_identity(difficulty, size, device)
    for spec in specs:
        for size in sizes:
            for kind in ("linear", "mlp"):
                if count_time:
                    _fit(state, f"fit {spec['id']} {size} {kind}", lambda sp=spec, s=size, k=kind: probes.fit_hidden(sp, s, k, device))
                else:
                    probes.fit_hidden(spec, size, kind, device)
            if count_time:
                _fit(state, f"embedding {spec['id']} {size}", lambda sp=spec, s=size: probes.fit_embedding(sp, s, device))
                _fit(state, f"shuffle {spec['id']} {size}", lambda sp=spec, s=size: probes.fit_shuffle(sp, s, device))
            else:
                probes.fit_embedding(spec, size, device)
                probes.fit_shuffle(spec, size, device)


def _transfer(matched, free_gen, specs, sizes, device):
    for spec in specs:
        for size in sizes:
            matched.evaluate(spec, size, device)
            free_gen.evaluate(spec, size, device)


def main():
    state = _state()
    prefer = None
    device_path = STUDY / "device.json"
    if device_path.exists():
        prefer = load_json(device_path).get("index")
    chosen = pick_gpu(prefer)
    if chosen is None:
        raise RuntimeError("no GPU with 12 GiB free; other jobs were left untouched")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(chosen["index"])
    log(f"using physical GPU {chosen['index']} util {chosen['util']} free {chosen['free_mib']} MiB")
    dump_json(device_path, chosen)
    _config()

    import test_labels
    test_labels.main()

    import extract
    import probes

    device = extract.prepare_device()
    if not (STUDY / "synthetic_probe.json").exists() or load_json(STUDY / "synthetic_probe.json").get("max_epochs") != MAX_EPOCHS:
        probes.synthetic_check(device)

    import audit
    import corpus
    import free_gen
    import html_report
    import matched
    import report
    import summarize

    audit.audit()
    specs = checkpoint_specs()
    _corpus(corpus, list(PRIMARY_SIZES))

    pilot = next(spec for spec in specs if spec["id"] == "simple_L3_s0_matched")
    if state.get("pilot_linear_seconds") is None:
        started = time.time()
        extract.extract_spec(pilot, "n12", device)
        state["pilot_extract_seconds"] = time.time() - started
        started = time.time()
        probes.fit_hidden(pilot, "n12", "linear", device)
        state["pilot_linear_seconds"] = time.time() - started
        state["primary_fit_seconds"] = float(state.get("primary_fit_seconds", 0.0)) + state["pilot_linear_seconds"]
        _save(state)
        log(f"pilot extract {state['pilot_extract_seconds']:.1f}s linear {state['pilot_linear_seconds']:.1f}s")

    _extract_all(extract, specs, list(PRIMARY_SIZES), device)
    if not state.get("primary_complete"):
        _fit_all(state, probes, specs, list(PRIMARY_SIZES), device, True)
        state["primary_complete"] = True
        if not state.get("extension"):
            if state["primary_fit_seconds"] > 4 * 3600:
                state["extension"] = ["n32"]
                state["extension_reason"] = "主探针拟合超过 4 小时，扩展停在 N32。"
            else:
                state["extension"] = list(EXTENSION_SIZES)
                state["extension_reason"] = "主探针拟合没有超过 4 小时，继续 N32、N64、N100。"
            state["sizes"] = list(PRIMARY_SIZES) + list(state["extension"])
        _save(state)
        log(state["extension_reason"])
    else:
        _fit_all(state, probes, specs, list(PRIMARY_SIZES), device, False)
    _transfer(matched, free_gen, specs, list(PRIMARY_SIZES), device)

    extra = [size for size in state["extension"] if size not in PRIMARY_SIZES]
    if extra:
        _corpus(corpus, extra)
        _extract_all(extract, specs, extra, device)
        _fit_all(state, probes, specs, extra, device, False)
        _transfer(matched, free_gen, specs, extra, device)
    summarize.write()
    report.write()
    html_report.write()
    log("report and compare.html written")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log(traceback.format_exc())
        raise
