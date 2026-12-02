"""Pack probe arrays into summary.json. Numbers stay per graph size."""

from __future__ import annotations

import numpy as np

from common import (
    CODE_VERSION,
    METRIC_NAMES,
    SLICES,
    SPLITS,
    STUDY,
    checkpoint_specs,
    dump_json,
    load_json,
)

KEEP_SLICES = ("all", "down", "backtrack_1", "backtrack_multi", "parent_active")
KEEP_METRICS = ("auprc", "auroc", "f1", "exact", "top1", "n_positions", "n_queries", "positive_rate", "size_error")
METRIC_INDEX = {name: index for index, name in enumerate(METRIC_NAMES)}


def _pack_values(values):
    finite = np.asarray(values, np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None
    return {
        "mean": round(float(finite.mean()), 4),
        "min": round(float(finite.min()), 4),
        "max": round(float(finite.max()), 4),
    }


def _pack_array(data, tasks, layers, with_peaks):
    test_i = SPLITS.index("test")
    val_i = SPLITS.index("val")
    all_i = SLICES.index("all")
    cells = {}
    for task_i, task in enumerate(tasks):
        cells[task] = {}
        for layer_i, layer in enumerate(layers):
            layer_cells = {}
            for sl in KEEP_SLICES:
                slice_i = SLICES.index(sl)
                metrics = {}
                for name in KEEP_METRICS:
                    packed = _pack_values(data[task_i, layer_i, :, test_i, slice_i, METRIC_INDEX[name]])
                    if packed is not None:
                        metrics[name] = packed
                if metrics:
                    layer_cells[sl] = metrics
            if layer_cells:
                cells[task][str(int(layer))] = layer_cells
    peaks = None
    if with_peaks:
        peaks = {}
        positive_layers = [int(layer) for layer in layers if int(layer) > 0]
        depth = max(positive_layers) if positive_layers else 1
        for task_i, task in enumerate(tasks):
            metric = "top1" if task == "parent_next" else "auprc"
            best = None
            for layer_i, layer in enumerate(layers):
                if int(layer) <= 0:
                    continue
                packed = _pack_values(data[task_i, layer_i, :, val_i, all_i, METRIC_INDEX[metric]])
                if packed is None:
                    continue
                if best is None or packed["mean"] > best[0]:
                    best = (packed["mean"], int(layer), layer_i)
            if best is None:
                peaks[task] = None
                continue
            test = _pack_values(data[task_i, best[2], :, test_i, all_i, METRIC_INDEX[metric]])
            peaks[task] = {
                "metric": metric,
                "val_layer": best[1],
                "val_mean": round(best[0], 4),
                "test": test,
                "relative": round(best[1] / depth, 4),
            }
    return {"cells": cells, "peaks": peaks}


def _pack_fit(path, with_peaks=True):
    with np.load(path) as fit:
        tasks = [str(item) for item in fit["tasks"]]
        layers = [int(item) for item in fit["layers"]]
        packed = _pack_array(fit["metrics"], tasks, layers, with_peaks)
        untrained = None
        if "untrained" in fit.files:
            untrained = _pack_array(fit["untrained"], tasks, layers, False)
    packed["untrained"] = untrained
    return packed


def _require(path):
    if not path.exists():
        raise RuntimeError(f"missing {path}")
    return path


def write():
    timing = load_json(STUDY / "timing.json")
    sizes = list(timing["sizes"])
    audit = load_json(STUDY / "checkpoints.json")
    manifest = load_json(STUDY / "manifest.json")
    specs = checkpoint_specs()
    summary = {
        "code_version": CODE_VERSION,
        "timing": timing,
        "synthetic": load_json(STUDY / "synthetic_probe.json"),
        "missing_runs": audit["missing_runs"],
        "hard_latest_is_step_1000000": audit["hard_latest_is_step_1000000"],
        "audit_note": audit["note"],
        "runs": [],
        "manifest": {},
        "controls": {},
        "identity": {},
        "fits": {},
        "matched": {},
        "free": {},
    }
    for row in audit["checkpoints"]:
        summary["runs"].append({
            "id": row["id"],
            "difficulty": row["difficulty"],
            "layers": row["layers"],
            "model_seed": row["model_seed"],
            "budget": row["budget"],
            "role": row["role"],
            "step": row["step"],
            "weights_sha256": row["weights_sha256"],
            "latest_match": None if not row["latest"] else row["latest"]["weights_match_selected"],
            "latest_step": None if not row["latest"] else row["latest"]["step"],
        })
    for difficulty, sizes_meta in manifest["difficulties"].items():
        summary["manifest"][difficulty] = {}
        summary["controls"][difficulty] = {}
        summary["identity"][difficulty] = {}
        for size in sizes:
            if size not in sizes_meta:
                raise RuntimeError(f"manifest missing {difficulty} {size}")
            meta = sizes_meta[size]
            summary["manifest"][difficulty][size] = {
                "doubled": meta["doubled"],
                "n_positions": meta["n_positions"],
                "test_multi_positions": meta["test_multi_positions"],
                "quota": meta["quota"],
                "phase_hist": meta["phase_hist"],
                "pop_hist": meta["pop_hist"],
                "align_sha256": meta["align_sha256"],
            }
            summary["controls"][difficulty][size] = load_json(STUDY / "controls" / f"{difficulty}_{size}.json")
            identity = _pack_fit(_require(STUDY / "fits" / f"identity_{difficulty}_{size}_identity.npz"))
            identity.pop("untrained", None)
            summary["identity"][difficulty][size] = identity
    for spec in specs:
        summary["fits"][spec["id"]] = {}
        summary["matched"][spec["id"]] = {}
        summary["free"][spec["id"]] = {}
        for size in sizes:
            folder = summary["fits"][spec["id"]]
            linear = _pack_fit(_require(STUDY / "fits" / f"{spec['id']}_{size}_linear.npz"))
            untrained = linear.pop("untrained")
            mlp = _pack_fit(_require(STUDY / "fits" / f"{spec['id']}_{size}_mlp.npz"))
            mlp.pop("untrained", None)
            embedding = _pack_fit(_require(STUDY / "fits" / f"{spec['id']}_{size}_embedding.npz"), with_peaks=False)
            embedding.pop("untrained", None)
            folder[size] = {
                "linear": linear,
                "mlp": mlp,
                "embedding": embedding,
                "untrained": untrained,
            }
            shuffle = STUDY / "fits" / f"{spec['id']}_{size}_shuffle.npz"
            if spec["budget"] == "matched":
                packed = _pack_fit(_require(shuffle), with_peaks=False)
                packed.pop("untrained", None)
                folder[size]["shuffle"] = packed
            elif shuffle.exists():
                packed = _pack_fit(shuffle, with_peaks=False)
                packed.pop("untrained", None)
                folder[size]["shuffle"] = packed
            summary["matched"][spec["id"]][size] = load_json(_require(STUDY / "matched" / f"{spec['id']}_{size}.json"))
            behavior = load_json(_require(STUDY / "free" / f"{spec['id']}_{size}.json"))
            free_pack = {"behavior": behavior}
            if int(behavior["n_legal_positions"]) > 0:
                for kind in ("linear", "mlp", "embedding", "identity"):
                    packed = _pack_fit(
                        _require(STUDY / "free" / f"{spec['id']}_{size}_{kind}.npz"), with_peaks=False
                    )
                    packed.pop("untrained", None)
                    free_pack[kind] = packed
            summary["free"][spec["id"]][size] = free_pack
    dump_json(STUDY / "summary.json", summary)
    return summary


if __name__ == "__main__":
    write()
