"""Paths for the shortcut audit. Does not import torch and does not write the original study outputs."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path("/mnt/ningxuefei/yangshuo/cot-navigation-unified")
STUDY = ROOT / "studies/dfs_nodes_depth_probe_20261105"
AUDIT = STUDY / "history_audit"
sys.path.insert(0, str(STUDY))

CODE_VERSION = "history-audit-v1"
MARGIN = 0.05
HISTORY_TASKS = ("stack_set", "visited", "search_ancestors")
MASKS = ("full", "drop_current", "drop_current_source")
NEIGHBOR_TASKS = ("out_neighbors", "out_neighbors_open", "parent_out", "parent_open")
PRIMARY_SIZES = ("n12", "n16", "n24")
ALL_SIZES = ("n12", "n16", "n24", "n32")


def audit_log(message):
    AUDIT.mkdir(parents=True, exist_ok=True)
    line = time.strftime("%H:%M:%S") + " " + message
    print(line, flush=True)
    with (AUDIT / "run.log").open("a") as handle:
        handle.write(line + "\n")


def dump_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(payload), ensure_ascii=False, indent=2) + "\n")


def load_json(path):
    return json.loads(Path(path).read_text())


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return round(value, 6)
    if isinstance(value, (bytes, bytearray)):
        return value.decode()
    if hasattr(value, "item"):
        return _clean(value.item())
    return value
