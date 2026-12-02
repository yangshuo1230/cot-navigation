"""From the remote repository root: export_atlas.py ancestor|progress SEED EXISTING.json NEW.json."""
import sys

import torch

import ancestor
import progress
from common import read, save, Path


if __name__ == "__main__":
    experiment, seed, reference, target = sys.argv[1:]
    torch.set_num_threads(2)
    curves = {}
    with torch.inference_mode():
        result = {"ancestor": ancestor.run, "progress": progress.run}[experiment](int(seed), curves)
    original = read(Path(reference))
    assert result["graphs"] == original["graphs"] and result["checkpoint"] == original["checkpoint"]
    for k in ("sites", "site", "threshold", "set_sites"):
        if k in original:
            assert result[k] == original[k], k
    save(target, dict(seed=int(seed), checkpoint=result["checkpoint"], curves=curves))
