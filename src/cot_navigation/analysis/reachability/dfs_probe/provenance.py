"""Identify the installed DFS probe sources independently of the experiment data."""
from pathlib import Path

from cot_navigation.tools.artifacts import sha_file


def source_hashes():
    probe = Path(__file__).resolve().parent
    sources = [*probe.glob("*.py"), probe.parent / "state_readout.py"]
    project = probe.parents[4]
    return {path.relative_to(project).as_posix(): sha_file(path) for path in sorted(sources)}
