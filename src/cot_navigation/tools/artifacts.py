"""Artifact hashing and atomic JSON shared by experiment adapters."""
import hashlib
import json
import os
from pathlib import Path

# Absolute names in the frozen BFS configs, checkpoints and queue identities.
ARCHIVED_PROJECT = Path(os.environ.get("COT_ARCHIVED_HOME", Path.home())) / "cot-navigation-unified"


def artifact_path(value):
    """Resolve a recorded project asset for I/O while retaining its stored name."""
    path = Path(value)
    workspace = os.environ.get("COT_ARTIFACT_ROOT")
    if workspace and path.is_relative_to(ARCHIVED_PROJECT):
        suffix = path.relative_to(ARCHIVED_PROJECT)
        if suffix.parts and suffix.parts[0] in {"data", "outputs", "configs", "studies", "research", "figures"}:
            return Path(workspace) / suffix
    return path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.writing')
    temporary.write_text(json.dumps(value, separators=(',', ':')))
    temporary.replace(path)
