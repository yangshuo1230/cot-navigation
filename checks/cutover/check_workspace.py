"""Verify a freshly composed experiment workspace against its independent inputs."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def verify(snapshot, runtime, presets):
    snapshot = snapshot.resolve(strict=True)
    runtime = runtime.resolve(strict=True)
    namespaces = [snapshot / name for name in ("unified", "rl", "origin")]
    if not all(p.is_dir() for p in namespaces):
        raise ValueError(f"incomplete snapshot at {snapshot}")
    if not (runtime / "history").samefile(snapshot):
        raise ValueError("history link points to a different snapshot")
    counts = Counter()

    def inspect(path, candidates, private_config=False):
        primary = candidates[0] if candidates else None
        if primary is not None and not primary.is_dir():
            if not path.is_file() or not primary.is_file():
                raise ValueError(f"missing file or unsupported entry at {path}")
            if private_config:
                if (path.is_symlink() or any(path.samefile(p) for p in candidates if p.is_file())
                        or digest(path) != digest(primary)):
                    raise ValueError(f"configuration differs or shares storage: {path}")
                counts["independent_config_files"] += 1
            elif not path.samefile(primary):
                raise ValueError(f"wrong source for {path}")
            else:
                counts["file_targets"] += 1
            return
        if not path.is_dir() or (private_config and path.is_symlink()):
            raise ValueError(f"missing or shared configuration directory: {path}")
        dirs = [p for p in candidates if p.is_dir()]
        # A single inode proves that all descendants of these branches coincide.
        if path.is_symlink():
            if dirs and all(path.samefile(p) for p in dirs):
                counts["identical_directory_targets"] += 1
                return
            raise ValueError(f"linked directory obscures another source at {path}")
        counts["compared_directories"] += 1
        names = {p.name for d in dirs for p in d.iterdir()}
        if path == runtime / "configs":
            names.add("generated")
        actual = {p.name for p in path.iterdir()}
        if names != actual:
            raise ValueError(f"{path}: missing {sorted(names - actual)[:8]}, unexpected {sorted(actual - names)[:8]}")
        for name in names:
            entries = [d / name for d in dirs if os.path.lexists(d / name)]
            if path == runtime / "configs" and name == "generated":
                entries.sort(key=lambda p: p.parent == presets)
            inspect(path / name, entries, private_config)

    for name in ("data", "outputs", "studies", "research", "figures", "configs"):
        path = runtime / name
        if not path.is_dir() or path.is_symlink():
            raise ValueError(f"workspace area must be a private directory: {path}")
        candidates = [d / name for d in namespaces if os.path.lexists(d / name)]
        if name == "configs":
            candidates.insert(0, presets)
        inspect(path, candidates, name == "configs")
    return dict(snapshot=str(snapshot), runtime=str(runtime), verified=dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("runtime", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.snapshot, args.runtime, Path(__file__).resolve().parents[2] / "configs"), indent=2))
