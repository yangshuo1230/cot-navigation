"""Compose a working directory from independently restored project histories."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile


AREAS = ("data", "outputs", "studies", "research", "figures", "configs")
NAMESPACES = ("unified", "rl", "origin")


def prepare(snapshot, out, presets):
    snapshot = Path(snapshot).resolve(strict=True)
    presets = Path(presets).resolve(strict=True)
    out = Path(out).absolute()
    if os.path.lexists(out):
        raise FileExistsError(out)
    out = out.parent.resolve(strict=True) / out.name
    sources = [snapshot / name for name in NAMESPACES]
    for root in [snapshot, *sources, presets]:
        if not root.is_dir():
            raise NotADirectoryError(root)
        real = root.resolve()
        if out.is_relative_to(real) or real.is_relative_to(out):
            raise ValueError(f"workspace must be separate from {root}")

    stage = Path(tempfile.mkdtemp(prefix=".workspace-", dir=out.parent))
    counts = {"directories": 0, "links": 0, "config_files": 0}

    def link(dest, target):
        dest.symlink_to(os.path.relpath(target, dest.parent), target_is_directory=target.is_dir())
        counts["links"] += 1

    def merge(dest, entries, ancestors, force=False, copy_configs=False):
        # Only traverse a directory when different histories contribute to it.
        # A higher-priority file shadows lower files and directories.
        dirs = []
        if entries and entries[0].is_dir():
            seen = set()
            for path in entries:
                if path.is_dir():
                    key = path.resolve()
                    if key not in seen:
                        dirs.append(path)
                        seen.add(key)
        if not force and (not dirs or (len(dirs) == 1 and not copy_configs)):
            if copy_configs:
                shutil.copy2(entries[0], dest)
                counts["config_files"] += 1
            else:
                link(dest, entries[0])
            return
        if force and entries and not dirs:
            raise NotADirectoryError(entries[0])
        identity = tuple(d.resolve() for d in dirs)
        if identity and identity in ancestors:
            raise ValueError(f"directory link cycle at {dest.relative_to(stage)}")
        dest.mkdir()
        counts["directories"] += 1
        children = {}
        for directory in dirs:
            for child in directory.iterdir():
                children.setdefault(child.name, []).append(child)
        generated = dest == stage / "configs"
        if generated:
            children.setdefault("generated", [])
        for name, variants in children.items():
            is_generated = generated and name == "generated"
            if is_generated:
                variants.sort(key=lambda p: p.parent == presets)
            merge(dest / name, variants, ancestors | {identity}, force=is_generated, copy_configs=copy_configs)

    try:
        link(stage / "history", snapshot)
        for area in AREAS:
            entries = [root / area for root in sources if os.path.lexists(root / area)]
            if area == "configs":
                entries.insert(0, presets)
            merge(stage / area, entries, set(), force=True, copy_configs=area == "configs")
        if os.path.lexists(out):
            raise FileExistsError(out)
        stage.rename(out)
    except BaseException:
        shutil.rmtree(stage)
        raise
    return dict(workspace=str(out), history=str(snapshot), priority=list(NAMESPACES), **counts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = prepare(args.snapshot, args.out, Path(__file__).resolve().parents[3] / "configs")
    print(json.dumps(report, indent=2))
    return 0
