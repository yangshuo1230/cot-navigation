"""Copy the exact DFS recovery artifacts used by a completed restore-assets run."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from cot_navigation.tools.dfs_checkpoints import RUN_FILE, read_artifact, sync_dir


def freeze(report, run_path, source, out):
    source = source.resolve(strict=True)
    out = out.absolute()
    if os.path.lexists(out):
        raise FileExistsError(out)
    if out.resolve().is_relative_to(source):
        raise ValueError('destination must be independent of the input archive')
    entry = json.loads(report.read_bytes())['dfs_recovery'][run_path]
    files = dict(entry['matched'])
    if files.keys() & entry['added'].keys():
        raise ValueError('duplicate artifact in restore report')
    files.update(entry['added'])
    if any(not RUN_FILE.fullmatch(name) and name != 'train.log' for name in files):
        raise ValueError('invalid artifact name in restore report')
    checkpoints = sorted(name for name in files if name.startswith('grpo_'))
    if 'config.json' not in files or not checkpoints or checkpoints[-1] != entry['latest_checkpoint']:
        raise ValueError('inconsistent checkpoint list in restore report')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.freeze-') as tmp:
        stage = Path(tmp)
        artifacts = stage / 'artifacts'
        artifacts.mkdir()
        for name, expected in sorted(files.items()):
            old = source / 'artifacts' / name
            new = artifacts / name
            if old.is_symlink() or not old.is_dir():
                raise ValueError(f'expected a published artifact: {old}')
            manifest = json.loads((old/'manifest.json').read_bytes())
            if (manifest['name'], manifest['sha256']) != (name, expected):
                raise ValueError(f'artifact differs from the restore report: {name}')
            new.mkdir()
            for member in ['manifest.json', *(f'{i:05d}' for i in range(len(manifest['chunks'])))]:
                src = old / member
                if src.is_symlink() or not src.is_file():
                    raise ValueError(f'invalid chunk or manifest: {src}')
                with src.open('rb') as reader, (new/member).open('xb') as writer:
                    shutil.copyfileobj(reader, writer)
                    writer.flush()
                    os.fsync(writer.fileno())
            checked = read_artifact(new)
            if (checked['name'], checked['sha256']) != (name, expected):
                raise ValueError(f'copied artifact differs: {name}')
            sync_dir(new)
        sync_dir(artifacts)
        sync_dir(stage)
        stage.rename(out)
        sync_dir(out.parent)
    return dict(run=run_path, latest_checkpoint=entry['latest_checkpoint'], files=files)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('run_path')
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    print(json.dumps(freeze(args.report, args.run_path, args.source, args.out), indent=2))
