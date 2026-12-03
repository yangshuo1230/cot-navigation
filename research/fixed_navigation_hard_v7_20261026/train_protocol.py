"""Compatibility entry point for the shared packed trainer."""
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from prepare import HERE, BASE
from common import load_v5, source_hash
from cot_navigation.training.packed import main as _main, np_rows

def main(argv=None):
    backend = SimpleNamespace(here=HERE, base=BASE, load_v5=load_v5,
                              source_hash=source_hash, protocols=['direct', 'path', 'dfs_state', 'dfs_nodes'])
    return _main(argv, backend=backend)

if __name__ == '__main__':
    main()
