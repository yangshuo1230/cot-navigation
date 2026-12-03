from pathlib import Path

from cot_navigation.analysis.reachability.dfs_probe.provenance import source_hashes
from cot_navigation.tools.artifacts import sha_file


def test_dfs_provenance_uses_installed_sources(tmp_path, monkeypatch):
    monkeypatch.setenv("COT_ARTIFACT_ROOT", str(tmp_path))
    root = Path(__file__).resolve().parents[1]
    hashes = source_hashes()
    for name in ("state_readout.py", "dfs_probe/separator_run.py",
                 "dfs_probe/pooled_fields.py", "dfs_probe/length_fields.py"):
        key = "src/cot_navigation/analysis/reachability/" + name
        assert hashes[key] == sha_file(root / key)
