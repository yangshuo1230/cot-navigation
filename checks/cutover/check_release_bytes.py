"""Verify every tracked file's working-tree bytes against the selected Git commit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def verify(root, revision="HEAD"):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args])

    commit = git("rev-parse", "--verify", revision + "^{commit}").decode().strip()
    entries = git("ls-tree", "-rz", commit).split(b"\0")
    mismatches = []
    checked = 0
    for entry in entries:
        if not entry:
            continue
        header, raw_name = entry.split(b"\t", 1)
        mode, kind, expected = header.decode().split()
        name = os.fsdecode(raw_name)
        path = root / name
        if kind != "blob":
            raise ValueError(f"unexpected Git object at {name}: {kind}")
        digest = hashlib.new({40: "sha1", 64: "sha256"}[len(expected)])
        if mode == "120000" and path.is_symlink():
            data = os.fsencode(os.readlink(path))
            digest.update(f"blob {len(data)}\0".encode())
            digest.update(data)
        elif mode in {"100644", "100755"} and path.is_file() and not path.is_symlink():
            with path.open("rb") as handle:
                digest.update(f"blob {os.fstat(handle.fileno()).st_size}\0".encode())
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
        else:
            mismatches.append(name)
            continue
        checked += 1
        if digest.hexdigest() != expected:
            mismatches.append(name)
    return {"commit": commit, "checked": checked, "mismatches": mismatches}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = verify(args.root)
    print(json.dumps(result, indent=2))
    raise SystemExit(bool(result["mismatches"]))
