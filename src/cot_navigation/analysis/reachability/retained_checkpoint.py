"""Recover a frozen latest.pt from its retained periodic PyTorch archive."""
import errno
import os
from pathlib import Path
import tempfile
import zipfile

import torch

from cot_navigation.tools.artifacts import sha_file
from cot_navigation.tools.asset_archive import sync_dir


def checkpoint_for(run, step, expected_sha, cache):
    latest = run / "checkpoints/latest.pt"
    if latest.is_file():
        if expected_sha and sha_file(latest) != expected_sha:
            raise ValueError(f"checkpoint differs from frozen plan: {latest}")
        return latest
    periodic = run / "checkpoints" / f"step_{step:08d}.pt"
    if not expected_sha:
        raise FileNotFoundError(f"{latest} is missing; recovery requires {periodic.name} and its frozen latest.pt SHA-256")
    if len(expected_sha) != 64 or any(c not in "0123456789abcdef" for c in expected_sha):
        raise ValueError("invalid frozen checkpoint SHA-256")
    dest = cache / expected_sha / "latest.pt"
    cache.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        if not periodic.is_file():
            raise FileNotFoundError(f"missing both frozen checkpoint and periodic recovery file: {periodic}")
        with tempfile.TemporaryDirectory(dir=cache) as scratch:
            # atomic_torch_save used this basename; PyTorch incorporates it into every ZIP member.
            tmp = Path(scratch) / ".latest.pt.writing"
            with zipfile.ZipFile(periodic) as src:
                writer = torch._C.PyTorchFileWriter(str(tmp))
                for member in src.infolist():
                    _, sep, name = member.filename.partition("/")
                    if not sep or not name:
                        raise ValueError(f"malformed PyTorch record: {member.filename}")
                    data = src.read(member)
                    writer.write_record(name, data, len(data))
                writer.write_end_of_file()
            with tmp.open("rb") as stream:
                os.fsync(stream.fileno())
            if sha_file(tmp) != expected_sha:
                raise ValueError(f"retained checkpoint cannot reproduce frozen latest.pt: {periodic}")
            tmp.rename(Path(scratch) / dest.name)
            sync_dir(scratch)
            try:
                Path(scratch).rename(dest.parent)
                sync_dir(cache)
            except OSError as error:
                if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
    if sha_file(dest) != expected_sha:
        raise ValueError(f"cached checkpoint differs from frozen plan: {dest}")
    return dest
