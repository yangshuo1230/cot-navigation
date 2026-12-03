from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
from pathlib import Path
import sys
from cot_navigation.config import load_config

ROOT = Path(__file__).resolve().parents[4]

@dataclass
class Job:
    name: str
    config: Path
    overrides: list[str]
    output: Path
    steps: int
    depends_on: str | None = None

    def command(self, checkpoint: Path | None = None, parent: Path | None = None) -> list[str]:
        argv = [sys.executable, str(ROOT/"nav.py"), "sft", "standard", "--out", str(self.output), "--config", str(self.config)]
        for value in self.overrides:
            argv += ["--set", value]
        if checkpoint is not None:
            argv += ["--resume", str(checkpoint)]
        elif parent is not None:
            argv += ["--init-from", str(parent)]
        return argv


@contextmanager
def file_lock(path: Path, *, blocking=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            raise RuntimeError(f"another launcher owns {path}") from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)

def checkpoint_step(path):
    from cot_navigation.sft.checkpoint import load_checkpoint
    return int(load_checkpoint(path, map_location="cpu")["step"])

def job_complete(job, *, allow_final_milestone=False):
    """A full checkpoint is not completion if required test reports failed."""
    receipt = getattr(job, "completion_receipt", None)
    if receipt is not None:
        return receipt.is_file()
    latest = job.output / "checkpoints/latest.pt"
    if latest.exists():
        if checkpoint_step(latest) < job.steps:
            return False
    elif allow_final_milestone:
        milestone = latest.parent / f"milestone_{job.steps:08d}.pt"
        if not milestone.is_file() or checkpoint_step(milestone) != job.steps:
            return False
    else:
        return False
    cfg = load_config([job.config], job.overrides)
    if cfg.train.stage != "A":
        for tag in cfg.evaluation.final_checkpoints:
            names = [tag] + [f'{tag}-{spec.split("=", 1)[0]}' for spec in cfg.evaluation.extra_sets]
            for name in names:
                path = job.output / 'eval' / f'free_test_{name}.json'
                try:
                    report = json.loads(path.read_text())
                    if report.get('training_step', -1) < job.steps or report.get('overall', {}).get('n', 0) < 1:
                        return False
                except (OSError, ValueError):
                    return False
    return True

def initialization_only(output):
    """Allow retrying a failed constructor, never reset a trained branch.

    The trainer writes its resolved config before constructing the samplers.
    A sampler failure can leave exactly that config and the launcher's log.
    env/metrics/W&B/checkpoint files mean initialization progressed further;
    those directories still require a checkpoint or explicit intervention.
    """
    return ((output / "resolved_config.yaml").is_file()
            and all(p.is_file() and p.name in {"resolved_config.yaml", "train.log"}
                    for p in output.iterdir()))
