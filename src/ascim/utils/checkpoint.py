"""Checkpoint files with a recorded SHA-256.

Checkpoints (``*.pt``) are not tracked by git, so a run's ``metrics.json``
records the hash of each one. Code that loads a checkpoint verifies the hash
and records the path and hash it used.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch

FOLDED_NAME = "folded.pt"
HASH_KEY = "checkpoint_sha256"


class CheckpointError(RuntimeError):
    """A checkpoint is missing, has no recorded hash, or does not match it."""


def file_sha256(path: Path | str) -> str:
    """SHA-256 of a file's bytes."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class LoadedCheckpoint:
    """A verified checkpoint: its tensors, where it came from and its hash."""

    state: dict[str, torch.Tensor]
    path: Path
    sha256: str
    run_metrics: dict

    def provenance(self) -> dict[str, str]:
        """Path and hash, for the config of the run that uses the checkpoint."""
        return {"path": str(self.path), "sha256": self.sha256}


def load_run_checkpoint(run_dir: Path | str, name: str = FOLDED_NAME) -> LoadedCheckpoint:
    """Load ``<run_dir>/checkpoints/<name>`` after checking it against ``metrics.json``.

    Raises:
        CheckpointError: if the file or its recorded hash is missing, or the
            file's SHA-256 differs from the recorded one.
    """
    run_dir = Path(run_dir)
    path = run_dir / "checkpoints" / name
    metrics_path = run_dir / "metrics.json"
    if not path.is_file() or not metrics_path.is_file():
        raise CheckpointError(f"{path} or {metrics_path} not found")
    metrics = json.loads(metrics_path.read_text())
    expected = metrics.get(HASH_KEY, {}).get(name)
    if not expected:
        raise CheckpointError(f"{metrics_path}: no {HASH_KEY}[{name!r}] recorded")
    actual = file_sha256(path)
    if actual != expected:
        raise CheckpointError(
            f"{path}: SHA-256 {actual} does not match the recorded {expected}; "
            "the checkpoint is not the one this run produced"
        )
    state = torch.load(path, map_location="cpu", weights_only=True)
    return LoadedCheckpoint(state, path, actual, metrics)
