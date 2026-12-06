"""File scan and train/validation split of the ToyCar anomaly-detection data.

Directory layout after ``scripts/download_ad.py`` (both archives extracted to
the same place, as the reference ``get_dataset.sh`` does)::

    $ASCIM_DATA/<directory>/<machine_type>/train/normal_id_<ID>_<number>.wav
    $ASCIM_DATA/<directory>/<machine_type>/test/{normal,anomaly}_id_<ID>_<number>.wav
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path

from ascim.data.ad_config import AdConfig

_NAME = re.compile(r"^(normal|anomaly)_id_(\d\d)_(\d+)\.wav$")
LABELS = {"normal": 0, "anomaly": 1}


@dataclass(frozen=True)
class AdClip:
    """One WAV file: its name, machine ID and label (0 = normal, 1 = anomaly)."""

    name: str
    machine_id: int
    label: int


@dataclass(frozen=True)
class AdFiles:
    """Scan result of the extracted data."""

    base_dir: Path
    train: tuple[AdClip, ...]   # sorted by file name (00_train.py: sorted(glob))
    test: tuple[AdClip, ...]    # per machine ID: normal clips, then anomaly clips (common.py)
    ignored: tuple[str, ...]    # "split/name" of files with another machine ID or name pattern

    def path(self, split: str, clip: AdClip) -> Path:
        """Absolute path of a clip of ``split`` (``train`` or ``test``)."""
        return self.base_dir / split / clip.name

    def file_list_hash(self) -> str:
        """SHA-256 over the names of the used train and test files, in order."""
        h = hashlib.sha256()
        for group in (self.train, self.test):
            h.update(("\n".join(c.name for c in group) + "\n--\n").encode())
        return h.hexdigest()


def scan_files(cfg: AdConfig, root: Path) -> AdFiles:
    """Find the train and test clips of the configured machine IDs.

    Raises:
        FileNotFoundError: if a split directory is missing or has no usable clip.
        ValueError: if the train directory holds an anomaly clip of a train ID.
    """
    base = root / cfg.dataset.directory / cfg.dataset.machine_type
    found: dict[str, list[AdClip]] = {"train": [], "test": []}
    ignored: list[str] = []
    wanted = {"train": set(cfg.dataset.train_ids), "test": set(cfg.dataset.test_ids)}
    for split in ("train", "test"):
        directory = base / split
        if not directory.is_dir():
            raise FileNotFoundError(f"{directory} not found; run scripts/download_ad.py")
        for name in sorted(p.name for p in directory.glob("*.wav")):
            match = _NAME.match(name)
            if match is None or int(match.group(2)) not in wanted[split]:
                ignored.append(f"{split}/{name}")
                continue
            found[split].append(AdClip(name, int(match.group(2)), LABELS[match.group(1)]))
        if not found[split]:
            raise FileNotFoundError(f"{directory}: no clips of machine IDs {sorted(wanted[split])}")
    anomalies = [c.name for c in found["train"] if c.label]
    if anomalies:
        raise ValueError(f"train directory holds anomaly clips, e.g. {anomalies[0]}")
    test = sorted(found["test"], key=lambda c: (c.machine_id, c.label, c.name))
    return AdFiles(base, tuple(found["train"]), tuple(test), tuple(ignored))


def clip_counts(files: AdFiles) -> dict[str, dict[int, dict[str, int]]]:
    """Clip counts per split and machine ID: ``{split: {id: {"normal": n, "anomaly": n}}}``."""
    out: dict[str, dict[int, dict[str, int]]] = {}
    for split, clips in (("train", files.train), ("test", files.test)):
        per_id: dict[int, dict[str, int]] = {}
        for clip in clips:
            row = per_id.setdefault(clip.machine_id, {"normal": 0, "anomaly": 0})
            row["anomaly" if clip.label else "normal"] += 1
        out[split] = dict(sorted(per_id.items()))
    return out


def train_split(n_clips: int, vectors_per_clip: int, validation_fraction: float) -> tuple[int, int]:
    """Clips used for training and for validation: ``(n_train, n_val)``.

    Keras ``validation_split`` takes the last vectors of the array before
    shuffling: the first ``floor(N · (1 − fraction))`` vectors train, the rest
    validate. All vectors of a clip are consecutive, so this is a split of
    the clip list as long as the boundary falls between two clips.

    Raises:
        ValueError: if the boundary falls inside a clip.
    """
    n_vectors = n_clips * vectors_per_clip
    split_at = int(math.floor(n_vectors * (1.0 - validation_fraction)))
    if split_at % vectors_per_clip:
        raise ValueError(
            f"validation_fraction {validation_fraction:g} of {n_clips} clips × "
            f"{vectors_per_clip} vectors splits inside a clip (at vector {split_at}); "
            "choose a fraction that falls on a clip boundary")
    n_train = split_at // vectors_per_clip
    return n_train, n_clips - n_train
